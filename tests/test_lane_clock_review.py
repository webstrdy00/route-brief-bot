"""Synthetic sensor-clock reviews only. No Tk display, local key, media file or HTTP."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from unittest.mock import Mock, patch

import camera_probe as probe
import camera_window as window
import lane_clock_review as clock


DATE = "2026-02-03T00:00:"
BASE = "https://cctvsec.ktict.co.kr/test/"
NOW = clock._stamp(DATE + "50.000Z", overlay=False).us


def pair(second, *, fraction="125000", visible=None):
    pdt = clock._stamp(DATE + f"{second:02}.{fraction}Z", overlay=False)
    sensor = clock._stamp(DATE + f"{second if visible is None else visible:02}Z", overlay=True)
    first = 90000 * second + round(int(fraction.ljust(6, "0")) * 90000 / 1_000_000) + 90000
    frame = clock._Frame(pdt, 3_000_000, first, first + 255000, (720, 480), bytes([second]))
    return clock._Pair(frame, sensor)


class ClockTests(unittest.TestCase):
    def test_overlay_requires_visible_full_timestamp_and_explicit_zone(self):
        sensor = clock._stamp("2026-02-03 09:00:05.040 KST", overlay=True)
        pdt = clock._stamp("2026-02-03T00:00:05.040Z", overlay=False)
        self.assertEqual(sensor, pdt)
        self.assertEqual((sensor.quantum, sensor.kst), (1000, "2026-02-03T09:00:05.040+09:00"))
        self.assertEqual(clock._stamp("2026-02-02 23:59:59 UTC", overlay=True).kst,
                         "2026-02-03T08:59:59+09:00")
        for value in (None, "", "09:00:05 KST", "2026-02-03 09:00 KST", "2026-02-03 09:00:05",
                      DATE + "05.1234567Z", DATE + "05 CST", "2026-02-30T00:00:00Z", DATE + "05-00:00"):
            with self.subTest(value=value), self.assertRaises(probe.CameraProbeError):
                clock._stamp(value, overlay=True)

    def test_millisecond_to_microsecond_pdt_no_truncation_or_timezone_guess(self):
        for value in (DATE + "05Z", DATE + "05.1Z", DATE + "05.1234567Z", DATE + "05.123-00:00",
                      DATE + "05.123", DATE + "05.123 KST"):
            with self.subTest(value=value), self.assertRaises(probe.CameraProbeError):
                clock._stamp(value, overlay=False)
        a = clock._stamp(DATE + "05.000004Z", overlay=False)
        b = clock._stamp(DATE + "05.000005Z", overlay=False)
        self.assertEqual((a.quantum, b.us-a.us), (1, 1))

    def test_seconds_are_floor_intervals_not_exact_instant_or_nearest_second(self):
        pairs = [pair(i) for i in (0, 10, 20)]
        output = json.loads(clock._fragment("합성 카메라", pairs, 100000, NOW))
        # q(sensor)=1s, readout=0.1s, q(PDT)=1µs, displayed second minus PDT = -0.125s.
        self.assertEqual(output["clock_offset_s"], .375)
        self.assertEqual(output["uncertainty_s"], .600001)
        self.assertEqual(output["review"]["clock_samples"][0],
                         ["2026-02-03T09:00:00.125000+09:00", "2026-02-03T09:00:00+09:00"])
        self.assertEqual(set(output), {"camera", "clock_offset_s", "uncertainty_s", "review"})
        self.assertEqual(set(output["review"]), {"clock_samples", "clock_source"})

    def test_uncertainty_covers_entire_sample_intervals_not_only_their_intersection(self):
        pairs = [pair(0), pair(10, fraction="625000"), pair(20)]
        self.assertEqual(clock._estimate(pairs, 100000, NOW), (.125, .850001))
        self.assertEqual(clock._estimate([pair(0)], 1499999, NOW), (.375, 2))
        with self.assertRaises(probe.CameraProbeError):
            clock._estimate([pair(0)], 1500000, NOW)
        for value in ("", "0", "-1", "nan", "inf", "9", "2.000001", "0.0000001"):
            with self.subTest(value=value), self.assertRaises(probe.CameraProbeError):
                clock._readout_bound(value)
        self.assertEqual(clock._readout_bound("0.002000"), 2000)

    def test_missing_pairs_inconsistent_offsets_and_sensor_span(self):
        for pairs in ([], [pair(0), pair(20)], [pair(0), pair(10, visible=12), pair(20)],
                      [pair(0), pair(10), pair(19)], [pair(0), pair(10), pair(20, visible=19)]):
            with self.subTest(count=len(pairs)), self.assertRaises(probe.CameraProbeError):
                clock._fragment("합성", pairs, 100000, NOW)

    def test_stale_future_duplicate_and_manifest_pts_divergence(self):
        a, b, c = [pair(i) for i in (0, 10, 20)]
        for bad in (a, replace(b, sensor=a.sensor), pair(2),
                    replace(b, frame=replace(b.frame, digest=a.frame.digest)),
                    replace(b, frame=replace(b.frame, first_pts=a.frame.last_pts)),
                    replace(b, frame=replace(b.frame, first_pts=b.frame.first_pts+9001)),
                    replace(b, frame=replace(b.frame, size=(1920, 1080)))):
            with self.subTest(bad=bad), self.assertRaises(probe.CameraProbeError):
                clock._fragment("합성", [a, bad, c], 100000, NOW)
        for now in (a.sensor.us + 120_000_000, c.sensor.us + 800000):
            with self.subTest(now=now), self.assertRaises(probe.CameraProbeError):
                clock._fragment("합성", [a, b, c], 100000, now)

    def test_latest_complete_segment_binds_exact_own_pdt_and_first_inspected_pts(self):
        master = b"#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1000\nsub/index.m3u8\n"
        media = b"#EXTM3U\n#EXTINF:3,\na.ts\n#EXT-X-PROGRAM-DATE-TIME:2026-02-03T00:00:15.123456Z\n#EXTINF:3,\nb.ts\n"
        clip = window._Clip(b"synthetic-private", (257123, 260123), 3000, (2, 1), (257123, 260123))
        with patch.object(probe, "_get", side_effect=[(BASE + "master", master), (BASE + "sub/index", media)]), \
             patch.object(window, "_inspect", return_value=clip) as inspect, \
             patch.object(probe, "_run", return_value=b"abcdef") as decode, \
             patch.object(clock.time, "time_ns", return_value=NOW * 1000):
            frame, rgb = clock._acquire(BASE + "master")
        self.assertEqual(inspect.call_args.args[0].url, BASE + "sub/b.ts")
        self.assertEqual((rgb, frame.first_pts, frame.pdt.kst), (b"abcdef", 257123, "2026-02-03T09:00:15.123456+09:00"))
        args, data, *_ = decode.call_args.args
        self.assertEqual(data, clip.data)
        self.assertIn("-copyts", args)
        self.assertEqual(args[args.index("-vf") + 1], r"select=eq(pts\,257123)")
        self.assertEqual(args[args.index("-i") + 1], "pipe:0")
        self.assertNotIn(BASE, str(args))

    def test_no_inherited_missing_time_or_ambiguous_variant(self):
        tagged = b"#EXTM3U\n#EXT-X-PROGRAM-DATE-TIME:2026-02-03T00:00:15.001Z\n#EXTINF:3,\na.ts\n"
        for body in (tagged + b"#EXTINF:3,\nb.ts\n", tagged + b"#EXT-X-ENDLIST\n",
                     tagged.replace(b".001Z", b".0012345Z"),
                     b"#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1\na\n#EXT-X-STREAM-INF:BANDWIDTH=2\nb\n"):
            with self.subTest(body=body), patch.object(probe, "_get", return_value=(BASE, body)), \
                 patch.object(window, "_inspect") as inspect, self.assertRaises(probe.CameraProbeError):
                clock._acquire(BASE)
            inspect.assert_not_called()

    def test_missing_or_ambiguous_pixels_and_unverified_pts(self):
        a = pair(10).frame
        seg = window._Segment(BASE + "latest.ts", 3, a.pdt.us / 1_000_000)
        clip = window._Clip(b"private", (30000, 33000), 3000, (2, 1), (30000, 33000))
        with patch.object(clock, "_latest", return_value=(seg, a.pdt)), \
             patch.object(clock.time, "time_ns", return_value=NOW * 1000):
            with patch.object(window, "_inspect", side_effect=probe.CameraProbeError("PTS")), \
                 patch.object(probe, "_run") as decoder, self.assertRaises(probe.CameraProbeError):
                clock._acquire(BASE)
            decoder.assert_not_called()
            for rgb in (b"", b"short", b"two frames!!"):
                with patch.object(window, "_inspect", return_value=clip), patch.object(probe, "_run", return_value=rgb), \
                     self.subTest(size=len(rgb)), self.assertRaises(probe.CameraProbeError):
                    clock._acquire(BASE)

    def test_blind_capture_requires_source_and_bound_no_prefill_or_partial_pdt(self):
        tk, root, bound, entry = Mock(), Mock(), Mock(), Mock()
        tk.Entry.side_effect = (bound, entry)
        actions = {}

        def button(parent, **options):
            actions[options["text"]] = options["command"]
            return Mock()

        tk.Button.side_effect = button
        pairs = [pair(i) for i in (0, 10, 20)]
        with patch.object(clock.review, "_catalog_camera", return_value=("합성", BASE)), \
             patch.object(clock, "_acquire", side_effect=[(p.frame, b"synthetic") for p in pairs]) as acquire, \
             patch.object(clock.time, "time_ns", return_value=NOW * 1000):
            clock._editor(tk, root, object())  # Mock mainloop; no Tcl, HTTP or process.
            verified = tk.BooleanVar.return_value
            tk.BooleanVar.assert_called_once_with(root, False)
            verified.get.return_value = False
            actions["새 첫 프레임"]()
            verified.get.return_value = True
            bound.get.return_value = ""
            actions["새 첫 프레임"]()
            acquire.assert_not_called()
            bound.get.return_value = "0.1"
            box = tk.Text.return_value
            for p in pairs:
                actions["새 첫 프레임"]()
                entry.insert.assert_not_called()
                entry.get.return_value = p.sensor.kst
                actions["독립 판독값 잠금"]()
                box.insert.assert_not_called()
                self.assertNotIn(p.frame.pdt.kst, str(tk.Label.call_args_list))
                self.assertNotIn(p.frame.pdt.kst, str(tk.StringVar.return_value.set.call_args_list))
            actions["입력 종료·JSON 보기"]()
            output = json.loads(box.insert.call_args.args[1])
            self.assertEqual(output["review"]["clock_samples"], [[p.frame.pdt.kst, p.sensor.kst] for p in pairs])
            self.assertNotIn(BASE, str(output))

    def test_no_args_or_missing_opt_in_means_no_window_key_network_or_decoder(self):
        with patch.object(clock.review, "_private_window") as gui, patch.object(probe, "_key") as key, \
             patch.object(probe, "_get") as get, patch.object(probe, "_run") as run, \
             redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            self.assertEqual(clock.main([]), 0)
            self.assertEqual(clock.main(["--camera", "private-test-value"]), 2)
        self.assertIn("미조회", out.getvalue())
        self.assertNotIn("private-test-value", err.getvalue())
        for dependency in (gui, key, get, run):
            dependency.assert_not_called()


if __name__ == "__main__":
    unittest.main()
