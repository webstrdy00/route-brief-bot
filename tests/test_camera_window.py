"""Synthetic MPEG-TS/clock contracts only. No network, files, or real subprocesses."""

import copy
import io
import json
import random
import re
import subprocess
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from threading import Barrier, Event, Lock
from unittest.mock import Mock, patch

import camera_probe
import camera_window as window


BASE = "https://cctvsec.ktict.co.kr:10443"
FEED = BASE + "/hls/master.m3u8?token=synthetic-secret"
MEDIA = BASE + "/redirect/sub/list.m3u8"
MASTER = b"#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=12345\nsub/list.m3u8\n"
NOW = 1800000030
START = NOW - 30
START_TICK = 315000  # Timestamp starts at 3.5s in transport, NOT in wall time.
STEP = 18000  # 5fps; a sampled PTS need not coincide with a .5s grid point.


def playlist(durations=(3,) * 7, starts=None):
    lines = ["#EXTM3U", "#EXT-X-VERSION:3", "#EXT-X-MEDIA-SEQUENCE:87", "#EXT-X-TARGETDURATION:3"]
    t = START
    for idx, duration in enumerate(durations):
        stamp = datetime.fromtimestamp(t if starts is None else starts[idx], timezone.utc)
        lines.extend(["#EXT-X-PROGRAM-DATE-TIME:" + stamp.isoformat(), f"#EXTINF:{duration:.6f},", f"s{idx}.ts"])
        t += duration
    return "\n".join(lines).encode()


def ts_packet(tick, counter):
    # Header of an actual 33-bit PTS field; the codec payload is intentionally fake.
    stamp = bytes((0x21 | ((tick >> 29) & 14), (tick >> 22) & 255, 1 | ((tick >> 14) & 254),
                   (tick >> 7) & 255, 1 | ((tick << 1) & 254)))
    return (bytes([0x47, 0x41, 0x00, 0x10 | (counter % 16)]) + b"\x00\x00\x01\xe0\x00\x00\x80\x80\x05"
            + stamp + b"synthetic-private-video").ljust(188, b"x")


def segment(idx, count=15, *, ticks=None):
    packets = []
    records = []
    if ticks is None:
        ticks = ((START_TICK + (idx * 15 + i) * STEP) % (1 << 33) for i in range(count))
    for i, tick in enumerate(ticks):
        records.extend([dict(type="packet", stream_index=2, pts=tick, dts=tick,
                             pos=str(i * 188), flags="K__" if i == 0 else "___"),
                        dict(type="frame", stream_index=2, pts=tick, pkt_dts=tick, width=720, height=480,
                             key_frame=int(i == 0), pict_type="I" if i == 0 else "P")])
        packets.append(ts_packet(tick, i))
    meta = {"streams": [dict(index=2, codec_type="video", codec_name="h264", has_b_frames=0,
                             time_base="1/90000")], "packets_and_frames": records}
    return b"".join(packets), meta


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.clock = self.start(patch.object(window.time, "time", return_value=NOW))
        self.timer = self.start(patch.object(window.time, "monotonic", return_value=100.0))
        self.version = self.start(patch.object(window, "_require_bounded_curl"))
        self.start(patch.object(camera_probe.subprocess, "run", side_effect=AssertionError("unexpected process")))
        self.playlist = playlist()
        self.samples = [segment(i) for i in range(7)]
        self.get = self.start(patch.object(window, "_get", side_effect=self.get_data))
        self.run = self.start(patch.object(window, "_run", side_effect=self.process))

    def start(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def get_data(self, url, limit, deadline):
        if url == FEED:
            return BASE + "/redirect/index.m3u8", MASTER
        if url == MEDIA:
            return url, self.playlist
        idx = int(re.fullmatch(re.escape(BASE) + r"/redirect/sub/s(\d+)\.ts", url)[1])
        return url, self.samples[idx][0]

    def process(self, args, data, deadline, per_call, failure):
        self.assertEqual(deadline, 123.0)
        self.assertEqual(args[args.index("-protocol_whitelist") + 1], "pipe")
        self.assertNotIn(BASE, str(args))
        self.assertNotIn("secret", str(args))
        self.assertNotIn("synthetic-private-video", str(args))
        if args[0] == "ffprobe":
            self.assertEqual(args[-1], "pipe:0")
            return json.dumps(next(metadata for body, metadata in self.samples if body == data)).encode()
        self.assertEqual(args[0], "ffmpeg")
        self.assertEqual(args[args.index("-i") + 1], "pipe:0")
        self.assertEqual(args[-1], "pipe:1")
        self.assertIn("-copyts", args)
        self.assertEqual(args[args.index("-vsync") + 1], "0")
        vf = args[args.index("-vf") + 1]
        ticks = [int(v) for v in re.findall(r"eq\(pts\\,(\d+)\)", vf)]
        meta = next(metadata for body, metadata in self.samples if body == data)
        self.assertTrue(set(ticks) <= {row["pts"] for row in meta["packets_and_frames"] if row["type"] == "frame"})
        select = "+".join(f"eq(pts\\,{t})" for t in ticks)
        scale = vf.rsplit("=", 1)[-1]
        self.assertIn(scale, ("320:180", "640:360"))
        self.assertEqual(vf, f"select={select},scale={scale}")
        width, height = map(int, scale.split(":"))
        self.assertEqual(int(args[args.index("-frames:v") + 1]), len(ticks) + 1)
        return b"".join(bytes([((t - START_TICK) % (1 << 33)) // STEP]) * (width * height * 3) for t in ticks)

    def invoke(self, offset=0, uncertainty=.25, **options):
        return window.fetch_window(FEED, 999, clock_offset_s=offset, uncertainty_s=uncertainty, **options)

    def reject(self, stage, reason, ordinal):
        with self.assertRaises(window.WindowContinuityError) as exc:
            self.invoke()
        self.assertEqual((exc.exception.stage, exc.exception.reason, exc.exception.segment), (stage, reason, ordinal))
        # Nothing from the private data, clocks, file paths or provider response
        # can enter the printable diagnostic; only the bounded window ordinal.
        pos = f"{ordinal - 1}→{ordinal}" if stage == "boundary" else str(ordinal)
        self.assertEqual(str(exc.exception), f"HLS 연속성 확인 실패 ({stage} {pos}: {reason})")
        self.assertFalse(any(call.args[0][0] == "ffmpeg" for call in self.run.call_args_list))

    def test_verified_offset_source_ticks_latest_exact_window_and_redirect_bases(self):
        samples = self.invoke(offset=-3)
        self.assertEqual(len(samples), 41)
        self.assertEqual(len(set(t for t, _ in samples)), 41)
        self.assertAlmostEqual(samples[-1][0] - samples[0][0], 20, places=5)
        self.assertAlmostEqual(samples[-1][0], START - 3 + 20.8, places=5)
        for epoch, rgb in samples:
            self.assertEqual(len(rgb), 320 * 180 * 3)
            self.assertAlmostEqual(epoch, START - 3 + rgb[0] * .2, places=5)
        intervals = {round(b[0] - a[0], 1) for a, b in zip(samples, samples[1:])}
        self.assertEqual(intervals, {.4, .6})  # not an invented CFR time axis
        self.assertEqual(self.get.call_count, 9)
        self.assertEqual(self.run.call_count, 14)
        self.version.assert_called_once_with(123.0)
        self.assertTrue(all(call.args[2] == 123.0 for call in self.get.call_args_list))

    def test_detail_decodes_directly_on_same_source_timeline(self):
        normal = self.invoke(offset=-3)
        self.get.reset_mock()
        self.run.reset_mock()
        detail = self.invoke(offset=-3, detailed=True)
        self.assertEqual([(t, rgb[0]) for t, rgb in detail], [(t, rgb[0]) for t, rgb in normal])
        self.assertTrue(all(len(rgb) == 640 * 360 * 3 for _, rgb in detail))
        self.assertEqual(self.get.call_count, 9)
        self.assertEqual(self.run.call_count, 14)

    def test_detail_rejects_preview_sized_decoder_output(self):
        clip = window._Clip(b"private", (0, 1), 1, (720, 480), (0, 1))
        with patch.object(window, "_run", return_value=bytes(320 * 180 * 3)), self.assertRaisesRegex(
                camera_probe.CameraProbeError, "디코딩"):
            window._decode(clip, [0], 123, True)

    def test_preview_box_average_preserves_channel_order_and_row_edges(self):
        rgb = random.Random(901).randbytes(640 * 360 * 3)
        result = window.preview_rgb(rgb)
        expected = bytes((rgb[i] + rgb[i + 3] + rgb[i + 1920] + rgb[i + 1923]) // 4
                         for y in range(180) for x in range(320)
                         for i in range(y * 3840 + x * 6, y * 3840 + x * 6 + 3))
        self.assertTrue(result == expected)
        self.assertIs(window.preview_rgb(result), result)
        for invalid in (bytearray(result), result[:-1], rgb + b"x"):
            with self.assertRaises(camera_probe.CameraProbeError):
                window.preview_rgb(invalid)

    def test_missing_segment_time_and_noncontiguous_sequence_never_fall_back_to_receipt(self):
        stamp = self.playlist.splitlines()[4]
        for invalid in (self.playlist.replace(stamp + b"\n", b""), self.playlist.replace(stamp, stamp + b"\n" + stamp),
                        self.playlist.replace(b"s3.ts", b"s2.ts"), playlist(starts=[START + 3 * i for i in (0,1,2,2,4,5,6)]),
                        playlist(starts=[START + 3 * i for i in (0,1,2,4,5,6,7)])):
            with self.subTest(), patch.object(self, "playlist", invalid), self.assertRaises(camera_probe.CameraProbeError):
                self.invoke()
        self.run.assert_not_called()

    def test_manifest_diagnostics_use_selected_ordinals_before_media_transfer(self):
        # The first segment falls outside the seven-segment selected suffix.
        self.playlist = playlist((3,) * 8)
        stamps = [line for line in self.playlist.splitlines() if line.startswith(b"#EXT-X-PROGRAM-DATE-TIME:")]
        self.playlist = self.playlist.replace(stamps[3] + b"\n", b"")
        self.reject("manifest", "missing_pdt", 3)
        self.playlist = playlist((3,) * 8, starts=[START + 3 * i + (i >= 3) for i in range(8)])
        self.reject("boundary", "manifest_pdt_extinf", 3)
        self.assertEqual(self.get.call_count, 4)  # only master and media playlists, twice

    def test_only_transient_gateway_errors_retry_same_segment_with_original_deadline(self):
        seg = window._Segment(FEED, 3., START)
        for status in (502, 504):
            self.get.reset_mock()
            self.get.side_effect = [camera_probe.CameraHttpError(status), (FEED, b'bytes')]
            self.assertEqual(window._download_segment(seg, 123., 4), b'bytes')
            self.assertEqual([c.args for c in self.get.call_args_list], [(FEED, window._SEGMENT_LIMIT, 123.)] * 2)
        for status, calls in [(404, 1), (410, 1), (401, 1), (403, 1), (429, 1), (503, 1), (502, 2)]:
            self.get.reset_mock()
            self.get.side_effect = camera_probe.CameraHttpError(status)
            with self.assertRaises(window.WindowContinuityError) as err:
                window._download_segment(seg, 123., 4)
            self.assertEqual((err.exception.segment, err.exception.reason), (4, f'http_{status}'))
            self.assertEqual(self.get.call_count, calls)
        for code, calls in [(18, 2), (52, 2), (55, 2), (56, 2), (60, 1), (63, 1)]:
            self.get.reset_mock()
            self.get.side_effect = camera_probe.CameraTransferError(code)
            with self.assertRaisesRegex(window.WindowContinuityError, f"curl_{code}"):
                window._download_segment(seg, 123., 4)
            self.assertEqual(self.get.call_count, calls)

    def test_expired_oldest_object_can_restart_from_one_new_complete_playlist(self):
        older = window._recent_segments(FEED, 123)
        newer = tuple(window._Segment(s.url + '?next', s.duration, s.epoch + 3) for s in older)
        valid = tuple(window._inspect(s, 123) for s in older)
        expired = window.WindowContinuityError('transfer', 'http_404', 1)
        with (patch.object(window, '_recent_segments', side_effect=[older, newer]) as manifest,
              patch.object(window, '_inspect_segments', side_effect=[expired, valid]) as inspect):
            frames = self.invoke()
        self.assertEqual(len(frames), 41)
        self.assertAlmostEqual(frames[-1][0], newer[-1].epoch+2.8)
        self.assertEqual([call.args[:2] for call in inspect.call_args_list], [(older, 123), (newer, 123)])
        self.assertEqual(manifest.call_count, 2)

    def test_playlist_restart_never_combines_windows_or_hides_evidence_failures(self):
        older = window._recent_segments(FEED, 123)
        for stage, reason, ordinal, reads in [('transfer', 'http_410', 1, 2), ('transfer', 'http_404', 2, 1),
                                               ('segment', 'frame_pts_missing', 1, 1), ('transfer', 'http_429', 1, 1)]:
            error = window.WindowContinuityError(stage, reason, ordinal)
            with (self.subTest(reason=reason, ordinal=ordinal),
                  patch.object(window, '_recent_segments', return_value=older) as manifest,
                  patch.object(window, '_inspect_segments', side_effect=error) as inspect,
                  self.assertRaises(window.WindowContinuityError) as exc):
                self.invoke()
            self.assertIs(exc.exception, error)
            self.assertEqual(manifest.call_count, reads)
            inspect.assert_called_once()

    def test_unsupported_hls_and_provenance_rejected_without_media_downloads(self):
        tags = [b"#EXT-X-BYTERANGE:123@123", b"#EXT-X-KEY:METHOD=AES-128,URI=private", b"#EXT-X-DISCONTINUITY",
                b"#EXT-X-PART:URI=private", b"#EXT-X-GAP", b"#EXT-X-MAP:URI=private", b"#EXT-X-ENDLIST"]
        for bad in [self.playlist + b"\n" + tag for tag in tags] + [
                self.playlist.replace(b"s0.ts", b"//other.invalid/synthetic-secret"),
                self.playlist.replace(b"#EXTINF:3.000000,", b"#EXTINF:nan,"), self.playlist + b"\n#EXTINF:3,",
                b"#EXTM3U\n" + b"#line\n" * 2050, b"#EXTM3U\n" + b"#" * (window._URL_LIMIT + 1),
                b"x" * (window._PLAYLIST_LIMIT + 1), self.playlist.replace(b"s0.ts", b"s0\x00.ts")]:
            with self.subTest(), patch.object(self, "playlist", bad), self.assertRaises(camera_probe.CameraProbeError) as exc:
                self.invoke()
            self.assertNotIn("synthetic-secret", str(exc.exception))
        self.run.assert_not_called()
        self.get.reset_mock()
        with self.assertRaises(camera_probe.CameraProbeError):
            window.fetch_window("https://other.invalid/synthetic-secret", 123, clock_offset_s=0, uncertainty_s=.1)
        self.get.assert_not_called()

    def test_depth_transfer_count_and_short_playlist_bounds(self):
        self.get.side_effect = lambda url, limit, deadline: (url, MASTER)
        with self.assertRaisesRegex(camera_probe.CameraProbeError, "깊이"):
            self.invoke()
        self.assertEqual(self.get.call_count, 3)
        self.get.side_effect = self.get_data
        for bad in (playlist([3] * 6), playlist([1] * 22)):
            with self.subTest(), patch.object(self, "playlist", bad), self.assertRaisesRegex(camera_probe.CameraProbeError, "20초"):
                self.invoke()
        self.run.assert_not_called()

    def test_advertised_twenty_seconds_without_twenty_seconds_between_samples_is_not_a_window(self):
        self.playlist = playlist([20])
        self.samples = [segment(0, 100)]  # 5fps, PTS span 19.8s even though EXTINF is accurate.
        with self.assertRaisesRegex(camera_probe.CameraProbeError, "20초"):
            self.invoke()
        self.assertEqual([call.args[0][0] for call in self.run.call_args_list], ["ffprobe"])

    def test_three_transfers_and_three_probes_overlap_without_starving_later_segments(self):
        download, probe = window._download_segment, window._probe_segment
        first_three = Barrier(3, timeout=5)
        full_probe_pool, all_downloaded = Event(), Event()
        lock = Lock()
        active = {"transfer": 0, "probe": 0}
        peak = active.copy()
        completed = set()

        def track(stage, delta):
            with lock:
                active[stage] += delta
                peak[stage] = max(peak[stage], active[stage])

        def transfer(seg, deadline, i):
            track("transfer", 1)
            try:
                if i <= 3:
                    first_three.wait()
                else:
                    self.assertTrue(full_probe_pool.wait(5))
                body = download(seg, deadline, i)
                with lock:
                    completed.add(i)
                    if len(completed) == 7:
                        all_downloaded.set()
                return body
            finally:
                track("transfer", -1)

        def inspect(data, duration, deadline, i):
            track("probe", 1)
            try:
                with lock:
                    if active["probe"] == 3:
                        full_probe_pool.set()
                # All first three ffprobes remain busy until every transfer has
                # finished. A single combined pool cannot make forward progress.
                self.assertTrue(all_downloaded.wait(5))
                return probe(data, duration, deadline, i)
            finally:
                track("probe", -1)

        with patch.object(window, "_download_segment", transfer), patch.object(window, "_probe_segment", inspect):
            samples = self.invoke()
        self.assertEqual(peak, {"transfer": 3, "probe": 3})
        self.assertEqual(active, {"transfer": 0, "probe": 0})
        self.assertEqual(len(samples), 41)
        self.assertAlmostEqual(samples[-1][0], START + 20.8, places=5)

    def test_one_failed_media_request_rejects_whole_window_without_decoding(self):
        def get(url, *args):
            if url.endswith("/s5.ts"):
                raise camera_probe.CameraProbeError(camera_probe._TRANSFER)
            return self.get_data(url, *args)
        self.get.side_effect = get
        self.reject("transfer", "media_request", 6)
        self.assertEqual(sum(call.args[0].endswith("/s5.ts") for call in self.get.call_args_list), 1)

    def test_unavailable_frame_pkt_dts_is_not_a_missing_pes_or_boundary_clock(self):
        del self.samples[3][1]["packets_and_frames"][-1]["pkt_dts"]
        self.reject("segment", "frame_pkt_dts_missing", 4)

    def test_invalid_clock_inputs_stale_and_future_uncertainty(self):
        for offset, unc in ((float("nan"), 1), (121, 1), (0, 0), (True, 1), (0, 2.1), (0, float("inf"))):
            with self.subTest(offset=offset, unc=unc), self.assertRaises(camera_probe.CameraProbeError):
                self.invoke(offset, unc)
        self.get.assert_not_called()
        for wall in (START + 20.9, START + 140.6):  # estimated last image: START + 20.8 +/- .25
            self.clock.return_value = wall
            with self.assertRaisesRegex(camera_probe.CameraProbeError, "오래되었거나 미래"):
                self.invoke()
        self.clock.side_effect = [NOW, NOW + 115]
        with self.assertRaisesRegex(camera_probe.CameraProbeError, "오래되었거나 미래"):
            self.invoke()

    def test_deadline_applies_to_post_decode_validation(self):
        self.clock.side_effect = [NOW, NOW]
        def slow_process(*args):
            out = self.process(*args)
            if args[0][0] == "ffmpeg":
                self.timer.return_value = 123.01
            return out
        self.run.side_effect = slow_process
        with self.assertRaisesRegex(camera_probe.CameraProbeError, camera_probe.TIMEOUT):
            self.invoke()

    def test_replayed_data_under_fresh_labels_and_source_pts_clock_jump_rejected(self):
        self.samples[3] = self.samples[2]
        self.reject("boundary", "pts_interval", 4)
        self.samples[3] = segment(3)
        self.samples[4] = segment(5)
        self.reject("boundary", "pts_interval", 5)

    def test_boundary_pdt_frame_interval_and_accumulated_pts_drift_are_distinct(self):
        self.playlist = playlist(starts=[START + 3 * i + (.095 if i else 0) for i in range(7)])
        self.reject("boundary", "pdt_interval", 2)
        self.playlist = playlist(starts=[START + 3.06 * i for i in range(7)])
        self.reject("boundary", "pts_pdt_drift", 3)

    def test_missing_frame_and_truncated_segment_are_not_boundary_failures(self):
        ticks = [START_TICK + (2 * 15 + i) * STEP for i in range(15)]
        self.samples[2] = segment(2, ticks=ticks[:7] + ticks[8:])
        self.reject("segment", "pts_interval", 3)
        self.samples[2] = segment(2, ticks=ticks[:-1])
        self.reject("segment", "pts_extinf", 3)

    def test_boundary_pts_rollover_keeps_raw_selection_and_independent_pdt(self):
        with patch(__name__ + ".START_TICK", (1 << 33) - 30 * STEP):
            self.samples = [segment(i) for i in range(7)]
            self.assertEqual(self.samples[2][1]["packets_and_frames"][0]["pts"], 0)
            samples = self.invoke()
            self.assertEqual(len(samples), 41)
            for epoch, rgb in samples:
                self.assertAlmostEqual(epoch, START + rgb[0] * .2, places=5)
            self.assertAlmostEqual(samples[-1][0], START + 20.8, places=5)
            self.assertAlmostEqual(samples[-1][0] - samples[0][0], 20, places=5)

    def test_boundary_rollover_never_masks_missing_frame_or_wrong_pdt(self):
        with patch(__name__ + ".START_TICK", (1 << 33) - 30 * STEP):
            self.samples = [segment(i) for i in range(7)]
            self.samples[2] = segment(2, ticks=[i * STEP for i in range(1, 16)])
            self.reject("boundary", "pts_interval", 3)
            self.samples[2] = segment(2)
            self.playlist = playlist(starts=[START + 3 * i + (.095 if i >= 2 else 0) for i in range(7)])
            self.reject("boundary", "pdt_interval", 3)
        # No independent PDT anchor on either side of a wrap INSIDE a segment.
        with patch(__name__ + ".START_TICK", (1 << 33) - 29 * STEP):
            self.playlist = playlist()
            self.samples = [segment(i) for i in range(7)]
            self.reject("segment", "pts_interval", 2)

    def test_probe_requires_complete_matching_pts_no_b_frames_and_independent_start(self):
        clip, metadata = self.samples[0]
        invalid = [({"pts": None}, 2, "packet_pts_missing"), ({"dts": 1}, 2, "packet_dts_mismatch"),
                   ({"pts": 1}, 3, "frame_pts_mismatch"), ({"pkt_dts": None}, 3, "frame_pkt_dts_missing"),
                   ({"pict_type": "B"}, 5, "picture_type"), ({"key_frame": 0}, 1, "independent_start"),
                   ({"flags": "___"}, 0, "independent_start"), ({"flags": "_C_"}, 6, "packet_corrupt_or_discard"),
                   ({"pos": "-1"}, 0, "ts_alignment"), ({"width": 12}, 7, "frame_size")]
        for fields, row, reason in invalid:
            doc = copy.deepcopy(metadata)
            doc["packets_and_frames"][row].update(fields)
            with self.subTest(fields=fields), patch.object(window, "_run", return_value=json.dumps(doc).encode()), self.assertRaisesRegex(window.WindowContinuityError, reason):
                window._inspect(window._Segment(BASE + "/redirect/sub/s0.ts", 3, START), 123)
        for mutate in (lambda doc: doc["streams"][0].update(has_b_frames=2), lambda doc: doc["streams"].append({}),
                       lambda doc: doc["packets_and_frames"].pop(1)):
            doc = copy.deepcopy(metadata)
            mutate(doc)
            with patch.object(window, "_run", return_value=json.dumps(doc).encode()), self.assertRaises(camera_probe.CameraProbeError):
                window._inspect(window._Segment(BASE + "/redirect/sub/s0.ts", 3, START), 123)
        # An otherwise matching probed PTS is not evidence if the PES header
        # itself omitted it, or belongs to a different timestamp/packet.
        for index, mask in ((11, 128), (13, 8), (188 + 3, 1), (0, 1), (188 + 1, 64)):
            data = bytearray(clip)
            data[index] ^= mask
            self.samples[0] = bytes(data), metadata
            with self.subTest(index=index), self.assertRaises(camera_probe.CameraProbeError):
                window._inspect(window._Segment(BASE + "/redirect/sub/s0.ts", 3, START), 123)

    def test_leading_payload_fragment_truncation_and_short_decoded_clip_fail(self):
        data, meta = self.samples[0]
        packets = copy.deepcopy(meta["packets_and_frames"][::2])
        for packet in packets:
            packet["pos"] = str(int(packet["pos"]) + 188)
        fragment = (b"\x47\x01\x00\x1f").ljust(188, b"x")
        with self.assertRaises(camera_probe.CameraProbeError):
            window._source_clocks(fragment + data, packets, 1)
        for short_data, short_meta in ((data[:-1], meta), (data[:-5 * 188], dict(meta, packets_and_frames=meta["packets_and_frames"][:-10]))):
            self.samples[0] = short_data, short_meta
            with self.assertRaises(camera_probe.CameraProbeError):
                self.invoke()
        self.samples[0] = data, meta
        self.run.side_effect = lambda *args: b"private" if args[0][0] == "ffmpeg" else self.process(*args)
        with self.assertRaisesRegex(camera_probe.CameraProbeError, "디코딩"):
            self.invoke()

    def test_explicit_decode_clock_is_proved_separately_and_never_used_for_sampling(self):
        data, meta = self.samples[0]
        data = bytearray(data)
        frames = meta["packets_and_frames"]
        for j, (p, f) in enumerate(zip(frames[::2], frames[1::2])):
            offset = 188 * j
            tick = p["pts"] - STEP // 4
            data[offset+11] = 0xc0
            data[offset+12] = 10
            data[offset+13] |= 0x10  # PTS prefix 0011 when followed by DTS.
            raw = bytearray(ts_packet(tick, 0)[13:18])
            raw[0] = (raw[0] & 15) | 0x10
            data[offset+18:offset+23] = raw
            p["dts"] = f["pkt_dts"] = tick
        self.samples[0] = bytes(data), meta
        seg = window._Segment(BASE + "/redirect/sub/s0.ts", 3, START)
        clip = window._inspect(seg, 123)
        self.assertEqual(clip.pts[0], START_TICK)
        self.assertEqual(clip.dts[0], START_TICK - STEP // 4)
        frames[1]["pkt_dts"] += 1
        with self.assertRaisesRegex(window.WindowContinuityError, "frame_pkt_dts_mismatch"):
            window._inspect(seg, 123)
        frames[1]["pkt_dts"] -= 1
        data[18] &= ~1
        self.samples[0] = bytes(data), meta
        with self.assertRaisesRegex(window.WindowContinuityError, "pes_dts_markers"):
            window._inspect(seg, 123)

    def test_process_failure_diagnostics_do_not_disclose_raw_data_or_environment(self):
        private = "synthetic-secret"
        # Exercise the real sanitized process adapter, not a fake decoder error.
        self.run.side_effect = camera_probe._run
        runner = Mock(side_effect=OSError(private))
        out = io.StringIO()
        with patch.object(camera_probe.subprocess, "run", runner), redirect_stdout(out), redirect_stderr(out), self.assertRaises(camera_probe.CameraProbeError) as exc:
            self.invoke()
        self.assertEqual(out.getvalue(), "")
        self.assertNotIn(private, str(exc.exception))
        self.assertNotIn(BASE, str(exc.exception))
        self.assertNotIn("video", str(exc.exception))
        self.assertNotIn(BASE, repr(window._Segment(FEED, 3, START)))
        self.assertNotIn("video", repr(window._Clip(b"private-video", (1, 2), 1, (1, 1), (1, 2))))
        for call in runner.call_args_list:
            self.assertEqual(call.kwargs["stderr"], subprocess.DEVNULL)
            self.assertTrue(set(call.kwargs["env"]) <= {"SystemRoot"})
            self.assertNotIn(private, str(call.args[0]))


if __name__ == "__main__":
    unittest.main()
