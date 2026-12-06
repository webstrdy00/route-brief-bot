import struct
import subprocess
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import screen_overlay as overlay


def frame(top=31, middle=149, bottom=67, width=320, height=180):
    edge = height // 6
    return b"".join(bytes([value]) * (width * 3 * rows) for value, rows in (
        (top, edge), (middle, height - 2 * edge), (bottom, edge)))


def records(mask1=0, clock1=0, mask2=0, clock2=0):
    return struct.pack("<BIBI", mask1, clock1, mask2, clock2)


class ScreenOverlayTests(unittest.TestCase):
    def test_render_boundary_is_case_sensitive_whole_tokens_only(self):
        for label in ("판교", "일산", "상행", "하행", "KST", "00:00:00", "23:59:59"):
            self.assertTrue(overlay.is_public_label(label), label)
        for value in (None, 123, ["판교"], "판 교", "일산1", "판교역", "하행선", "kst", "10:20", "24:00:00",
                      "00:60:59", "01:00:60", "０１:１０:２０", "00:00:00\n", "id=10:20:00", "99가1234",
                      "010-1234-5678", "37.1234,127.1234", "https://example.invalid", "10:11:12:13"):
            with self.subTest(value=value):
                self.assertFalse(overlay.is_public_label(value))

    def test_only_endpoint_edge_bands_pass_to_worker(self):
        frames = ((20., frame()), (24., frame(91, 92, 93)), (28., frame(71, 172, 83)))
        with patch.object(overlay, "_recognize", return_value=records(5, 0, 7, 0)) as worker:
            self.assertEqual(overlay.read_overlay(frames, time.monotonic() + 12.), ("판교", "상행"))
        payload, _ = worker.call_args.args
        band_bytes = 640 * 60
        gap = bytes(640 * 16)
        expected = b"".join(bytes([top]) * band_bytes + gap + bytes([bottom]) * band_bytes
                            for top, bottom in ((31, 67), (71, 83)))
        self.assertEqual(payload, struct.pack("<H", 320) + expected)

    def test_clock_requires_two_readings_not_one_or_an_unrelated_advance(self):
        # Zero on the wire means no clock; one means an actual reading of midnight.
        for a, b, elapsed, wanted in ((1, 1, 20, "00:00:00"), (86400, 1, 1, "00:00:00"),
                                     (60, 61, .5, "00:01:00"), (1, 0, 20, None), (0, 1, 20, None),
                                     (1, 30, 20, None), (30, 1, 20, None)):
            with self.subTest(a=a, b=b, elapsed=elapsed):
                words = overlay._confirmed(records(6, a, 10, b), elapsed)
                self.assertEqual(words, ("일산", wanted) if wanted else ("일산",))

    def test_private_or_invalid_worker_output_is_not_echoed(self):
        for reply in (b"PRIVATE123", b"010-1234-5678", records(32, 0, 32, 0),
                      records(1, 86401, 1, 1), records(1, 0, 1, 0) + b"x", b"", b"\x01"):
            with self.subTest(reply=reply):
                self.assertEqual(overlay._confirmed(reply, 1.), ())

    def test_private_worker_caps_output_and_discards_diagnostics(self):
        env = {"SystemRoot": str(overlay._HELPER.parent), "API_KEY": "secret"}
        with patch.object(overlay, "os", SimpleNamespace(name="nt", environ=env)), \
                patch.object(overlay.subprocess, "Popen") as launch:
            proc = launch.return_value.__enter__.return_value
            proc.stdout.read.return_value = b"X" * 11
            proc.poll.return_value = None
            self.assertEqual(overlay._recognize(b"sample", time.monotonic() + 10.), b"")
            proc.stdout.read.assert_called_once_with(11)
            proc.kill.assert_called_once()
            proc.stdin.write.assert_called_once_with(b"sample")
            args, options = launch.call_args
            self.assertNotIn("sample", " ".join(args[0]))
            self.assertEqual(options["env"], {"SystemRoot": env["SystemRoot"]})
            self.assertEqual(options["stderr"], subprocess.DEVNULL)

    def test_requires_distinct_temporal_frames_and_consistent_size(self):
        a, b = frame(), frame(middle=151)
        bad = ((), ((1., a),), ((1., a), (1., b)), ((1., a), (21., a)), ((1., a), (.5, b)),
               ((1., a), (1.1, b)), ((1., a), (99., b)), ((0., a), (float('nan'), b)),
               ((False, a), (1., b)), ((0., a), (5., b), (4., b)), ((1., a), (21., bytearray(b))),
               ((1., a), (21., b[:-1])), ((1., b""), (21., b"z")), [(1., a)] * 49)
        with patch.object(overlay, "_recognize") as worker:
            for i, frames in enumerate(bad):
                with self.subTest(case=i):
                    self.assertEqual(overlay.read_overlay(frames, time.monotonic() + 10.), ())
            worker.assert_not_called()

    def test_deadline_reserve_stale_and_unavailable_engine(self):
        frames = ((1., frame()), (5., frame(middle=155)))
        with patch.object(overlay.time, "monotonic", return_value=100.), patch.object(overlay, "_recognize") as ocr:
            for deadline in (99., 102., float('inf'), float('nan'), None):
                self.assertEqual(overlay.read_overlay(frames, deadline), ())
            ocr.assert_not_called()
            ocr.return_value = records(1, 0, 1, 0)
            self.assertEqual(overlay.read_overlay(frames, 102.8), ("판교",))
            self.assertAlmostEqual(ocr.call_args.args[1], 100.8)
            for exc in (FileNotFoundError(), BrokenPipeError(), subprocess.TimeoutExpired("ocr", 1)):
                ocr.side_effect = exc
                self.assertEqual(overlay.read_overlay(frames, 111.), ())
                self.assertEqual(ocr.call_args.args[1], 103.)
        with patch.object(overlay.time, "monotonic", side_effect=(100., 103.)), \
                patch.object(overlay, "_recognize", return_value=records(1, 0, 1, 0)):
            self.assertEqual(overlay.read_overlay(frames, 111.), ())


if __name__ == "__main__":
    unittest.main()
