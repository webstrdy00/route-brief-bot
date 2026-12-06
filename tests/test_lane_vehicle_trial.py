"""Synthetic offline box-trial tests. No catalog, model, camera, or human field labels."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

import lane_vehicle_trial as vehicle
from camera_probe import CameraProbeError
from camera_window import DETAIL_FRAME_BYTES, PREVIEW_FRAME_BYTES
from lane_vision import Box


CAMERA = "[합성선] 시험교"
FLAGS = ["--live", "--camera", CAMERA, "--road-type", "its", "--center", "127", "37"]
ROI = ((0., .25), (.75, .25), (.75, 1.), (0., 1.))
RGB = bytes(DETAIL_FRAME_BYTES)
MID = b"M" * DETAIL_FRAME_BYTES


def window(start):
    return tuple((start + i / 2, MID if i == 20 else RGB) for i in range(41))


class VehicleTrialTests(unittest.TestCase):
    def setUp(self):
        self.query = vehicle.review._query(FLAGS)
        self.settings = SimpleNamespace(roi=ROI, camera=CAMERA)
        self.session = vehicle._Session(self.query, self.settings)

    def test_no_args_invalid_input_and_window_refusal_do_not_fetch_or_score(self):
        output = io.StringIO()
        with patch.object(vehicle.trial, "_load", return_value=self.settings) as load, \
                patch.object(vehicle.review, "_private_window", side_effect=CameraProbeError("창 미지원")) as private, \
                patch.object(vehicle.trial, "_sample") as sample, patch.object(vehicle.vision, "_detect_window") as detect, \
                redirect_stdout(output), redirect_stderr(output):
            self.assertEqual(vehicle.main([]), 0)
            self.assertEqual(vehicle.main(["--live", "--camera", "https://invalid.test/secret"]), 2)
            load.assert_not_called()
            private.assert_not_called()
            self.assertEqual(vehicle.main(FLAGS), 1)
            private.assert_called_once()
            self.assertIn("lane_vehicle_trial.py", output.getvalue())
            self.assertNotIn("secret", output.getvalue())
            sample.assert_not_called()
            detect.assert_not_called()

    def test_standalone_file_mode_owns_one_loop_and_waits_for_explicit_capture(self):
        tk, root = Mock(), Mock()
        with (patch.object(vehicle.trial, "_load", return_value=self.settings) as load,
              patch.object(vehicle.review, "_private_window", side_effect=lambda title, show: show(tk, root)),
              patch.object(vehicle.trial, "_sample") as sample, patch.object(vehicle.vision, "_detect_window") as detect):
            self.assertEqual(vehicle.main(FLAGS), 0)
            load.assert_called_once_with(self.query)
            root.mainloop.assert_called_once_with()
            sample.assert_not_called()
            detect.assert_not_called()

    def test_exact_name_all_frames_gated_and_only_disjoint_midpoints_presented(self):
        s = self.session
        name = Mock()
        with patch.object(vehicle.review, "_catalog_camera") as catalog, patch.object(vehicle.trial, "fetch_window") as fetch, \
                patch.object(vehicle.trial.calibration, "scene_matches") as scene, patch.object(vehicle.vision, "_detect_window") as detect:
            catalog.return_value = CAMERA.replace("] ", "]"), "synthetic-url"
            with self.assertRaises(CameraProbeError):
                s.acquire(name)
            name.assert_called_once_with(catalog.return_value[0])
            fetch.assert_not_called()
            catalog.return_value = CAMERA, "synthetic-url"
            fetch.side_effect = CameraProbeError(vehicle._STALE)
            with self.assertRaisesRegex(CameraProbeError, "HLS 재생") as caught:
                s.acquire(name)
            self.assertNotIn(vehicle._STALE, str(caught.exception))
            fetch.side_effect = None
            frames = window(100)
            fetch.return_value = frames
            scene.return_value = False
            with self.assertRaises(CameraProbeError):
                s.acquire(name)
            scene.assert_called_once_with(self.settings, frames)
            self.assertIsNone(s.frame)
            self.assertIsNone(s.last_end)
            scene.return_value = True
            for bad in (frames[:-1], frames[:-1] + ((120., bytes(PREVIEW_FRAME_BYTES)),)):
                fetch.return_value = bad
                with self.assertRaises(CameraProbeError):
                    s.acquire(name)
                self.assertIsNone(s.last_end)
                self.assertIsNone(s.frame)
            fetch.return_value = frames
            s.acquire(name)
            self.assertEqual(name.call_args.args, (CAMERA,))
            self.assertTrue(fetch.call_args.kwargs["detailed"])
            self.assertEqual(s.frame[0], 10.)
            self.assertIs(s.frame[1], MID)
            self.assertEqual(s.last_end, 120.)
            with self.assertRaises(CameraProbeError):
                s.acquire(name)
            s.submit("unscorable")
            for start in (100, 119.5, 120):  # even one shared endpoint is rejected
                fetch.return_value = window(start)
                with self.assertRaises(CameraProbeError):
                    s.acquire(name)
                self.assertEqual(s.last_end, 120.)
                self.assertIsNone(s.frame)
            fetch.return_value = window(120.5)
            s.acquire(name)
            self.assertEqual(s.last_end, 140.5)
            self.assertEqual(s.totals, {"창": 1, "GT?": 1})
            detect.assert_not_called()

    def test_full_image_coords_clipped_tiny_and_lane_edge_truth_in_either_winding(self):
        for roi in (ROI, ROI[::-1]):
            # 1x1, touches image left and polygon top. Another vehicle extends
            # across the right polygon edge but its foot is ON the edge.
            self.assertEqual(vehicle._truth_box((1, 90), (0, 89), roi), (0., 89/360, 1/640, .25))
            self.assertEqual(vehicle._truth_box((640, 360), (320, 180), roi), (.5, .5, 1., 1.))
            for a, b in (((321, 180), (640, 360)), ((0, 10), (10, 89)), ((12, 90), (12, 100)),
                         ((-1, 90), (1, 100)), ((1, 90), (641, 100)), ((0, 90), (1, 361)),
                         ((True, 90), (1, 100)), ((1, 90), (1, float("nan"))), ((), (1, 90))):
                with self.subTest(a=a, b=b), self.assertRaises(CameraProbeError):
                    vehicle._truth_box(a, b, roi)

    def test_no_inference_until_truth_locked_once_undo_and_iou_match(self):
        s = self.session
        hit = Box(.0, .25, .25, .75, 0, .95)  # IoU exactly .5 with the larger GT.
        duplicate = hit._replace(confidence=.7)

        def locked(frames, roi, deadline):
            self.assertIsNone(s.frame)
            self.assertFalse(s.boxes)
            self.assertEqual(len(frames), 1)
            self.assertIs(frames[0][1], MID)
            self.assertEqual(roi, ROI)
            self.assertGreater(deadline, vehicle.time.monotonic())
            return [[duplicate, hit]]

        with patch.object(vehicle.trial, "_sample", return_value=(120., window(0))) as sample, \
                patch.object(vehicle.vision, "_detect_window", side_effect=locked) as detect:
            with self.assertRaises(CameraProbeError):
                s.add((0, 90), (320, 270))
            s.acquire(Mock())
            self.assertIsNone(sample.call_args.args[2])
            for invalid in (None, "boxes", "implicit-empty"):
                with self.assertRaises(CameraProbeError):
                    s.submit(invalid)
            s.add((320, 270), (0, 90))
            s.add((319, 95), (318, 94))
            s.undo()
            s.add((1, 90), (0, 89))  # retained FN; production min-size / edge filters would reject it
            self.assertEqual(len(s.boxes), 2)
            with self.assertRaises(CameraProbeError):
                s.submit("empty")
            detect.assert_not_called()
            counts, reason = s.submit("boxes")
            self.assertEqual((counts["TP"], counts["FP"], counts["FN"], counts["빈창TN"], reason), (1, 1, 1, 0, ""))
            self.assertEqual(s.totals, counts)
            for kind in ("boxes", "empty", "unscorable"):
                with self.assertRaises(CameraProbeError):
                    s.submit(kind)
            detect.assert_called_once()
            self.assertEqual(s.last_end, 120.)

    def test_copyable_review_counts_only_fully_correct_distinct_positive_stills(self):
        s = self.session
        tk, root = Mock(), Mock()
        tk.StringVar.side_effect = lambda *args: Mock()
        vehicle._annotate(tk, root, s)
        receipt = tk.Entry.call_args.kwargs["textvariable"]
        self.assertEqual(tk.Entry.call_args.kwargs["state"], "readonly")
        buttons = {c.kwargs["text"]: c.kwargs["command"] for c in tk.Button.call_args_list}
        xs = (0, 160, 320)
        hits = [Box(x/640, .25, (x+80)/640, .5, 0, .95) for x in xs]
        # Truth box count, model boxes, accumulated fully matched positive windows and TP/FP/empty-TN/FN.
        cases = ((3, hits, 1, [3, 0, 0, 0]), (1, hits[:1], 2, [4, 0, 0, 0]),
                 (1, hits[:1], 3, [5, 0, 0, 0]), (2, hits[:1], 3, [6, 0, 0, 1]),
                 (1, hits[:2], 3, [7, 1, 0, 1]), (0, [], 3, [7, 1, 1, 1]))
        with (patch.object(vehicle.review, "_catalog_camera", return_value=(CAMERA, "synthetic-url")),
              patch.object(vehicle.trial, "fetch_window", side_effect=(window(100+i*21) for i in range(len(cases)))),
              patch.object(vehicle.trial.calibration, "scene_matches", return_value=True),
              patch.object(vehicle.vision, "_detect_window") as detect):
            for n, predictions, positive_windows, counts in cases:
                buttons["새 구간 조회"]()
                receipt.set.assert_called_with("")  # Prior model scores hidden until labels are locked.
                for x in xs[:n]:
                    s.add((x, 90), (x+80, 180))
                detect.return_value = [predictions]
                buttons["모든 차량 상자 확정" if n else "차량 0대 확정"]()
                self.assertEqual(json.loads(receipt.set.call_args.args[0]), {
                    "vehicle_positive_windows": positive_windows, "validation_counts": {"vehicles": counts}})

    def test_explicit_empty_false_positive_miss_and_abstentions_stay_distinct(self):
        s = self.session
        candidate = Box(.1, .2, .3, .4, 0, .95)
        with patch.object(vehicle.vision, "_detect_window", side_effect=(
                [[]], [[candidate]], [[]], CameraProbeError("모델 없음"), CameraProbeError("시간 초과"),
                [[candidate._replace(confidence=float("nan"))]], [{}])) as detect:
            for kind, expected in (("empty", {"빈창TN": 1}), ("empty", {"FP": 1}), ("boxes", {"FN": 1}),
                                   ("empty", {"A0": 1}), ("boxes", {"A+": 1}), ("empty", {"A0": 1}),
                                   ("empty", {"A0": 1}), ("unscorable", {"GT?": 1})):
                s.frame = (10., MID)
                if kind != "empty":
                    s.add((30, 75), (95, 105))  # Partial work on the unscorable still isn't labelled truth.
                counts, _ = s.submit(kind)
                self.assertEqual({k: v for k, v in counts.items() if k not in ("창", "채점창") and v}, expected)
                self.assertEqual(counts["양성창"], 0)
                self.assertIsNone(s.frame)
                self.assertFalse(s.boxes)
            self.assertEqual(detect.call_count, 7)  # No run at all for operator abstention.
            self.assertEqual(+s.totals, {"창": 8, "채점창": 3, "빈창TN": 1, "FP": 1, "FN": 1, "A0": 3, "A+": 1, "GT?": 1})


if __name__ == "__main__":
    unittest.main()
