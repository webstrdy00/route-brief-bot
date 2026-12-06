"""Synthetic, offline trial inputs only. No real camera, model, Tk capture, or approved profile."""

import io
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import lane_trial as trial
from camera_probe import CameraProbeError


CAMERA = "[합성선] 시험교"
QUERY = trial.review._query(["--live", "--camera", CAMERA, "--road-type", "its", "--center", "127", "37"])


def record():
    return {"camera": CAMERA, "roi": [[.3, .3], [.7, .3], [.7, .7], [.3, .7]],
            "axis": [[.4, .5], [.6, .5]], "max_slow": .02, "max_step": .4, "min_queue": 3,
            "landmarks": [{"rect": rect, "gray": gray} for rect, gray in (
                ([.05, .1, .15, .2], [10, 10, 190, 190]*4), ([.75, .1, .85, .2], [220, 220, 20, 20]*4),
                ([.05, .7, .15, .8], [10]*8 + [210]*8))]}


def pattern(settings):
    rgb = bytearray(320*180*3)
    for mark in settings.landmarks:
        left, top, right, bottom = mark.rect
        xs = [round(320*(left + (right-left)*i/4)) for i in range(5)]
        ys = [round(180*(top + (bottom-top)*i/4)) for i in range(5)]
        for k, v in enumerate(mark.gray):
            row, col = divmod(k, 4)
            a, b = xs[col:col+2]
            for y in range(ys[row], ys[row+1]):
                rgb[3*(320*y+a):3*(320*y+b)] = bytes([v])*(3*(b-a))
    return bytes(rgb)


class TrialTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "lane_trial.json"
        self.path.write_text(json.dumps(record()), encoding="utf-8")
        self.settings = trial._load(QUERY, self.path)
        self.session = trial._Session(QUERY, self.settings)

    def test_unapproved_input_is_accepted_but_must_be_exact_and_bounded(self):
        self.assertFalse(hasattr(self.settings, "clock_offset_s"))
        self.assertFalse(hasattr(self.settings, "route_anchors"))
        for changes in ({"camera": CAMERA.replace("] ", "]")}, {"clock_offset_s": 0}, {"review": {}},
                        {"source": "https://bad.invalid/token"}, {"max_step": 0}, {"max_slow": True},
                        {"min_queue": 2}, {"max_slow": float("nan")}, {"landmarks": []},
                        {"axis": [[.5, .45], [.5, .45]]}):
            with self.subTest(key=list(changes)):
                self.path.write_text(json.dumps(record() | changes), encoding="utf-8")
                with self.assertRaises(CameraProbeError) as caught:
                    trial._load(QUERY, self.path)
                self.assertNotIn("bad.invalid", str(caught.exception))
        for data in (json.dumps(record())[:-1] + ',"min_queue":4}', ' '*33_000, '[]'):
            self.path.write_text(data, encoding="utf-8")
            with self.assertRaises(CameraProbeError):
                trial._load(QUERY, self.path)

    def test_offline_and_invalid_flags_never_read_settings_or_display_media(self):
        with patch.object(trial, "_load") as load, patch.object(trial.review, "_private_window") as window:
            text = io.StringIO()
            with redirect_stdout(text), redirect_stderr(text):
                self.assertEqual(trial.main([]), 0)
                self.assertEqual(trial.main(["--live", "--camera", "https://bad.invalid/token"]), 2)
            self.assertIn("lane_trial.py", text.getvalue())
            self.assertNotIn("bad.invalid", text.getvalue())
            load.assert_not_called()
            window.assert_not_called()

    def test_catalog_original_name_can_be_copied_but_mismatched_spelling_cannot_fetch(self):
        name = Mock()
        variant = CAMERA.replace("] ", "]")
        with patch.object(trial.review, "_catalog_camera", return_value=(variant, "private-url")), \
                patch.object(trial, "fetch_window") as fetch, self.assertRaises(CameraProbeError):
            self.session.acquire(name)
        name.assert_called_once_with(variant)
        fetch.assert_not_called()
        self.assertFalse(self.session.frames)

    def test_still_reviewer_displays_catalog_name_not_requested_variant_or_url(self):
        name = Mock()
        q = trial.review._query(["--live"])
        row = dict(cctvname=q.names[1], coordx=127.05, coordy=37.4,
                   cctvurl="https://cctvsec.ktict.co.kr/test.m3u8?token=private")
        with patch.object(trial.probe, "prepare_catalog", return_value="test"), \
                patch.object(trial.probe, "fetch_catalog", return_value=[row]), \
                patch.object(trial.probe, "_fetch_hls", return_value=Mock(segment=b"synthetic")), \
                patch.object(trial.probe, "_run", return_value=bytes(trial.review.DETAIL_FRAME_BYTES)):
            trial.review._frame(q, on_name=name)
        name.assert_called_once_with(row["cctvname"])

    def test_samples_are_scene_gated_all_41_presentation_only_and_strictly_disjoint(self):
        rgb = pattern(self.settings)
        frames = tuple((100 + .5*i, rgb) for i in range(41))
        name = Mock()
        with patch.object(trial.review, "_catalog_camera", return_value=(CAMERA, "private-url")), \
                patch.object(trial, "fetch_window") as fetch, patch.object(trial, "assess_lane") as assess:
            for bad in (frames[:-1], frames[:20] + ((110., bytes(len(rgb))),) + frames[21:]):
                fetch.return_value = bad
                with self.assertRaises(CameraProbeError):
                    self.session.acquire(name)
                self.assertFalse(self.session.frames)
                self.assertIsNone(self.session.last_end)
            fetch.return_value = frames
            self.session.acquire(name)
            self.assertEqual(fetch.call_args.kwargs, {"clock_offset_s": 0, "uncertainty_s": .5, "detailed": True})
            self.assertEqual((self.session.frames[0][0], self.session.frames[-1][0]), (0, 20))
            self.assertEqual(self.session.last_end, 120)
            with self.assertRaises(CameraProbeError):
                self.session.acquire(name)
            assess.assert_not_called()
            self.session.shown = 41
            assess.return_value = True, False
            self.session.submit(("양성", "음성"))
            for start in (100, 115, 120):
                fetch.return_value = tuple((start + .5*i, rgb) for i in range(41))
                with self.assertRaises(CameraProbeError):
                    self.session.acquire(name)
                self.assertFalse(self.session.frames)
                self.assertEqual(self.session.last_end, 120)
            fetch.return_value = tuple((121 + .5*i, rgb) for i in range(41))
            self.session.acquire(name)
            self.assertEqual(self.session.last_end, 141)

    def test_both_labels_after_full_playback_before_first_prediction_and_exactly_once(self):
        frames = tuple((.5*i, b"synthetic") for i in range(41))
        with patch.object(trial, "_sample", return_value=(20., frames)), \
                patch.object(trial, "assess_lane", return_value=(True, None)) as assess:
            self.session.acquire(Mock())
            for n, labels in ((0, ("양성", "양성")), (40, ("양성", "음성")), (41, ("양성", ""))):
                self.session.shown = n
                with self.assertRaises(CameraProbeError):
                    self.session.submit(labels)
                assess.assert_not_called()
            self.session.replay()
            self.assertEqual(self.session.shown, 0)
            self.session.shown = 41
            pred, cells, reason = self.session.submit(("음성", "양성"))
            self.assertEqual((pred, cells, reason), ((True, None), ("FP", "A+"), ""))
            self.assertEqual(tuple(dict(x) for x in self.session.totals), ({"FP": 1}, {"A+": 1}))
            self.assertFalse(self.session.frames)
            with self.assertRaises(CameraProbeError):
                self.session.submit(("양성", "음성"))
            assess.assert_called_once()

    def test_all_outcomes_and_unavailable_model_are_not_normal_traffic(self):
        expected = (("TP", "FN", "A+"), ("FP", "TN", "A-"), ("GT?", "GT?", "GT?A"))
        for truth, cells in zip(("양성", "음성", "불확실"), expected):
            self.assertEqual(tuple(trial._cell(truth, model) for model in (True, False, None)), cells)
        self.session.frames = tuple((.5*i, b"synthetic") for i in range(41))
        self.session.shown = 41
        with patch.object(trial, "assess_lane", side_effect=CameraProbeError("로컬 모델 없음")):
            pred, cells, why = self.session.submit(("불확실", "음성"))
        self.assertEqual((pred, cells, why), ((None, None), ("GT?A", "A-"), "로컬 모델 없음"))
        self.assertEqual([sum(c.values()) for c in self.session.totals], [1, 1])
        self.assertEqual(self.session.totals[1]["TN"], 0)

    def test_operator_crossing_line_is_clipped_and_perpendicular_in_detector_coordinates(self):
        endpoints = trial._gate(self.settings.roi, self.settings.axis)
        self.assertEqual(sorted(endpoints), [(.5, .3), (.5, .7)])
        diagonal = ((.4, .4), (.6, .6))
        endpoints = trial._gate(self.settings.roi, diagonal)
        self.assertEqual(len(endpoints), 2)
        for x, y in endpoints:
            self.assertAlmostEqual(x+y, 1)
        self.assertNotEqual(endpoints[0], endpoints[1])

    def test_review_receipt_orders_fp_before_tn_and_keeps_abstentions_separate(self):
        text = trial._tracking_receipt((Counter(TP=2, FP=1, TN=3, FN=4),
                                        Counter({"TN": 5, "A+": 9, "GT?": 6})))
        self.assertEqual(json.loads(text.splitlines()[-1]), {"passage": [2, 1, 3, 4], "queue": [0, 0, 5, 0]})
        self.assertIn("A+ 9", text)
        self.assertIn("GT? 6", text)


if __name__ == "__main__":
    unittest.main()
