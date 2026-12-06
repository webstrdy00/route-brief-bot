"""Offline editor checks. Synthetic patterns only; no Tk display, keys, catalog or media I/O."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

import camera_probe as probe
import lane_review as review
import lane_trial as trial
import lane_vehicle_trial as vehicle
from lane_calibration import validate_image_fields


class ReviewTests(unittest.TestCase):
    def test_offline_invalid_and_partial_choices_never_open_view_or_echo_input(self):
        flags = ["--live", "--camera", "가상교", "--road-type", "its"]
        with patch.object(review, "_review") as opened:
            for argv, status in (([], 0), (["--trial"], 2), (["--live", "--tri"], 2),
                                 (["--trial", *flags[1:], "--center", "127", "37"], 2),
                                 (["--li"], 2), (flags, 2), (flags[1:] + ["--center", "127", "37"], 2),
                                 (flags + ["--bbox", "125", "131", "34", "38"], 2),
                                 (flags + ["--center", "nan", "37"], 2),
                                 (flags + ["--center", "127", "37", "--bbox", "0", "1", "0", "1"], 2),
                                 (["--live", "--road-type", "other", "--center", "127", "37.123456"], 2),
                                 (["--live", "--camera", "https://secret.invalid/token"], 2)):
                with self.subTest(argv=argv):
                    text = io.StringIO()
                    with redirect_stdout(text), redirect_stderr(text):
                        self.assertEqual(review.main(argv), status)
                    for private in ("secret", "37.123456", "https://"):
                        self.assertNotIn(private, text.getvalue())
            opened.assert_not_called()

    def test_trial_switch_only_changes_explicit_editor_launch_not_other_camera_tools(self):
        flags = ["--live", "--camera", "가상교", "--road-type", "its", "--center", "127", "37"]
        with self.assertRaises(ValueError):
            review._query(flags + ["--trial"])  # Shared parser for file-based trials and clock review.
        with patch.object(review, "_review") as opened:
            self.assertEqual(review.main(flags), 0)
            self.assertFalse(opened.call_args.args[0].trial)
            self.assertEqual(review.main(flags + ["--trial"]), 0)
            q = opened.call_args.args[0]
            self.assertTrue(q.trial)
            self.assertEqual(q.names, ("가상교",))

    def test_explicit_exact_name_and_bounded_public_center_or_bbox(self):
        flags = ["--live", "--camera", "가상교", "--road-type", "its"]
        a = review._query(flags + ["--center", "127", "37"])
        b = review._query(flags + ["--bbox", "126.96", "127.04", "36.96", "37.04"])
        self.assertEqual(a, b)
        self.assertEqual((a.names, a.road_type), (("가상교",), "its"))
        self.assertEqual(tuple(map(float, a.bounds)), (126.96, 127.04, 36.96, 37.04))

    def test_wrong_duplicate_or_unsupported_view_never_fetches_media(self):
        query = review._query(["--live"])
        target = dict(cctvname=query.names[0], coordx=127.05, coordy=37.4,
                      cctvurl="https://cctvsec.ktict.co.kr/test.m3u8")
        with patch.object(probe, "prepare_catalog", return_value="test"), patch.object(probe, "fetch_catalog") as rows, \
                patch.object(probe, "_fetch_hls") as fetch:
            for values in ([dict(target, cctvname=query.names[0] + "2")], [target, target],
                           [target, dict(target, cctvname=query.names[1])], [dict(target, coordy=38)],
                           [dict(target, cctvurl="https://fake.invalid/test.m3u8")],
                           [dict(target, cctvformat="jpeg")]):
                rows.return_value = values
                with self.assertRaises(probe.CameraProbeError):
                    review._frame(query)
            fetch.assert_not_called()

    def test_decoder_is_one_fixed_size_rgb_frame_from_stdin_only(self):
        query = review._query(["--live"])
        row = dict(cctvname=query.names[0], coordx=127.05, coordy=37.4,
                   cctvurl="https://cctvsec.ktict.co.kr/test.m3u8?token=test")
        detail = bytes(range(256)) * (640*360*3 // 256)
        with patch.object(probe, "prepare_catalog", return_value="test"), \
                patch.object(probe, "fetch_catalog", return_value=[row]), \
                patch.object(probe, "_fetch_hls", return_value=SimpleNamespace(segment=b"synthetic")), \
                patch.object(probe, "_run", return_value=detail) as run:
            self.assertEqual(review._frame(query), review.preview_rgb(detail))
            args, data = run.call_args.args[:2]
            self.assertEqual(data, b"synthetic")
            for flag, expected in (("-frames:v", "1"), ("-vf", "scale=640:360"), ("-pix_fmt", "rgb24"),
                                   ("-protocol_whitelist", "pipe"), ("-i", "pipe:0")):
                self.assertEqual(args[args.index(flag)+1], expected)
            self.assertEqual(args[-1], "pipe:1")
            self.assertNotIn("https", str(args))
            run.return_value = bytes(320*180*3)  # Looks like a preview, but is a truncated detail frame.
            with self.assertRaises(probe.CameraProbeError):
                review._frame(query)

    def test_still_timeouts_report_stage_without_retrying_or_disclosing_private_inputs(self):
        query = review._query(["--live"])
        for index, stage in enumerate(("카메라 목록·전송 도구 확인", "재생목록·영상 구간 수신", "첫 화면 디코딩")):
            with (self.subTest(stage=stage),
                  patch.object(review, "_catalog_camera", return_value=("camera", "private-url")) as catalog,
                  patch.object(probe, "_fetch_hls", return_value=SimpleNamespace(segment=b"private-frame")) as fetch,
                  patch.object(probe, "_run") as decode):
                steps = (catalog, fetch, decode)
                steps[index].side_effect = probe.CameraProbeError(probe.TIMEOUT)
                with self.assertRaises(probe.CameraProbeError) as error:
                    review._frame(query)
                self.assertEqual(str(error.exception), f"{stage}: {probe.TIMEOUT}")
                self.assertEqual([s.call_count for s in steps], [int(i <= index) for i in range(3)])

    def test_canvas_coordinates_axis_order_reversed_rect_corners_and_undo(self):
        m = review._Marks()
        m.click("axis", 480, 270)
        m.click("axis", 160, 90)
        self.assertEqual(m.axis, [[.75, .75], [.25, .25]])
        for bad in (("axis", 1, 1), ("roi", 640, 100), ("roi", 0, -1), ("arbitrary", 0, 0)):
            with self.assertRaises(probe.CameraProbeError):
                m.click(*bad)
        m.click("landmarks", 128, 36)
        m.click("landmarks", 64, 72)
        self.assertEqual(m.rectangles(), [[.1, .1, .2, .2]])
        m.undo("landmarks")
        self.assertFalse(m.rectangles())
        self.assertEqual(len(m.corners), 1)
        m.undo("axis")
        self.assertEqual(m.axis, [[.75, .75]])

    @staticmethod
    def synthetic_choices():
        # Three distinct immobile synthetic shapes outside the polygon; never a real preset.
        m = review._Marks()
        rgb = bytearray(320*180*3)
        for x, y in ((192, 90), (448, 90), (448, 270), (192, 270)):
            m.click("roi", x, y)
        m.click("axis", 320, 216)
        m.click("axis", 320, 144)
        for i, (left, top) in enumerate(((16, 18), (240, 18), (16, 135))):
            m.click("landmarks", 2*left, 2*top)
            m.click("landmarks", 2*(left+32), 2*(top+18))
            for y in range(top, top+18):
                for x in range(left, left+32):
                    right, bottom = x-left >= 16, y-top >= 9
                    v = 220 if (right, bottom, right != bottom)[i] else 20
                    start = 3*(y*320+x)
                    rgb[start:start+3] = bytes([v])*3
        return m, bytes(rgb)

    def test_numeric_fragment_imports_unchanged_only_after_geometry_and_landmarks_pass(self):
        m, rgb = self.synthetic_choices()
        with self.assertRaises(probe.CameraProbeError):
            review._Marks().fragment(rgb)
        with self.assertRaises(probe.CameraProbeError):
            m.fragment(bytes(len(rgb)))  # Uniform patches cannot identify a preset.
        data = json.loads(m.fragment(rgb))
        validate_image_fields(data)
        self.assertEqual(set(data), {"roi", "axis", "landmarks"})
        self.assertEqual(data["axis"], [[.5, .6], [.5, .4]])
        for mark in data["landmarks"]:
            self.assertEqual(set(mark), {"gray", "rect"})
            self.assertEqual(len(mark["gray"]), 16)
            self.assertTrue(all(type(x) is int and 0 <= x <= 255 for x in mark["gray"]))
        m.click("landmarks", 500, 245)
        with self.assertRaises(probe.CameraProbeError):
            m.fragment(rgb)  # A half-finished fourth rectangle cannot silently disappear.
        m.undo("landmarks")
        m.corners[-2:] = m.corners[:2]
        with self.assertRaises(probe.CameraProbeError):
            m.fragment(rgb)  # Reused/too-close landmarks.

    def test_window_protection_failure_precedes_all_catalog_or_media_io(self):
        for flags in (["--live"], ["--live", "--trial"]):
            root = Mock()
            tk = SimpleNamespace(Tk=lambda: root, TclError=RuntimeError)
            with patch.object(review.os, "name", "nt"), patch.dict("sys.modules", tkinter=tk), \
                    patch.object(review, "_protect", side_effect=probe.CameraProbeError("창 미지원")), \
                    patch.object(review, "_frame") as fetch, self.assertRaises(probe.CameraProbeError):
                review._review(review._query(flags, allow_trial=True))
            fetch.assert_not_called()
            root.destroy.assert_called_once_with()

    def test_closing_without_submission_cannot_copy_output_or_export(self):
        start = Mock()
        for handoff in (None, start):
            root, tk = Mock(), Mock()
            with patch.object(review._Marks, "image_fields") as export:
                review._editor(tk, root, bytes(320*180*3), close=root.destroy, start_trial=handoff)
                buttons = {c.kwargs["text"]: c.kwargs["command"] for c in tk.Button.call_args_list}
                self.assertEqual("검사·JSON 보기" in buttons, handoff is None)
                for text in ("⑤ 통과·대기열 블라인드 시험 시작", "⑤ 차량 상자 블라인드 시험 시작"):
                    self.assertEqual(text in buttons, handoff is not None)
                if handoff is None:
                    tk.Entry.assert_not_called()
                buttons["종료"]()
                root.destroy.assert_called_once_with()
                root.clipboard_append.assert_not_called()
                export.assert_not_called()
                start.assert_not_called()
                tk.Text.return_value.insert.assert_not_called()

    def test_initial_transport_failure_keeps_private_manual_retry_without_scoring(self):
        root, tk = Mock(), Mock()
        query = review._query(["--live", "--trial"], allow_trial=True)
        tk.StringVar.return_value.get.return_value = query.names[0]
        with (patch.object(review, "_frame", side_effect=[probe.CameraProbeError("전송 실패"), b"synthetic"]) as fetch,
              patch.object(review, "_editor") as editor):
            review._mount_review(tk, root, query)
            editor.assert_not_called()
            root.title.assert_called_with("로컬 화면 검수 · 화면 미수신")
            self.assertEqual(fetch.call_count, 1)
            buttons = {c.kwargs["text"]: c.kwargs["command"] for c in tk.Button.call_args_list}
            buttons["화면 다시 조회"]()
            self.assertEqual(fetch.call_count, 2)
            root.after_cancel.assert_called_once()
            editor.assert_called_once()
            root.title.assert_called_with("로컬 화면 검수 · 차로 선택 · " + query.names[0])

    def test_trial_button_locks_still_identity_current_geometry_and_thresholds_in_one_protected_window(self):
        q = review._query(["--live", "--trial"], allow_trial=True)
        marks, rgb = self.synthetic_choices()
        tk, root, name = Mock(), Mock(), Mock()
        tk.Tk.return_value, tk.TclError = root, RuntimeError
        entries = [Mock(), Mock(), Mock()]
        tk.Entry.side_effect = entries
        name.set.side_effect = lambda value: setattr(name.get, "return_value", value)

        def frame(query, *, on_name):
            self.assertEqual(query, q)
            protect.assert_called_once_with(root)
            on_name(q.names[1])  # Catalog returned the alternate spelling, not names[0].
            return rgb

        def click(text):
            next(c.kwargs["command"] for c in tk.Button.call_args_list if c.kwargs["text"] == text)()

        def set_thresholds(slow, step, queue):
            for entry, value in zip(entries, (slow, step, queue)):
                entry.get.return_value = value

        def operate():
            self.assertEqual(root.mainloop.call_count, 1)
            blind.assert_not_called()
            tk.Text.assert_not_called()  # No JSON box in handoff mode.
            self.assertEqual([e.insert.call_args.args[1] for e in entries], ["0.02", "0.4", "3"])
            start = "⑤ 통과·대기열 블라인드 시험 시작"
            name.set(q.names[0])  # Cosmetic UI state must not substitute a different catalog identity.
            set_thresholds("0.02", "0.4", "3")
            marks.roi[0], marks.roi[1] = marks.roi[1], marks.roi[0]  # Crossed boundary.
            click(start)
            blind.assert_not_called()
            marks.roi[0], marks.roi[1] = marks.roi[1], marks.roi[0]
            for bad in (("bad", "0.4", "3"), ("nan", "0.4", "3"), ("0.4", "0.4", "3"),
                        ("0.02", "2.1", "3"), ("0.02", "0.4", "2"), ("0.02", "0.4", "3.5")):
                set_thresholds(*bad)
                click(start)
                blind.assert_not_called()
                root.after_cancel.assert_not_called()
                tk.Frame.return_value.destroy.assert_not_called()
            set_thresholds("0.03", "0.5", "4")
            click(start)
            blind.assert_called_once()
            window, owner, session = blind.call_args.args
            self.assertIs(window, tk)
            self.assertIs(owner, root)
            s = session.settings
            self.assertEqual((s.camera, s.max_slow, s.max_step, s.min_queue), (q.names[1], .03, .5, 4))
            self.assertEqual(s.roi, tuple(map(tuple, marks.roi)))
            self.assertEqual(s.axis, tuple(map(tuple, marks.axis)))
            self.assertEqual([mark.rect for mark in s.landmarks], list(map(tuple, marks.rectangles())))
            self.assertFalse(hasattr(s, "clock_offset_s") or hasattr(s, "route_anchors"))
            root.after_cancel.assert_called_once_with(root.after.return_value)
            tk.Frame.return_value.destroy.assert_called_once_with()
            catalog.assert_not_called()  # No first window fetched until explicitly requested.
            click("새 구간 조회")
            catalog.assert_called_once()
            fetch.assert_not_called()  # Different spelling on the next lookup: no media or inference.
            assess.assert_not_called()
            self.assertFalse(session.frames)
            # Retry the first sample on the right camera, now with detailed frames
            # showing exactly the synthetic geometry chosen in the still editor.
            catalog.return_value = (q.names[1], "synthetic")
            stride = review._WIDTH * 3
            detail = b"".join(b"".join(rgb[i:i+3] * 2 for i in range(row, row+stride, 3)) * 2
                              for row in range(0, len(rgb), stride))
            fetch.return_value = tuple((100 + i / 2, detail) for i in range(41))
            click("새 구간 조회")
            fetch.assert_called_once()
            self.assertEqual((session.shown, len(session.frames)), (1, 41))
            self.assertEqual(root.after.call_args.args[0], 500)  # Next frame scheduled on the same owned loop.
            assess.assert_not_called()

        root.mainloop.side_effect = operate
        with patch.object(review.os, "name", "nt"), patch.dict("sys.modules", tkinter=tk), \
                patch.object(review, "_protect") as protect, patch.object(review, "_frame", side_effect=frame), \
                patch.object(review, "_catalog_label", return_value=name), patch.object(review, "_Marks", return_value=marks), \
                patch.object(trial, "_load", side_effect=AssertionError("unexpected file access")), \
                patch.object(trial, "_trial", wraps=trial._trial) as blind, \
                patch.object(review, "_catalog_camera", return_value=(q.names[0], "unused")) as catalog, \
                patch.object(trial, "fetch_window") as fetch, patch.object(trial, "assess_lane") as assess:
            self.assertEqual(review.main(["--live", "--trial"]), 0)
        tk.Tk.assert_called_once_with()
        root.mainloop.assert_called_once_with()

    def test_vehicle_button_rejects_bad_geometry_then_mounts_blind_box_trial_without_io(self):
        q = review._query(["--live", "--trial"], allow_trial=True)
        marks, rgb = self.synthetic_choices()
        tk, root = Mock(), Mock()
        name = tk.StringVar.return_value
        name.set.side_effect = lambda value: setattr(name.get, "return_value", value)
        tk.Entry.return_value.get.side_effect = ("0.03", "0.5", "4") * 2

        def still(query, *, on_name):
            on_name(q.names[1])  # The catalog used the second exact spelling.
            return rgb

        def click(text):
            next(c.kwargs["command"] for c in tk.Button.call_args_list if c.kwargs["text"] == text)()

        with (patch.object(review, "_frame", side_effect=still) as frame,
              patch.object(review, "_Marks", return_value=marks),
              patch.object(trial, "_load") as load, patch("pathlib.Path.open") as path_open,
              patch("builtins.open") as file_open, patch.object(trial, "_trial") as tracking,
              patch.object(vehicle, "_annotate", wraps=vehicle._annotate) as annotate,
              patch.object(trial, "_sample") as sample, patch.object(vehicle.vision, "_detect_window") as detect):
            review._mount_review(tk, root, q)
            frame.assert_called_once()
            name.set(q.names[0])  # Cosmetic edit must not change the handoff identity.
            start = "⑤ 차량 상자 블라인드 시험 시작"
            marks.roi[0], marks.roi[1] = marks.roi[1], marks.roi[0]
            click(start)
            annotate.assert_not_called()
            root.after_cancel.assert_not_called()
            tk.Frame.return_value.destroy.assert_not_called()

            marks.roi[0], marks.roi[1] = marks.roi[1], marks.roi[0]
            expected = trial._settings(q, dict(marks.image_fields(rgb), camera=q.names[1],
                                               max_slow=.03, max_step=.5, min_queue=4))
            click(start)
            annotate.assert_called_once()
            owner_tk, owner_root, session = annotate.call_args.args
            self.assertIs(owner_tk, tk)
            self.assertIs(owner_root, root)
            self.assertIsInstance(session, vehicle._Session)
            self.assertEqual(session.settings, expected)
            self.assertIsNone(session.frame)
            root.after_cancel.assert_called_once_with(root.after.return_value)
            tk.Frame.return_value.destroy.assert_called_once_with()
            root.mainloop.assert_not_called()
            tk.Tk.assert_not_called()
            tracking.assert_not_called()
            sample.assert_not_called()
            detect.assert_not_called()

            # Only an explicit fetch may supply a still; it cannot reuse the editor pixels.
            detail = bytes(vehicle.DETAIL_FRAME_BYTES)
            sample.return_value = 120., tuple((i / 2, detail) for i in range(41))
            click("새 구간 조회")
            sample.assert_called_once_with(q, expected, None, name.set)
            self.assertEqual(session.frame, (10., detail))
            detect.assert_not_called()
            detect.return_value = [[]]
            click("차량 0대 확정")
            detect.assert_called_once()
            self.assertIsNone(session.frame)
            self.assertEqual(session.totals["빈창TN"], 1)
            frame.assert_called_once()
            load.assert_not_called()
            path_open.assert_not_called()
            file_open.assert_not_called()


if __name__ == "__main__":
    unittest.main()
