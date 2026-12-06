"""Offline window tests; run the native tensor tests with the project lane interpreter."""

import hashlib
import io
import json
import math
import random
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from camera_probe import CameraProbeError, TIMEOUT
from lane_calibration import Landmark, landmark_template, scene_matches
import lane_vision as vision
import install_lane_model as installer


ROI = ((.08, .18), (.92, .18), (.92, .82), (.08, .82))
PROFILE = SimpleNamespace(roi=ROI, axis=((.20, .53), (.80, .53)), max_slow=.008,
                          max_step=.14, min_queue=3)


def vehicle(x, y=.53):
    return vision.Box(x - .030, y - .090, x + .030, y, 7, .90)


class LocalizationTests(unittest.TestCase):
    def test_winner_flip_does_not_turn_one_vehicle_into_a_jump(self):
        a = vehicle(.4)
        b = vehicle(.405)._replace(confidence=.89)
        first, = vision._localize((a, b))
        second, = vision._localize((a._replace(confidence=.89), b._replace(confidence=.90)))
        self.assertGreater(first.foot[0], a.foot[0])
        self.assertLess(abs(first.foot[0] - second.foot[0]), .0001)
        self.assertEqual(first.confidence, a.confidence)

    def test_box_touching_two_nearby_winners_cannot_shift_either(self):
        a, b = vehicle(.40), vehicle(.426)
        overlap = vehicle(.404)._replace(confidence=.82)
        self.assertEqual(vision._localize((a, overlap, b)), (a, b))


def synth_window():
    # Textured fixed background and a changing road patch. The mock detector
    # supplies boxes, not pixels, so these tests do not measure DNN accuracy.
    bg = bytes(v for y in range(180) for x in range(320) for v in ((x*11 + y*17) % 130 + 55,) * 3)
    frames = []
    for i in range(40):
        rgb = bytearray(bg)
        patch_row = bytes([42 + i * 13 % 160]) * (48 * 3)
        for y in range(58, 80):
            start = (320 * y + 80) * 3
            rgb[start:start + len(patch_row)] = patch_row
        frames.append((1_700_000_000.0 + .5 * i, bytes(rgb)))
    return tuple(frames)


class MarkedQualityTests(unittest.TestCase):
    # Three non-collinear physical patches, outside the reviewed lane. Each
    # 32x16 rectangle contains a distinct pattern and finer irregular texture.
    patches = ((32, 8), (248, 8), (216, 156))

    @classmethod
    def setUpClass(cls):
        rng = random.Random(83291)
        base = bytearray(v for y in range(180) for x in range(320)
                         for v in ((x*11 + y*17) % 106 + 70,) * 3)
        marks = []
        for k, (left, top) in enumerate(cls.patches):
            rect = (left/320, top/180, (left+32)/320, (top+16)/180)
            for y in range(16):
                for x in range(32):
                    cell = (x//8, y//4, x//8 + y//4)[k]
                    gray = 65 + 128 * (cell % 2) + rng.randrange(-17, 18)
                    i = 3*((top+y)*320+left+x)
                    base[i:i+3] = bytes([gray])*3
            marks.append(Landmark(rect, landmark_template(bytes(base), rect)))
        cls.profile = SimpleNamespace(**vars(PROFILE), landmarks=tuple(marks))
        cls.plain, cls.cast = [], []
        for n in range(40):
            rgb = base.copy()
            for y in range(60, 93):
                i = 3*(320*y+44+4*n)
                rgb[i:i+180] = bytes(v for x in range(60) for v in ((60 if (x+y)//5%2 else 186),)*3)
            cls.plain.append((n/2, bytes(rgb)))
            # Uniform white-balance change: delta G=24 (the old vote),
            # delta luma < 1 (unchanged physical preset).
            if n >= 12:
                for c, delta in enumerate((-45, 24, -5)):
                    rgb[c::3] = rgb[c::3].translate(cls.lut(delta))
            cls.cast.append((n/2, bytes(rgb)))

    @staticmethod
    def lut(delta):
        return bytes(max(0, min(255, v+delta)) for v in range(256))

    @staticmethod
    def retouch(frames, at, transform):
        return [(t, transform(rgb) if i == at else rgb) for i, (t, rgb) in enumerate(frames)]

    def veto(self, frames, reason=vision._UNSTABLE, profile=None):
        detector = Mock()
        with self.assertRaisesRegex(CameraProbeError, reason):
            vision.assess_lane(frames, profile or self.profile, time.monotonic()+10, window_detector=detector)
        detector.assert_not_called()

    def allow(self, frames):
        detector = Mock(return_value=[()] * len(frames))
        self.assertEqual(vision.assess_lane(frames, self.profile, time.monotonic()+10, window_detector=detector),
                         (None, None))
        detector.assert_called_once_with(frames)

    def test_global_midtone_brightening_is_not_a_camera_shift(self):
        # One monotone tone curve over the ENTIRE image; neither translate
        # pixels nor mask off the landmarks. Absolute landmark gates still apply.
        curve = bytes(v + max(0, min(24, v-82, 176-v)) for v in range(256))
        frames = self.retouch(self.plain, 20, lambda rgb: rgb.translate(curve))
        self.veto(frames, profile=PROFILE)
        self.allow(frames)

    def test_uniform_green_shift_and_off_lane_traffic_need_independent_fixed_evidence(self):
        self.veto(self.cast, profile=SimpleNamespace(**vars(PROFILE), scene_verified=True))
        self.allow(self.cast)

        def traffic(rgb):
            out = bytearray(rgb)
            # Other lanes occupy the full upper and lower margins of this
            # synthetic view except for the reviewed structures.
            for y in [*range(32), *range(148, 180)]:
                i = 960*y
                out[i:i+960] = rgb[i:i+960].translate(self.lut(35))
                for left, top in self.patches:
                    if top <= y < top+16:
                        j = i + 3*left
                        out[j:j+96] = rgb[j:j+96]
            return bytes(out)

        frames = self.retouch(self.plain, 19, traffic)
        self.veto(frames, profile=PROFILE)
        self.allow(frames)

    def test_real_pan_zoom_global_exposure_and_obscured_landmark_stop_inference(self):
        def zoom(rgb):
            cols = [3*round(160+(x-160)/1.08) for x in range(320)]
            return b''.join(rgb[j+c:j+c+3] for y in range(180)
                            for j in [960*round(90+(y-90)/1.08)] for c in cols)

        def cover(rgb):
            out = bytearray(rgb)
            x, y = self.patches[1]
            for row in range(y, y+16):
                j = 3*(320*row+x)
                out[j:j+96] = bytes([111])*96
            return bytes(out)

        for change in (lambda rgb: rgb[18:]+rgb[:18], zoom, lambda rgb: rgb.translate(self.lut(24)), cover):
            with self.subTest(change=change):
                frames = self.retouch(self.cast, 20, change)
                self.assertFalse(scene_matches(self.profile, frames))
                self.veto(frames)

    def test_repeated_landmark_even_far_away_cannot_overrule_the_global_veto(self):
        frames = []
        for t, rgb in self.cast:
            out = bytearray(rgb)
            for y in range(8, 24):
                i = 3*(320*y+32)
                out[i+300:i+396] = rgb[i:i+96]
            frames.append((t, bytes(out)))
        self.assertTrue(scene_matches(self.profile, frames))
        self.veto(frames)

    def test_displaced_detail_hidden_by_unchanged_landmark_cell_means_stops_inference(self):
        def roll(rgb):
            out = bytearray(rgb)
            for y in range(8, 24):
                for x in range(32, 64, 8):
                    j = 3*(320*y+x)
                    out[j:j+24] = rgb[j+9:j+24] + rgb[j:j+9]
            return bytes(out)
        frames = self.retouch(self.cast, 20, roll)
        self.assertTrue(scene_matches(self.profile, frames))
        self.veto(frames)

    def test_colocated_marks_do_not_supply_distributed_static_evidence(self):
        m = self.profile.landmarks[0]
        self.veto(self.cast, profile=SimpleNamespace(**vars(PROFILE), landmarks=(m, m, m)))

    def test_landmarks_do_not_overrule_an_obscured_lane(self):
        start, end = 33*960, 148*960
        frames = self.retouch(self.cast, 20, lambda rgb: rgb[:start] + bytes([111])*(end-start) + rgb[end:])
        self.assertTrue(scene_matches(self.profile, frames))
        self.veto(frames, reason=vision._OBSCURED)

    def test_deadline_during_marked_quality_stops_before_inference(self):
        # Expire while validating physical landmarks, not on entry.
        expired = False
        def finish_validation(profile, previews):
            nonlocal expired
            match = scene_matches(profile, previews)
            expired = True
            return match
        def remaining(_):
            if expired:
                raise CameraProbeError(TIMEOUT)
            return 1.
        with patch.object(vision, 'remaining', side_effect=remaining), \
             patch.object(vision, 'scene_matches', side_effect=finish_validation):
            self.veto(self.cast, reason=TIMEOUT)

    def test_exposure_changes_alone_do_not_unfreeze_the_road(self):
        frames = []
        for n, (t, rgb) in enumerate(self.cast):
            out = bytearray(rgb)
            # Forty distinct lane brightness levels, zero spatial motion.
            start, end = 33*960, 148*960
            out[start:end] = self.plain[0][1][start:end].translate(self.lut(n*7%40))
            frames.append((t, bytes(out)))
        self.veto(frames, reason=vision._FROZEN)


class DetectorAssetTests(unittest.TestCase):
    def test_inside_requires_ground_contact_and_divider_clearance_for_both_windings(self):
        # A bounding rectangle of the polygon would incorrectly accept (.65,.22).
        roi = ((.2, .2), (.45, .2), (.75, .8), (.4, .8))
        for polygon in (roi, roi[::-1]):
            self.assertTrue(vision._inside((.45, .5), polygon, .009))
            for p in ((.65, .22), (.45, .81), (.40, .795)):
                self.assertFalse(vision._inside(p, polygon, .009))

    def test_hash_and_exact_length_pin_the_immutable_bytes(self):
        vision._model_bytes.cache_clear()
        self.addCleanup(vision._model_bytes.cache_clear)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            model = ('tiny.onnx', 3, hashlib.sha256(b'abc').hexdigest())
            with patch.object(vision, '_MODEL_DIR', path), patch.object(vision, 'MODEL', model):
                for bad in (b'ab', b'abcx', b'bad'):
                    (path / model[0]).write_bytes(bad)
                    with self.assertRaises(ValueError):
                        vision._model_bytes()
                (path / model[0]).write_bytes(b'abc')
                self.assertEqual(vision._model_bytes(), b'abc')
                (path / model[0]).write_bytes(b'bad')
                self.assertEqual(vision._model_bytes(), b'abc')

    def test_installer_stages_verified_pair_and_never_clobbers_existing_assets(self):
        payloads = {'LICENSE': b'license', 'model': b'model'}
        assets = [((name, len(data), hashlib.sha256(data).hexdigest()), name)
                  for name, data in payloads.items()]

        def download(args, **kwargs):
            Path(args[args.index('--output') + 1]).write_bytes(payloads[args[-1]])

        with tempfile.TemporaryDirectory() as tmp, patch.object(installer, 'ROOT', Path(tmp)), \
                patch.object(installer, '_ASSETS', assets), patch.object(subprocess, 'run', side_effect=download) as fetch:
            payloads['model'] = b'wrong'
            with self.assertRaises(ValueError):
                installer.install()
            self.assertEqual(list(Path(tmp).iterdir()), [])
            payloads['model'] = b'model'
            installer.install()
            fetch.reset_mock()
            installer.install()
            target = Path(tmp) / 'LICENSE'
            target.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                installer.install()
            self.assertEqual(target.read_bytes(), b'changed')
            fetch.assert_not_called()


@unittest.skipUnless(find_spec("numpy"), "numpy is installed in the project lane interpreter")
class YoloXTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.output = np.zeros((1, 3549, 85), np.float32)

    def put(self, i, raw, label=2, score=1., obj=1.):
        row = self.output[0, i]
        row[:5] = (*raw, obj)
        row[5 + label] = score

    def decode(self):
        return vision._decode_yolox(self.output, (0, 0, 320, 180), (416, 234), None)

    def test_all_grid_strides_argmax_product_threshold_and_class_agnostic_nms(self):
        # Raw offsets are relative to each stride's own row-major grid cell.
        self.put(4*52 + 8, (.5, .5, 0, 0), 3, .80, .75)  # motorcycle; product .60
        self.put(2704 + 26 + 8, (.25, .5, math.log(2), math.log(2)), 5, .90)
        self.put(3380 + 3*13 + 5, (.5, .5, 0, math.log(.5)), 7, .95)
        self.put(2704 + 26 + 9, (-.65, .5, math.log(2), math.log(2)), 2, .8)  # IoU duplicate
        self.put(2*52 + 16, (.5, 1., 0, 0), 2, .88)  # contained in the bus
        self.put(4*52 + 20, (.5, .5, 0, 0), 2, .85)
        self.output[0, 4*52 + 20, 5 + 79] = .86  # higher nonvehicle class wins
        self.put(4*52 + 25, (.5, .5, 0, 0), 2, .7, .8)  # product below threshold
        self.put(6*52 + 26, (.5, .5, 0, 0), 2, .86)  # isolated car
        boxes = self.decode()
        self.assertIsInstance(boxes, tuple)
        # Centers at x=132 and x=133.6 agree on one bus. The small contained
        # box is suppressed but must not distort its size or its measured foot.
        shift = 1.6 * .8 / (.9 + .8)
        expected = [((160, 104, 192, 120), .95), ((116+shift, 8, 148+shift, 40), .9),
                    ((208, 48, 216, 56), .86), ((64, 32, 72, 40), .60)]
        self.assertEqual(len(boxes), len(expected))
        for box, (coords, score) in zip(boxes, expected):
            self.assertIsInstance(box, vision.Box)
            self.assertEqual(box.class_id, 0)
            self.assertAlmostEqual(box.confidence, score)
            for actual, pixel, dimension in zip(box[:4], coords, (416, 234, 416, 234)):
                self.assertAlmostEqual(actual, pixel / dimension)

    def test_crop_sides_clipped_feet_padding_subpixel_and_extreme_sizes_are_rejected(self):
        # At stride 16, width=height=16 for raw log sizes of zero.
        for col, row, dx, dy in ((0, 3, .5, .5), (25, 4, .5, .5), (5, 14, .5, .125),
                                 (6, 15, .5, .5), (8, 0, .5, .25)):
            self.put(2704 + row*26 + col, (dx, dy, 0, 0))
        self.put(5*52 + 12, (.5, .5, -1, 0))
        self.put(5*52 + 14, (.5, .5, 0, -1))
        self.put(5*52 + 16, (.5, .5, 1e30, 0))
        self.assertEqual(self.decode(), ())
        self.put(2704 + 10, (.5, 1., 0, math.log(2)))  # float32 exp(log(2)) => top exactly zero
        (box,) = self.decode()
        self.assertEqual(box.y1, 0)

    def test_malformed_tensor_fails_instead_of_reporting_an_empty_road(self):
        for bad in (self.output[0], self.output[:, :, :-1], self.output.astype('int32')):
            with self.assertRaises(ValueError):
                vision._decode_yolox(bad, (0, 0, 320, 180), (416, 234), None)
        for column, value in ((1, math.nan), (2, math.inf), (4, 1.1), (24, -.01)):
            self.output[0, 8, column] = value
            with self.assertRaises(ValueError):
                self.decode()
            self.output[0, 8, column] = 0

    @unittest.skipUnless(find_spec("openvino") and find_spec("cv2"), "requires project lane interpreter")
    def test_real_compiled_factories_gate_on_bgr_tensor_crop_scale_and_letterbox(self):
        import numpy as np
        import openvino as ov
        from openvino import opset13 as ops

        roi = ((.30, .30), (.70, .30), (.70, .65), (.30, .65))
        self.assertEqual(vision._crop_bounds(roi), (72, 30, 248, 133))
        # The fixture graph emits rows only if actual tensor pixels match:
        # top-left raw BGR, bottom-right crop pixel, first padding row at floor(243.45).
        rgb = np.zeros((180, 320, 3), np.uint8)
        rgb[30:133, 72:248] = (23, 42, 211)
        pixels = [[0, ch, 0, 0] for ch in range(3)] + [[0, 0, 242, 415], [0, 0, 243, 415]]
        source = ops.parameter([1, 3, 416, 416], np.float32)
        values = ops.gather_nd(source, np.int32(pixels))
        matches = ops.equal(values, np.float32([211, 42, 23, 211, 114]))
        gate = ops.convert(ops.reduce_logical_and(matches, np.int32(0)), 'f32')
        i = 2704 + 8*26 + 12
        self.put(i, (.5, .5, 0, 0), score=.95)  # center (200,136), width/height 16
        self.put(2704 + 12*26 + 15, (.5, .5, 0, 0))  # foot outside reviewed clearance
        first_model = ov.Model([ops.multiply(gate, ops.constant(self.output.copy()))], [source])
        self.output[0, i, 4] = .8
        second_model = ov.Model([ops.multiply(gate, ops.constant(self.output.copy()))], [source])
        core = Mock(wraps=ov.Core())
        core.read_model.side_effect = [first_model, second_model]
        with (patch.object(ov, "Core", return_value=core), patch.object(vision, "_model_bytes", return_value=b'test'),
              patch.object(vision, 'DETECTOR_ID', vision.CPU_DETECTOR_ID)):
            first = vision.make_detector(roi)
            second = vision.make_detector(roi)
        self.assertEqual(core.read_model.call_args_list, [call(b'test')] * 2)
        self.assertEqual(core.compile_model.call_count, 2)
        for c in core.compile_model.call_args_list:
            self.assertEqual(c.args[1:], ("CPU", {"INFERENCE_NUM_THREADS": 2, "NUM_STREAMS": 1}))
        detail = rgb.repeat(2, axis=0).repeat(2, axis=1).tobytes()
        for detect, data, confidence in ((second, detail, .76), (first, detail, .95),
                                         (first, rgb.tobytes(), .95)):
            (box,) = detect(data)
            self.assertAlmostEqual(box.confidence, confidence)
            for actual, expected in zip(box[:4], ((72 + 192*176/416)/320, (30 + 128*103/243)/180,
                                                  (72 + 208*176/416)/320, (30 + 144*103/243)/180)):
                self.assertAlmostEqual(actual, expected)
        self.assertEqual(first(rgb[:, :, ::-1].tobytes()), ())
        with self.assertRaisesRegex(CameraProbeError, vision._INFERENCE):
            first(b'abc')

    @unittest.skipUnless(find_spec("openvino") and find_spec("cv2"), "requires project lane interpreter")
    def test_incompatible_graph_is_rejected_before_compile(self):
        import numpy as np
        import openvino as ov
        from openvino import opset13 as ops

        core = Mock(wraps=ov.Core())
        for shape, out in [([1, 3, 640, 640], self.output), ([1, 3, 416, 416], self.output[:, :-1]),
                           ([1, 3, 416, 416], self.output.astype(np.float16))]:
            param = ops.parameter(shape, np.float32)
            core.read_model.return_value = ov.Model([ops.constant(out)], [param])
            with (patch.object(ov, "Core", return_value=core), patch.object(vision, "_model_bytes", return_value=b'test'),
                  patch.object(vision, 'DETECTOR_ID', vision.CPU_DETECTOR_ID)):
                with self.assertRaisesRegex(CameraProbeError, vision._MODEL):
                    vision.make_detector()
        core.compile_model.assert_not_called()


class LaneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = synth_window()

    def assess(self, boxes, frames=None, profile=PROFILE):
        selected = self.frames if frames is None else frames
        return vision.assess_lane(selected, profile, time.monotonic() + 10,
                                  window_detector=lambda samples: [boxes(i, t - samples[0][0])
                                                                   for i, (t, _) in enumerate(samples)])

    def test_one_forward_crossing_does_not_establish_absence_of_queue(self):
        self.assertEqual(self.assess(lambda i, t: [vehicle(.28 + .025*t)]), (True, None))

    def test_roi_bottom_center_not_box_center_or_opposing_lane(self):
        self.assertEqual(self.assess(lambda i, t: [vehicle(.28 + .025*t, .85)]), (None, None))

    def test_reverse_crossing_rejected_but_reversed_reviewed_axis_accepts_it(self):
        def reverse(i, t):
            return [vehicle(.74 - .025*t)]
        self.assertEqual(self.assess(reverse), (None, None))
        profile = SimpleNamespace(**(vars(PROFILE) | {"axis": PROFILE.axis[::-1]}))
        self.assertEqual(self.assess(reverse, profile=profile), (True, None))

    def test_projection_supports_non_horizontal_lane(self):
        profile = SimpleNamespace(**(vars(PROFILE) | {"axis": ((.25, .25), (.75, .75))}))
        self.assertEqual(self.assess(lambda i, t: [vehicle(.28 + .023*t, .28 + .023*t)], profile=profile),
                         (True, None))

    def test_jitter_disappearance_teleport_and_ambiguous_pair_do_not_splice(self):
        scenarios = [lambda i, t: [vehicle(.492 if i % 2 else .508)],
                     lambda i, t: [] if 17 <= i <= 21 else [vehicle(.31 + .01*i)],
                     lambda i, t: [vehicle(.38 if i < 20 else .64)],
                     lambda i, t: [vehicle(.47), vehicle(.53)] if i % 2 else [vehicle(.50)]]
        for number, scenario in enumerate(scenarios):
            with self.subTest(number=number):
                self.assertEqual(self.assess(scenario), (None, None))

    def test_tracks_must_span_the_line_not_just_two_boxes(self):
        self.assertEqual(self.assess(lambda i, t: [vehicle(.47 if i == 18 else .53)] if i in (18, 19) else []),
                         (None, None))

    def test_stationary_and_slow_queue_detected_with_or_without_crossing(self):
        self.assertEqual(self.assess(lambda i, t: [vehicle(x) for x in (.25, .43, .70)]), (False, True))
        self.assertEqual(self.assess(lambda i, t: [vehicle(x + .006*t) for x in (.20, .445, .67)]),
                         (True, True))

    def test_reviewed_slow_speed_threshold_in_normalized_units_per_second(self):
        profile = SimpleNamespace(**(vars(PROFILE) | {"max_slow": 1/128}))
        for speed, expected in [(1/256, True), (1/128, True), (1/64, False)]:
            with self.subTest(speed=speed):
                self.assertIs(self.assess(lambda i, t: [vehicle(.25 + speed*t, y) for y in (.32, .52, .72)],
                                          profile=profile)[1], expected)

    def test_no_queue_requires_many_confirmed_moving_tracks_throughout(self):
        self.assertEqual(self.assess(lambda i, t: [vehicle(.20 + .032*t, y) for y in (.32,.50,.68)]),
                         (True, False))
        self.assertEqual(self.assess(lambda i, t: [vehicle(.20 + .032*t, y) for y in (.32,.50,.68)] +
                                     [vehicle(.25,.77)]), (True, None))

    def test_sparse_gaps_or_lateral_motion_are_not_persistent_queue(self):
        scenarios = [lambda i, t: [], lambda i, t: [vehicle(.35), vehicle(.60)],
                     lambda i, t: [] if 17 <= i <= 23 else [vehicle(x) for x in (.2,.4,.6)],
                     lambda i, t: [] if i >= 30 else [vehicle(x) for x in (.2,.4,.6)],
                     lambda i, t: [vehicle(x,.30 + .018*t) for x in (.2,.4,.6)],
                     lambda i, t: [vehicle(x - .003*t) for x in (.3,.5,.7)]]
        for number, scenario in enumerate(scenarios):
            with self.subTest(number=number):
                self.assertEqual(self.assess(scenario), (None, None))

    def test_clock_gaps_small_window_frozen_overlay_loop_exposure_and_pan_abstain(self):
        times = [t for t, _ in self.frames]
        refs = [rgb for _, rgb in self.frames]
        still = refs[0]
        # A changing corner/clock cannot rescue identical lane pixels.
        overlay = [bytes([i])*240 + still[240:] for i in range(40)]
        shifted = still[12:] + still[:12]
        windows = [(self.frames[:10], vision._WINDOW), (self.frames[:14] + self.frames[17:], vision._WINDOW),
                   (self.frames[:20] + self.frames[:20], vision._WINDOW),
                   (tuple(zip(times, overlay)), vision._FROZEN),
                   (tuple(zip(times, refs[:2]*20)), vision._FROZEN),
                   (tuple(zip(times, [bytes([255]) * len(still)] * 40)), vision._OBSCURED),
                   (tuple(zip(times, [*refs[:20], shifted, *refs[21:]])), vision._UNSTABLE)]
        for frames, message in windows:
            with self.subTest(message=message):
                detector = Mock()
                with self.assertRaisesRegex(CameraProbeError, message):
                    vision.assess_lane(frames, PROFILE, time.monotonic() + 10, window_detector=detector)
                detector.assert_not_called()

    def test_deadline_stops_before_loading_default_detector(self):
        with patch.object(vision, '_detect_window') as worker, self.assertRaisesRegex(CameraProbeError, TIMEOUT):
            vision.assess_lane(self.frames, PROFILE, time.monotonic() - .1)
        worker.assert_not_called()

    def test_native_inference_is_bounded_and_never_receives_a_media_path(self):
        with patch.object(subprocess, "Popen") as spawn, patch.object(vision.threading, "Timer") as timer:
            proc = spawn.return_value.__enter__.return_value
            proc.poll.return_value = None
            proc.stdout.readline.return_value = b'0.1\n'
            proc.communicate.side_effect = subprocess.TimeoutExpired("local inference", 1)
            timings = {}
            with self.assertRaisesRegex(CameraProbeError, TIMEOUT):
                with vision.prepared_detector(ROI, time.monotonic() + 1, timings=timings) as detect:
                    detect(self.frames[:1])
        self.assertEqual(timings.keys(), {"model_init_s", "model_wait_s", "window_ipc_s"})
        proc.kill.assert_called_once_with()
        self.assertIs(timer.call_args.args[1], proc.kill)
        timer.return_value.cancel.assert_called_once_with()
        timer.return_value.join.assert_called_once_with()
        self.assertLessEqual(proc.communicate.call_args.kwargs['timeout'], 1)
        self.assertTrue(proc.communicate.call_args.args[0].endswith(self.frames[0][1]))
        call = spawn.call_args
        self.assertEqual(call.kwargs['stderr'], subprocess.DEVNULL)
        self.assertEqual(call.kwargs['creationflags'], getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self.assertNotIn('http', str(call.args))
        self.assertNotIn('OPENCV_DNN_NETWORK_DUMP', call.kwargs['env'])

    def test_worker_uses_project_interpreter_independent_of_launcher(self):
        with patch.object(sys, 'executable', 'other-python'), patch.object(subprocess, "Popen") as spawn:
            proc = spawn.return_value.__enter__.return_value
            proc.returncode = 0
            proc.stdout.readline.return_value = b'0.1\n'
            proc.communicate.return_value = (b'[0.5,[[]]]', None)
            self.assertEqual(vision._detect_window(self.frames[:1], ROI, time.monotonic()+5), [[]])
        command = spawn.call_args.args[0]
        self.assertNotIn('other-python', command)
        self.assertTrue(Path(command[0]).is_absolute())
        self.assertEqual(Path(command[0]).parents[1], Path(vision.__file__).resolve().parent / 'local_data' / 'lane_env')
        self.assertIn('-I', command)

    def test_missing_local_interpreter_does_not_retry_with_global_python(self):
        with patch.object(subprocess, 'Popen', side_effect=FileNotFoundError('private-path')) as spawn:
            with self.assertRaisesRegex(CameraProbeError, 'lane_env 설치 필요') as err:
                vision._detect_window(self.frames[:1], ROI, time.monotonic()+5)
        self.assertNotIn('private-path', str(err.exception))
        spawn.assert_called_once()

    def test_detector_failure_never_echoes_details(self):
        with self.assertRaises(CameraProbeError) as error:
            vision.assess_lane(self.frames, PROFILE, time.monotonic() + 10,
                               window_detector=Mock(side_effect=CameraProbeError('sensitive contents')))
        self.assertEqual(str(error.exception), vision._INFERENCE)

    def test_prepared_only_sends_roi_and_reaps_on_window_veto(self):
        deadline = time.monotonic() + 5
        with patch.object(subprocess, 'Popen') as spawn:
            proc = spawn.return_value.__enter__.return_value
            proc.poll.return_value = None
            with self.assertRaisesRegex(CameraProbeError, vision._WINDOW):
                with vision.prepared_detector(ROI, deadline) as detect:
                    vision.assess_lane(self.frames[:1], PROFILE, deadline, window_detector=detect)
            header, = proc.stdin.write.call_args.args
            proc.stdin.write.assert_called_once()
            self.assertEqual(json.loads(header), [list(p) for p in ROI])
            proc.stdin.flush.assert_called_once_with()
            proc.communicate.assert_not_called()
            proc.stdout.readline.assert_not_called()
            proc.kill.assert_called_once_with()
            spawn.return_value.__exit__.assert_called_once()
            with self.assertRaisesRegex(CameraProbeError, vision._INFERENCE):
                detect(self.frames)

    def test_prepared_is_single_use_and_returns_only_duration_diagnostics(self):
        with patch.object(subprocess, 'Popen') as spawn:
            proc = spawn.return_value.__enter__.return_value
            proc.returncode = 0
            proc.stdout.readline.return_value = b'2.5\n'
            proc.communicate.return_value = (b'[0.375,[[]]]', None)
            timings = {}
            with vision.prepared_detector(ROI, time.monotonic() + 5, timings=timings) as detect:
                self.assertEqual(detect(self.frames[:1]), [[]])
                with self.assertRaisesRegex(CameraProbeError, vision._INFERENCE):
                    detect(self.frames[:1])
            proc.communicate.assert_called_once()
            self.assertEqual(timings.keys(), {"model_init_s", "model_wait_s", "model_forward_s", "window_ipc_s"})
            self.assertEqual((timings["model_init_s"], timings["model_forward_s"]), (2.5, .375))
            self.assertTrue(all(isinstance(v, float) and math.isfinite(v) and v >= 0 for v in timings.values()))

    def test_bad_roi_never_opens_worker_and_failed_load_never_receives_a_frame(self):
        with patch.object(subprocess, 'Popen') as spawn:
            for invalid in (None, ROI[:2], ROI * 17, ((False, .5), *ROI), ((math.nan, .5), *ROI),
                            (ROI[0], ROI[2], ROI[1], ROI[3])):
                with self.assertRaisesRegex(CameraProbeError, vision._PROFILE):
                    with vision.prepared_detector(invalid, time.monotonic() + 5):
                        self.fail("invalid ROI reached body")
            spawn.assert_not_called()
            proc = spawn.return_value.__enter__.return_value
            proc.stdout.readline.return_value = b''
            proc.wait.return_value = 2
            times = {}
            with self.assertRaisesRegex(CameraProbeError, vision._MODEL):
                with vision.prepared_detector(ROI, time.monotonic() + 5, timings=times) as detect:
                    detect(self.frames[:1])
            self.assertEqual(times.keys(), {"model_wait_s"})
            proc.communicate.assert_not_called()

    def test_no_pixels_or_partial_results_on_malformed_worker_response(self):
        for ready, response, sent in ((b'NaN\n', b'', False), (b'1', b'', False),
                                      (b'1\n', b'[0.5, []]', True), (b'1\n', b'[null, [[]]]', True)):
            with self.subTest(ready=ready, response=response), patch.object(subprocess, 'Popen') as spawn:
                proc = spawn.return_value.__enter__.return_value
                proc.returncode = 0
                proc.stdout.readline.return_value = ready
                proc.communicate.return_value = (response, None)
                with self.assertRaisesRegex(CameraProbeError, vision._INFERENCE):
                    vision._detect_window(self.frames[:1], ROI, time.monotonic() + 5)
                self.assertEqual(proc.communicate.called, sent)

    def test_detailed_window_uses_calibrated_quality_but_detector_sees_originals(self):
        detail = []
        for t, rgb in self.frames:
            # Repeat each test pixel over a 2x2 area, making the reviewed
            # preview identical to the existing textured/moving fixture.
            wide = bytearray(2 * len(rgb))
            for c in range(3):
                wide[c::6] = wide[c + 3::6] = rgb[c::3]
            detail.append((t, b"".join(wide[i:i + 1920] * 2 for i in range(0, len(wide), 1920))))
        seen = []

        def detect(frames):
            seen.extend(rgb for _, rgb in frames)
            return [[vehicle(x) for x in (.25, .43, .70)] for _ in frames]

        self.assertEqual(vision.assess_lane(detail, PROFILE, time.monotonic() + 10, window_detector=detect),
                         (False, True))
        self.assertEqual(len(seen), len(detail))
        self.assertTrue(all(actual is raw for actual, (_, raw) in zip(seen, detail)))

        detector = Mock()
        t, rgb = detail[10]
        for invalid, message in (
                (detail[:-1] + [self.frames[-1]], vision._WINDOW),
                ([(t, detail[0][1]) for t, _ in detail], vision._FROZEN),
                ([(detail[0][0], bytes(640 * 360 * 3)), *detail[1:]], vision._OBSCURED),
                ([*detail[:10], (t, rgb[24:] + rgb[:24]), *detail[11:]], vision._UNSTABLE)):
            with self.subTest(message=message), self.assertRaisesRegex(CameraProbeError, message):
                vision.assess_lane(invalid, PROFILE, time.monotonic() + 10, window_detector=detector)
        detector.assert_not_called()

    def test_worker_frame_layout_round_trip_and_bad_lengths(self):
        for size in (320 * 180 * 3, 640 * 360 * 3):
            a, b = bytes([73]) * size, bytes([133]) * size
            detector = Mock(return_value=[vehicle(.3)])
            with self.subTest(size=size), patch.object(subprocess, "Popen") as spawn, patch.object(
                    vision, "make_detector", return_value=detector):
                proc = spawn.return_value.__enter__.return_value
                proc.stdout.readline.return_value = b'0.1\n'

                def communicate(payload, timeout):
                    output = io.StringIO()
                    stream = io.BytesIO(proc.stdin.write.call_args.args[0] + payload)
                    with patch.object(sys, "stdin", SimpleNamespace(buffer=stream)), redirect_stdout(output):
                        proc.returncode = vision._worker(vision.DETECTOR_ID)
                    ready, results = output.getvalue().splitlines()
                    self.assertGreaterEqual(float(ready), 0.)
                    return results.encode(), None

                proc.communicate.side_effect = communicate
                rows = vision._detect_window([(0., a), (.5, b)], ROI, time.monotonic() + 5)
                self.assertEqual(rows, [[vehicle(.3)], [vehicle(.3)]])
                self.assertEqual([call.args[0] for call in detector.call_args_list], [a, b])

        first = (0., bytes(640 * 360 * 3))
        with patch.object(subprocess, "Popen") as spawn:
            for frames in ([first, self.frames[1]], [first] * 49):
                with self.assertRaisesRegex(CameraProbeError, vision._WINDOW):
                    vision._detect_window(frames, ROI, time.monotonic() + 5)
            spawn.assert_not_called()

    def test_worker_rejects_bad_metadata_truncated_and_trailing_pixels(self):
        size = 640 * 360 * 3
        for declared, count, body in ((size + 1, 1, b""), (size, 49, b""),
                                      (size, 0, b""), (size, 1, bytes(size - 1)),
                                      (size, 1, bytes(size + 1))):
            header = (json.dumps(ROI) + "\n" + json.dumps([declared, count]) + "\n").encode()
            output = io.StringIO()
            with self.subTest(declared=declared, count=count, n=len(body)), redirect_stdout(output), patch.object(
                    sys, "stdin", SimpleNamespace(buffer=io.BytesIO(header + body))), patch.object(
                    vision, "make_detector", return_value=Mock(return_value=[])):
                self.assertEqual(vision._worker(vision.DETECTOR_ID), 3)
            # No results or source data on protocol errors; only initial READY.
            ready, = output.getvalue().splitlines()
            self.assertGreaterEqual(float(ready), 0.)

    def test_worker_rejects_invalid_roi_line_before_native_imports(self):
        for header in (b'[]\n', b'[[0,0],[0,1],[0,0]]\n', b'[' * 9000 + b'\n'):
            out = io.StringIO()
            with patch.object(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(header))), redirect_stdout(out), \
                    patch.object(vision, "make_detector") as factory:
                self.assertEqual(vision._worker(vision.DETECTOR_ID), 3)
            self.assertEqual(out.getvalue(), "")
            factory.assert_not_called()

    def test_backend_switch_between_parent_and_worker_rejects_before_pixels(self):
        source = io.BytesIO(json.dumps(ROI).encode() + b'\nprivate pixels')
        with (patch.object(sys, 'stdin', SimpleNamespace(buffer=source)), patch.object(vision, 'make_detector') as factory):
            self.assertEqual(vision._worker('different-detector'), 2)
            factory.assert_not_called()
            self.assertEqual(source.read(), b'private pixels')


if __name__ == '__main__':
    unittest.main()
