"""Synthetic local reviews only; never write a frame or create an operational profile."""

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import lane_calibration as lc
from camera_probe import CameraProbeError


NOW = datetime(2031, 4, 3, 6, tzinfo=timezone.utc)
CAMERA = '[합성선] 합성지점'
ORIGIN = (128., 36.)  # Artificial coordinate grid, not a camera location.
BOXES = ((.05, .10, .15, .20), (.75, .10, .85, .20), (.82, .65, .92, .75))
TEMPLATES = ([25, 25, 175, 175] * 4, [195, 195, 45, 45] * 4, [60]*8 + [180]*8)


def geo(x, y):
    return [ORIGIN[0] + x/(111_320*math.cos(math.radians(ORIGIN[1]))), ORIGIN[1]+y/111_320]


def record():
    """Artificial calibration record in a TemporaryDirectory, with a fixed test clock."""
    return {
        'camera': CAMERA, 'road': '합성선', 'lane': '북행 본선 1차로',
        'route_anchors': [geo(0, 0), geo(40, 0), geo(75, 20)],
        'roi': [[.2, .4], [.65, .4], [.7, .85], [.18, .85]], 'axis': [[.4, .45], [.4, .75]],
        'landmarks': [{'rect': list(r), 'gray': list(g)} for r, g in zip(BOXES, TEMPLATES)],
        'max_slow': .02, 'max_step': .4, 'min_queue': 3,
        'clock_offset_s': -1, 'uncertainty_s': .5,
        'reviewed_at': NOW.isoformat(), 'expires_at': (NOW+timedelta(days=7)).isoformat(),
        'review': {
            'detector_id': lc.DETECTOR_ID,
            'lane_source': 'onsite_lane_survey', 'lane_ref': 'SYN-map-01', 'clearance_m': 20,
            'clock_source': 'sensor_clock_overlay', 'clock_ref': 'SYN-clock-02',
            'clock_samples': [[(NOW-timedelta(seconds=s)).isoformat(),
                               (NOW-timedelta(seconds=s+1)).isoformat()] for s in (60, 50, 40)],
            'validation_source': 'independent_labeled_camera_windows', 'validation_ref': 'SYN-label-03',
            'vehicle_positive_windows': 3,
            'validation_counts': {k: [3, 0, 3, 0] for k in ('vehicles', 'passage', 'queue')},
        },
    }


def frame(*, gain=0, shift=0, change=None):
    rgb = bytearray(320*180*3)
    for k, ((l, t, r, b), template) in enumerate(zip(BOXES, TEMPLATES)):
        xs = [round(320*(l+(r-l)*i/4)) + shift for i in range(5)]
        ys = [round(180*(t+(b-t)*i/4)) for i in range(5)]
        for row in range(4):
            for col in range(4):
                value = gain + template[row*4+col]
                if change == k:
                    value = 255-value
                line = bytes([value] * ((xs[col+1]-xs[col])*3))
                for y in range(ys[row], ys[row+1]):
                    rgb[(y*320+xs[col])*3:(y*320+xs[col+1])*3] = line
    return bytes(rgb)


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'profiles.json'

    def load(self, *records, now=NOW):
        self.path.write_text(json.dumps({'version': 1, 'profiles': records}, ensure_ascii=False), encoding='utf-8')
        return lc.load_profiles(self.path, now=now)

    def test_review_is_local_exact_and_scoped(self):
        profiles = self.load(record())
        p = profiles[CAMERA]
        self.assertNotIn(CAMERA.replace(' ', ''), profiles)
        self.assertEqual((p.road, p.lane, p.clock_offset_s, p.uncertainty_s), ('합성선', '북행 본선 1차로', -1, .5))
        self.assertEqual(p.expires_at, NOW+timedelta(days=7))
        self.assertEqual(p.route_anchors, tuple(tuple(a) for a in record()['route_anchors']))
        self.assertNotIn(str(ORIGIN[1]), repr(p))
        self.assertNotIn('SYN-map-01', repr(p))

    def test_vehicle_box_hits_do_not_substitute_for_independent_positive_windows(self):
        r = record()
        review = r['review']
        del review['vehicle_positive_windows']  # Legacy records have no evidence for this count.
        with self.assertRaises(CameraProbeError):
            self.load(r)
        for value in (1, 2, 4, True, 3.0, '3', None):
            # Three box TPs and three correct empty windows in every case.
            review['vehicle_positive_windows'] = value
            with self.subTest(value=value), self.assertRaises(CameraProbeError):
                self.load(r)
        review['vehicle_positive_windows'] = 3
        review['validation_counts']['vehicles'] = [5, 0, 3, 0]
        self.assertIn(CAMERA, self.load(r))
        for counts in ([5, 1, 3, 0], [5, 0, 3, 1], [5, 0, 2, 0]):
            review['validation_counts']['vehicles'] = counts
            with self.subTest(counts=counts), self.assertRaises(CameraProbeError):
                self.load(r)

    def test_tracking_outline_is_perpendicular_in_normalized_coordinates_in_either_winding(self):
        m = lc.TRACK_MARGIN
        r = .3 - math.sqrt(2) * m  # Diagonal sides of a diamond are not axis aligned.
        cases = (
            ([[0, .2], [.4, .2], [.4, 1], [0, 1]],
             [(m, .2+m), (.4-m, .2+m), (.4-m, 1-m), (m, 1-m)]),
            ([(.5, .2), (.8, .5), (.5, .8), (.2, .5)],
             [(.5, .5-r), (.5+r, .5), (.5, .5+r), (.5-r, .5)]),
            # A short bevel disappears; intersecting only adjacent offset lines is incorrect.
            ([(0, 0), (.998, 0), (1, .002), (1, 1), (0, 1)],
             [(m, m), (1-m, m), (1-m, 1-m), (m, 1-m)]),
        )
        for polygon, expected in cases:
            for roi in (polygon, polygon[::-1]):
                with self.subTest(roi=roi):
                    before = deepcopy(roi)
                    inner = lc.eligible_polygon(roi)
                    self.assertEqual(len(inner), len(expected))
                    for corner in expected:
                        self.assertLess(min(math.dist(corner, point) for point in inner), 1e-12)
                    self.assertEqual(before, roi)

    def test_eroded_area_and_gate_span_are_required_by_editor_and_profile_loader(self):
        axis = [[.309, .43], [.309, .68]]
        for width in (.016, 2*lc.TRACK_MARGIN, 2*lc.TRACK_MARGIN + 1e-6):
            roi = [[.3, .4], [.3+width, .4], [.3+width, .75], [.3, .75]]
            r = dict(record(), roi=roi, axis=axis)
            editor = {k: r[k] for k in ('roi', 'axis', 'landmarks')}
            if width > 2*lc.TRACK_MARGIN:
                lc.validate_image_fields(editor)
                self.assertEqual(self.load(r)[CAMERA].roi, tuple(map(tuple, roi)))
            else:
                self.assertEqual(lc.eligible_polygon(roi), ())
                with self.assertRaises(CameraProbeError):
                    lc.validate_image_fields(editor)
                with self.assertRaises(CameraProbeError):
                    self.load(r)

        # Acute tip: midpoint x=.322 is inside the eroded triangle, but there
        # is no eligible area more than .015 to its left. Reversing the axis
        # exchanges the failing side. Translating it to the right makes it usable.
        wedge = [[.2, .5], [.7, .46], [.7, .54]]
        for roi in (wedge, wedge[::-1]):
            self.assertLess(min(x for x, _ in lc.eligible_polygon(roi)), .322)
            short_side = [[.267, .5], [.377, .5]]
            # At tangency a single vertex lies on the threshold, not a region.
            tip = .2 + lc.TRACK_MARGIN * math.hypot(1, .5/.04)
            tangent = tip + lc.CROSS_MARGIN
            for direction in (short_side, short_side[::-1], [[tangent-.055, .5], [tangent+.055, .5]]):
                r = dict(record(), roi=roi, axis=direction)
                with self.assertRaises(CameraProbeError):
                    lc.validate_image_fields({k: r[k] for k in ('roi', 'axis', 'landmarks')})
                with self.assertRaises(CameraProbeError):
                    self.load(r)
            self.assertIn(CAMERA, self.load(dict(record(), roi=roi, axis=[[.32, .5], [.43, .5]])))

    def test_editor_clicks_draw_distinct_eligible_outline_and_full_physical_crossing_line(self):
        import lane_review as review

        tk, root = Mock(), Mock()
        review._editor(tk, root, bytes(320*180*3), close=root.destroy)
        canvas = tk.Canvas.return_value
        click = canvas.bind.call_args.args[1]
        tk.StringVar.return_value.get.return_value = 'roi'
        for x, y in ((160, 90), (480, 90)):
            click(SimpleNamespace(x=x, y=y))
        canvas.create_polygon.assert_not_called()
        for x, y in ((480, 270), (160, 270)):
            click(SimpleNamespace(x=x, y=y))
        call = canvas.create_polygon.call_args
        self.assertEqual((call.kwargs['outline'], call.kwargs['fill']), ('magenta', ''))
        self.assertIn('dash', call.kwargs)
        expected_left = 160 + review._W * lc.TRACK_MARGIN
        self.assertAlmostEqual(min(x for x, _ in call.args[0]), expected_left)
        tk.StringVar.return_value.get.return_value = 'axis'
        click(SimpleNamespace(x=224, y=180))
        self.assertFalse(any(c.kwargs.get('fill') == 'yellow' for c in canvas.create_line.call_args_list))
        click(SimpleNamespace(x=416, y=180))
        gates = [c for c in canvas.create_line.call_args_list if c.kwargs.get('fill') == 'yellow']
        self.assertEqual(sorted(gates[-1].args[0]), [(320, 90), (320, 270)])

    def test_field_trial_shows_both_outlines_without_scoring_or_narrowing_truth(self):
        import lane_trial as trial

        r = record()
        settings = trial._settings(SimpleNamespace(names=(CAMERA,)), {
            key: r[key] for key in ('camera', 'roi', 'axis', 'landmarks', 'min_queue', 'max_slow', 'max_step')})
        tk, root = Mock(), Mock()
        session = trial._Session(None, settings)
        trial._trial(tk, root, session)
        polygons = tk.Canvas.return_value.create_polygon.call_args_list
        self.assertEqual([p.kwargs['outline'] for p in polygons], ['lime', 'magenta'])
        self.assertEqual(polygons[0].args[0], [(x*640, y*360) for x, y in r['roi']])
        self.assertNotEqual(polygons[1].args, polygons[0].args)
        self.assertIn('dash', polygons[1].kwargs)
        self.assertTrue(any('사람 라벨은 초록 차로 전체(경계 포함)' in c.kwargs.get('text', '')
                            for c in tk.Label.call_args_list))
        self.assertFalse(session.frames or any(session.totals))

    def test_atomic_failure_duplicates_and_non_json(self):
        other = record()
        other['camera'] = CAMERA.replace('] ', ']')
        with self.assertRaises(CameraProbeError):
            self.load(record(), other)
        other['camera'] = CAMERA+'2'
        with self.assertRaises(CameraProbeError):
            self.load(record(), other)
        for key in ('lane_ref', 'clock_ref', 'validation_ref'):
            other['review'][key] += '-2'
        self.assertEqual(set(self.load(record(), other)), {CAMERA, CAMERA+'2'})
        with self.assertRaises(CameraProbeError):
            self.load(record(), record())
        for data in (b'{"version":1,"profiles":[],"version":1}', b'\xff', b'['*3000+b']'*3000,
                     b'x'*(128*1024+1), b'{"version":true,"profiles":[]}',
                     b'{"version":1,"profiles":[],"secret":"never-print"}'):
            with self.subTest(size=len(data)):
                self.path.write_bytes(data)
                with self.assertRaises(CameraProbeError) as caught:
                    lc.load_profiles(self.path, now=NOW)
                self.assertNotIn('never-print', str(caught.exception))
                self.assertNotIn(str(self.path), str(caught.exception))
        with self.assertRaises(CameraProbeError):
            self.load(*([record()]*33))

    def test_untrusted_inputs_yield_only_safe_diagnostic(self):
        changes = {
            'camera': [CAMERA+'\nsecret', 'https://not-a-camera', '[타도로] 지점', 'x'*200],
            'road': ['합성고속도로', '합성 선', {}, ''],
            'lane': ['본선 1차로', '양방향 1차로', '북행 1차로\x1b', '북행 https://hidden'],
            'route_anchors': [[geo(0, 0), geo(20, 0)], [geo(0, 0), geo(0, 0), geo(15, 0)],
                              [geo(0, 0), geo(12, 0), geo(1000, 0)], [[0, 0]]*3, [[True, 0]]*3],
            'roi': [[[0, 0], [1, 1], [1, 0], [0, 1]], [[.1, .1]]*3,
                    [[.2, .2], [.5, .5], [.8, .2], [.8, .8], [.2, .8]]],
            'axis': [[[.1, .1], [.5, .5]], [[.5, .5], [.51, .51]]],
            'max_step': [True, '2', float('nan'), float('inf'), .02], 'max_slow': [0, -.1],
            'min_queue': [True, 2, 3.0, 21], 'clock_offset_s': [-121, 121], 'uncertainty_s': [0, 2.001],
        }
        for key, values in changes.items():
            for value in values:
                r = record()
                r[key] = value
                with self.subTest(key=key), self.assertRaises(CameraProbeError):
                    self.load(r)

    def test_clock_provenance_residual_window_and_independent_validation(self):
        with patch.object(lc, 'DETECTOR_ID', lc.INVALID_DETECTOR_ID):
            with self.assertRaises(CameraProbeError):
                self.load(record())  # A copied unavailable-backend ID can never qualify.
        for key, value in (
            ('clock_source', 'receipt_time'), ('clock_source', 'pdt'), ('clock_samples', []),
            ('clock_ref', 'https://example.test/?secret=x'), ('clock_ref', 'SYN-map-01'),
            ('clock_samples', list(reversed(record()['review']['clock_samples']))),
            ('clock_samples', [[NOW.isoformat(), NOW.isoformat()]]*3),
            ('lane_source', 'installation_registry'), ('clearance_m', 11.9),
            ('detector_id', 'obsolete-model'), ('validation_source', 'model_predictions'), ('validation_ref', ''),
            ('validation_counts', {'vehicles': [1, 0, 3, 0]}),
        ):
            r = record()
            r['review'][key] = value
            with self.subTest(key=key), self.assertRaises(CameraProbeError):
                self.load(r)
        for key, value in (('vehicles', [2, 0, 3, 0]), ('queue', [5, 0, 7, 1]), ('passage', [8, 1, 8, 0])):
            r = record()
            r['review']['validation_counts'][key] = value
            with self.subTest(key=key), self.assertRaises(CameraProbeError):
                self.load(r)
        r = record()
        r['clock_offset_s'] = -.5  # Max residual == uncertainty bound is accepted.
        self.assertIn(CAMERA, self.load(r))
        r['clock_offset_s'] += .001
        with self.assertRaises(CameraProbeError):
            self.load(r)

    def test_review_lifetime_and_timezone_boundaries(self):
        r = record()
        r['reviewed_at'] = NOW.astimezone(timezone(timedelta(hours=9))).isoformat()
        self.assertIn(CAMERA, self.load(r, now=NOW+timedelta(days=7, microseconds=-1)))
        for when in (NOW-timedelta(microseconds=1), NOW+timedelta(days=7), NOW.replace(tzinfo=None)):
            with self.assertRaises(CameraProbeError):
                self.load(r, now=when)
        for key, value in (('expires_at', (NOW+timedelta(days=7, microseconds=1)).isoformat()),
                           ('reviewed_at', '2031-04-03T06:00:00'), ('reviewed_at', '2031-04-03'),
                           ('expires_at', NOW.isoformat())):
            altered = dict(r, **{key: value})
            with self.assertRaises(CameraProbeError):
                self.load(altered)

    def test_missing_no_creation_cli_count_and_no_private_output(self):
        output = io.StringIO()
        with patch.object(lc, 'PROFILE_FILE', self.path), redirect_stdout(output):
            self.assertEqual(lc.load_profiles(), {})
            self.assertEqual(lc.main(['--check']), 0)
            self.assertFalse(self.path.exists())
            self.assertIn('0개', output.getvalue())
            self.path.write_text('{"https://sensitive/":42}', encoding='utf-8')
            self.assertEqual(lc.main(['--check']), 1)
            with patch.object(lc, 'load_profiles', return_value={CAMERA: object()}):
                self.assertEqual(lc.main(['--check']), 0)
        self.assertIn('1개', output.getvalue())
        for sensitive in (str(self.path), 'sensitive', CAMERA):
            self.assertNotIn(sensitive, output.getvalue())

    def test_never_follow_profile_symlink(self):
        target = self.path.with_name('private-file')
        target.write_bytes(b'{"version":1,"profiles":[]}')
        try:
            self.path.symlink_to(target)
        except OSError:
            self.skipTest('OS has not granted local symlink creation')
        with self.assertRaises(CameraProbeError):
            lc.load_profiles(self.path, now=NOW)

    def test_direction_checkpoints_and_actual_path_between_them(self):
        p = self.load(record())[CAMERA]
        road = '합성 고속도로'
        run = [geo(-20, 0), geo(18, 0), geo(40, 0), geo(57.5, 10), geo(75, 20), geo(92.5, 30)]
        self.assertTrue(lc.matches_route(p, road, run))
        self.assertFalse(lc.matches_route(p, road, list(reversed(run))))
        self.assertFalse(lc.matches_route(p, '합성선 진출로', run))
        self.assertFalse(lc.matches_route(p, road, [geo(0, 0), geo(75, 20)]))  # Same end points, wrong road.
        self.assertFalse(lc.matches_route(p, road, [geo(0, 0), geo(20, 4), geo(40, 0), geo(75, 20)]))
        self.assertFalse(lc.matches_route(p, road, [*run, *run]))  # Multiple visits to reviewed portion.
        self.assertFalse(lc.matches_route(p, road, [*run[:2], None, *run[2:]]))
        self.assertFalse(lc.matches_route(p, road, [*run, [float('nan'), 37]]))

    def test_tight_lateral_vs_endpoint_longitudinal_tolerance(self):
        r = record()
        r['route_anchors'] = [geo(x, 0) for x in (0, 40, 80)]
        p = self.load(r)[CAMERA]
        self.assertTrue(lc.matches_route(p, p.road, [geo(3.9, 1.9), geo(76.1, 1.9)]))
        self.assertFalse(lc.matches_route(p, p.road, [geo(4.1, 0), geo(80, 0)]))
        self.assertFalse(lc.matches_route(p, p.road, [geo(-10, 2.1), geo(90, 2.1)]))
        self.assertFalse(lc.matches_route(p, p.road, [geo(-140, 0), geo(200, 0)]))  # Sparse long edge.

    def test_landmark_template_uses_rgb_luma_and_exact_layout(self):
        self.assertEqual(lc.landmark_template(bytes([255, 0, 0])*320*180, BOXES[0]), (76,)*16)
        rgb = frame()
        for rect, gray in zip(BOXES, TEMPLATES):
            self.assertEqual(lc.landmark_template(rgb, rect), tuple(gray))
        for image, rect in ((b'', BOXES[0]), (rgb, (.4, .4, .401, .401)), (rgb, [True]*4)):
            with self.assertRaises(CameraProbeError):
                lc.landmark_template(image, rect)

    def test_view_checks_all_frames_and_each_landmark(self):
        p = self.load(record())[CAMERA]
        rgb = frame()
        frames = [(1000+i/2, rgb) for i in range(40)]
        self.assertTrue(lc.scene_matches(p, frames))
        for middle in (frame(gain=9), frame(change=0), frame(change=1), frame(change=2), frame(shift=9),
                       b'', bytes(len(rgb))):
            self.assertFalse(lc.scene_matches(p, [*frames[:17], (frames[17][0], middle), *frames[18:]]))
        self.assertFalse(lc.scene_matches(p, []))
        self.assertFalse(lc.scene_matches(p, frames[:2]))
        self.assertFalse(lc.scene_matches(p, frames + frames))
        self.assertFalse(lc.scene_matches(p, [frames[1], frames[0], frames[2]]))
        self.assertFalse(lc.scene_matches(replace(p, landmarks=()), frames))

    def test_landmarks_require_distinct_physical_geometry_and_texture(self):
        r = record()
        valid = {k: r[k] for k in ('roi', 'axis', 'landmarks')}
        self.assertIsNone(lc.validate_image_fields(valid))
        for key, value in (('gray', [0]*16), ('gray', [0, 48]+[24]*14), ('gray', [300]*16),
                           ('gray', list(TEMPLATES[1])), ('gray', [1]*1000), ('rect', BOXES[1]),
                           ('rect', [.3, .5, .4, .6]), ('rect', [-1, .1, .1, .2]), ('rect', [.1, .1, .9, .9])):
            fragment = deepcopy(valid)
            fragment['landmarks'][0][key] = value
            with self.subTest(key=key), self.assertRaises(CameraProbeError):
                lc.validate_image_fields(fragment)
        line = deepcopy(valid)
        line['landmarks'][2]['rect'] = [.4, .1, .5, .2]
        for invalid in (dict(valid, landmarks=valid['landmarks'][:2]), dict(valid, raw_pixels=[]), line):
            with self.assertRaises(CameraProbeError):
                lc.validate_image_fields(invalid)


if __name__ == '__main__':
    unittest.main()
