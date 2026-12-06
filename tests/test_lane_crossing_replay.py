"""Offline reference and replay contract; no dataset, decoder or model required."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType, SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from camera_probe import CameraProbeError
import lane_vision
import verify_lane_crossing as replay


DEFAULT = replay.CASES['MVI_39031']
A, B = DEFAULT.axis
MID = tuple((a+b)/2 for a, b in zip(A, B))
HEADER = ',filename,width,height,class,xmin,ymin,xmax,ymax,confidence,target_id'


def row(i, target, foot, cls='vehicle'):
    x, y = foot[0] * 960, foot[1] * 540
    return f'0,img{i:05d}.jpg,960,540,{cls},{x-16},{y-24},{x+16},{y},1.0,{target}'


def labels(*rows):
    return ('\n'.join([HEADER, *rows]) + '\n').encode('ascii')


def detector_box(foot):
    x, y = foot
    return lane_vision.Box(x-16/960, y-24/540, x+16/960, y, 0, .95)


def fixture_pin(annotation):
    return hashlib.sha256(hashlib.sha256(annotation).digest() + 41 * hashlib.sha256(b'jpeg').digest()).hexdigest()


def fixture_case(annotation, name='MVI_39031'):
    case = replay.CASES[name]._replace(members_sha256=fixture_pin(annotation))
    return patch.object(replay, 'CASES', MappingProxyType({**replay.CASES, name: case}))


class PassingReplayTests(unittest.TestCase):
    def test_full_frame_truth_counts_distinct_ids_not_rows_or_recrossings(self):
        # Neither 502 nor 503 is a sampled detector frame. CSV need not be sorted.
        rs = [row(502, 2, A), row(503, 2, B), row(504, 2, A), row(505, 2, B),
              row(502, 3, A), row(503, 3, B), row(503, 3, B)]
        self.assertEqual(replay.reference_counts(labels(*reversed(rs))), (2, 1))
        with self.assertRaisesRegex(replay.ReplayError, 'conflicting boxes'):
            replay.reference_counts(labels(*rs, row(503, 3, A)))

    def test_only_opposite_travel_counts_and_ignored_regions_never_supply_ids(self):
        rs = [row(501, 1, B), row(502, 1, A), row(501, 2, A), row(502, 3, B),
              row(501, -1, A), row(502, -1, B), row(501, 4, A, 'ignored'), row(502, 4, B, 'ignored')]
        self.assertEqual(replay.reference_counts(labels(*rs)), (0, 1))
        with self.assertRaisesRegex(replay.ReplayError, 'no reference vehicles'):
            replay.reference_counts(labels(row(501, -1, A)))

    def test_gaps_boundary_and_out_of_window_points_break_tracks(self):
        rs = [row(501, 1, A), row(503, 1, B), row(501, 2, A), row(502, 2, DEFAULT.roi[0]),
              row(503, 2, B), row(500, 3, A), row(501, 3, B), row(1001, 4, B), row(1002, 4, A)]
        self.assertEqual(replay.reference_counts(labels(*rs)), (0, 0))

    def test_touch_without_change_of_side_is_not_a_crossing(self):
        for last, expected in ((A, (0, 0)), (MID, (0, 0)), (B, (1, 0))):
            with self.subTest(last=last):
                self.assertEqual(replay.reference_counts(labels(row(501, 7, A), row(502, 7, MID),
                                                               row(503, 7, last))), expected)

    def test_quality_and_tracker_abstentions_are_neither_false_negatives_nor_true_negatives(self):
        names = []
        annotation = labels(row(510, 1, A), row(511, 1, B))

        def reader(name):
            names.append(name)
            return annotation if name == DEFAULT.labels else b'jpeg'

        with fixture_case(annotation), patch.object(
                replay, '_rgb', return_value=b'rgb'), patch.object(
                replay, 'assess_lane', side_effect=[CameraProbeError(replay._UNSTABLE), (None, None)]) as assess:
            report = replay.evaluate(reader)
        expected_frames = [501 + round(i*12.5) for i in range(41)]
        self.assertEqual(names, [DEFAULT.labels] + [f'{DEFAULT.directory}img{i:05d}.jpg' for i in expected_frames])
        self.assertEqual([t for t, _ in assess.call_args_list[0].args[0]], [(i-501)/25 for i in expected_frames])
        self.assertEqual([c.args[1].axis for c in assess.call_args_list], [DEFAULT.axis, DEFAULT.axis[::-1]])
        self.assertEqual(report['passing_window_counts'], dict(tp=0, fp=0, fn=0, tn=0, abstained_positive=1,
                                                            abstained_negative=1))
        self.assertEqual(report['queue_truth'], 'not annotated')
        self.assertNotIn('diagnostics', report)
        for direction, n in [('forward', 1), ('reverse', 0)]:
            result = report['directions'][direction]
            self.assertEqual(result['reference_crossing_vehicles'], n)
            self.assertIsNone(result['passing'])
            self.assertIsNone(result['congestion'])

    def test_fixed_sequences_use_their_own_pinned_members_and_geometry(self):
        for sequence, directory, pin in [
                ('MVI_39311', 'detrac_65_MVI_39311/',
                 '264835d380e9acc7551e11ee03da9291941e258a40eb48daaa1e738ee179d08d'),
                ('MVI_39361', 'detrac_66_MVI_39361/',
                 '55c7a607f0744875e0353fc254e6eedaa4ddcb469baddddb3f897492a27e367f'),
                ('MVI_40863', 'detrac_92_MVI_40863/',
                 '0da4ec863fffdbc6e028c95203ab9f506aa81dd7aed3400ea9d3c5ecd04caa2f')]:
            case = replay.CASES[sequence]
            self.assertEqual((case.directory, case.members_sha256), (directory, pin))
            a, b = case.axis
            annotation = labels(row(501, 1, a), row(502, 1, b))
            names = []

            def reader(name):
                names.append(name)
                return annotation if name == directory + 'annotations.csv' else b'jpeg'

            with self.subTest(sequence=sequence), fixture_case(annotation, sequence), patch.object(
                    replay, '_rgb', return_value=b'rgb'), patch.object(
                    replay, 'assess_lane', return_value=(None, None)) as assess, patch.object(
                    replay, '_detect_window', return_value=[[detector_box(a)]] + [[] for _ in range(40)]) as detect:
                report = replay.evaluate(reader, sequence=sequence, diagnose=True)
            self.assertEqual(names, [case.labels] + [f'{directory}img{i:05d}.jpg' for i in replay.SAMPLES])
            self.assertEqual(report['sequence'], directory)
            self.assertEqual(report['members_sha256'], fixture_pin(annotation))
            self.assertEqual([(c.args[1].roi, c.args[1].axis) for c in assess.call_args_list],
                             [(case.roi, case.axis), (case.roi, case.axis[::-1])])
            self.assertEqual([report['directions'][d]['reference_crossing_vehicles'] for d in ('forward', 'reverse')],
                             [1, 0])
            self.assertEqual(detect.call_args.args[1], case.roi)
            self.assertEqual(report['diagnostics']['detector']['postfilter_box_counts_iou50'], dict(tp=1, fp=0, fn=0))

    def test_unknown_sequence_rejected_before_reads_and_other_case_pin_never_accepted(self):
        def no_reads(_):
            self.fail('unknown sequence attempted a dataset read')

        with self.assertRaisesRegex(replay.ReplayError, 'unknown UA-DETRAC sequence'):
            replay.evaluate(no_reads, sequence='../MVI_39311')
        annotation = labels(row(501, 1, A))
        with fixture_case(annotation, 'MVI_39311'), patch.object(replay, '_rgb') as decode, patch.object(
                replay, '_annotation_tracks') as parse, patch.object(replay, '_detect_window') as detect:
            with self.assertRaisesRegex(replay.ReplayError, 'SHA-256 mismatch'):
                replay.evaluate(lambda name: annotation if name == replay.CASES['MVI_39361'].labels else b'jpeg',
                                sequence='MVI_39361', diagnose=True)
        parse.assert_not_called()
        decode.assert_not_called()
        detect.assert_not_called()

    def test_diagnostic_box_hits_are_not_linked_crossings(self):
        # Five accurate consecutive boxes for ID 1 move too far to link. ID 2
        # has a run broken by the inner margin; ID 3 by a missing sampled frame.
        rs = [row(502, 1, B)]  # Full-rate 501 -> 502 is a reference crossing.
        actual = [[] for _ in replay.SAMPLES]
        for i, foot in enumerate((A, B, A, B, A)):
            rs.append(row(replay.SAMPLES[i], 1, foot))
            actual[i].append(detector_box(foot))
        for i in range(8, 15):
            rs.append(row(replay.SAMPLES[i], 2, (.605, .324) if i == 11 else A))
        for i in (20, 21, 22, 24, 25, 26):
            rs.append(row(replay.SAMPLES[i], 3, A))
        actual[30].append(detector_box(B))  # An unmatched detection on a negative frame.
        annotation = labels(*rs)
        with fixture_case(annotation), patch.object(
                replay, '_rgb', return_value=b'rgb'), patch.object(
                replay, '_detect_window', return_value=actual) as detect, patch.object(
                lane_vision, '_window_quality', side_effect=CameraProbeError(replay._UNSTABLE)):
            report = replay.evaluate(lambda name: annotation if name == DEFAULT.labels else b'jpeg', diagnose=True)
        detect.assert_called_once()
        frames, roi, _ = detect.call_args.args
        self.assertEqual(frames, [((i-501)/25, b'rgb') for i in replay.SAMPLES])
        self.assertEqual(roi, DEFAULT.roi)
        d = report['diagnostics']
        self.assertTrue(d['not_a_prediction'])
        self.assertTrue(d['scene_gate_bypassed'])
        ref, det = d['reference_boxes'], d['detector']
        self.assertTrue(ref['reference_boxes_only'])
        self.assertEqual((ref['roi_boxes'], ref['inner_margin_boxes'], ref['ids_with_5_consecutive_inner_samples']),
                         (18, 17, 1))
        self.assertEqual(det['postfilter_box_counts_iou50'], dict(tp=5, fp=1, fn=13))
        for direction in ('forward', 'reverse'):
            self.assertEqual(ref['directions'][direction], dict(max_linked_samples=3, passing=None, congestion=None))
            self.assertEqual(det['directions'][direction], dict(max_linked_samples=1, passing=None, congestion=None,
                                                               matched_crossing_vehicle_ids_count=0))
            self.assertEqual(report['directions'][direction]['quality_abstention'], replay._UNSTABLE)
        self.assertEqual(report['passing_window_counts'], dict(tp=0, fp=0, fn=0, tn=0, abstained_positive=1,
                                                              abstained_negative=1))

    def test_diagnostic_passing_does_not_override_scene_veto_or_repeat_inference(self):
        points = [tuple(a+r*(b-a) for a, b in zip(A, B)) for r in (.36, .42, .5, .58, .64)]
        annotation = labels(row(520, 1, A), row(521, 1, B), *(row(i, 1, p) for i, p in zip(replay.SAMPLES, points)))
        actual = [[detector_box(p)] for p in points] + [[] for _ in replay.SAMPLES[len(points):]]
        for veto in (True, False):
            with self.subTest(veto=veto), fixture_case(annotation), patch.object(
                    replay, '_rgb', return_value=b'rgb'), patch.object(
                    replay, '_detect_window', return_value=actual) as detect, patch.object(
                    lane_vision, '_window_quality', side_effect=CameraProbeError(replay._UNSTABLE) if veto else None
                    ) as quality:
                report = replay.evaluate(lambda name: annotation if name == DEFAULT.labels else b'jpeg', diagnose=True)
                self.assertEqual(quality.call_count, 2)
                detect.assert_called_once()
                for stage in ('reference_boxes', 'detector'):
                    self.assertIs(report['diagnostics'][stage]['directions']['forward']['passing'], True)
                    self.assertIsNone(report['diagnostics'][stage]['directions']['reverse']['passing'])
                self.assertIs(report['directions']['forward']['passing'], None if veto else True)
                self.assertEqual(report['passing_window_counts']['tp'], int(not veto))
                self.assertEqual(report['passing_window_counts']['abstained_positive'], int(veto))
                diag = report['diagnostics']['detector']
                self.assertEqual(diag['crossing_vehicle_boxes'], dict(reference=5, matched=5))
                self.assertEqual(diag['directions']['forward']['matched_crossing_vehicle_ids_count'], 1)
                self.assertEqual(diag['directions']['reverse']['matched_crossing_vehicle_ids_count'], 0)
                self.assertEqual(report['directions']['forward']['confirmed_crossing_vehicles'], int(not veto))

    def test_same_window_coincidence_and_id_switch_do_not_validate_a_crossing_track(self):
        points = [tuple(a+r*(b-a) for a,b in zip(A,B)) for r in (.36,.42,.5,.58,.64)]
        actual = [[detector_box(p)] for p in points] + [[] for _ in replay.SAMPLES[len(points):]]
        # ID 4 actually crosses at full FPS between two sampled frames. All five
        # boxes the tracker links are real, but they are not that vehicle's path.
        annotation = labels(row(520, 4, A), row(521, 4, B),
                            *(row(i, 1 if j < 2 else 2, pt)
                              for j, (i, pt) in enumerate(zip(replay.SAMPLES, points))))
        profiles = {'forward': SimpleNamespace(roi=DEFAULT.roi, axis=DEFAULT.axis, max_slow=.008,
                                               max_step=.4, min_queue=3)}
        diagnostic = replay._diagnostics(replay._annotation_tracks(annotation), actual,
                                         [(i-501)/25 for i in replay.SAMPLES], profiles, DEFAULT)
        detector = diagnostic['detector']
        self.assertEqual(detector['postfilter_box_counts_iou50'], dict(tp=5, fp=0, fn=0))
        self.assertEqual(detector['crossing_vehicle_boxes'], dict(reference=0, matched=0))
        self.assertTrue(detector['directions']['forward']['passing'])
        self.assertEqual(detector['directions']['forward']['matched_crossing_vehicle_ids_count'], 0)

    def test_unpinned_bytes_never_reach_annotation_parser_decoder_or_diagnostics(self):
        with patch.object(replay, '_rgb') as decode, patch.object(replay, '_annotation_tracks') as parse, patch.object(
                replay, '_detect_window') as detect:
            for diagnose in (False, True):
                with self.assertRaisesRegex(replay.ReplayError, 'SHA-256 mismatch'):
                    replay.evaluate(lambda _: b'unpinned', diagnose=diagnose)
        parse.assert_not_called()
        decode.assert_not_called()
        detect.assert_not_called()

    def test_local_zip_checks_sizes_before_read_and_crc_at_eof(self):
        with TemporaryDirectory() as root:
            path = Path(root) / 'fixture.zip'
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr(DEFAULT.labels, b'original contents')
            with patch.object(replay, '_ARCHIVE_SIZE', path.stat().st_size), patch.object(
                    replay, '_evaluate', side_effect=lambda read, case, **_: read(case.labels)) as evaluate:
                with patch.object(replay, '_CSV_LIMIT', 5), self.assertRaisesRegex(replay.ReplayError, 'entry size'):
                    replay.verify(path)
                self.assertEqual(replay.verify(path), b'original contents')
                self.assertFalse(evaluate.call_args.kwargs['diagnose'])
                self.assertEqual(replay.verify(path, diagnose=True), b'original contents')
                self.assertTrue(evaluate.call_args.kwargs['diagnose'])
                path.write_bytes(path.read_bytes().replace(b'original contents', b'modified contents'))
                with self.assertRaises(zipfile.BadZipFile):
                    replay.verify(path)

    def test_only_decisive_predictions_enter_confusion_matrix(self):
        self.assertEqual([replay._outcome(expected, predicted) for expected in (True, False)
                          for predicted in (True, False, None)],
                         ['tp', 'fn', 'abstained_positive', 'fp', 'tn', 'abstained_negative'])


if __name__ == '__main__':
    unittest.main()
