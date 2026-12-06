"""Pure scoring/archive contract; no model, JPEG decoder, network or COCO download."""
import io
import unittest
import zipfile

from lane_vision import Box
from verify_vehicle_labels import _baseline_boxes, _members, score_frame, vehicle_truth


class VehicleLabelsTests(unittest.TestCase):
    def test_all_motor_classes_and_even_tiny_edge_truth_survive(self):
        rows = [f'{label} 0.0005 0.9995 0.001001 0.001001' for label in (2, 3, 5, 7)]
        rows += ['1 .5 .5 .2 .1', '6 .5 .5 .2 .1']  # Neither bicycles nor trains.
        truth = vehicle_truth('\n'.join(rows).encode())
        self.assertEqual(len(truth), 4)
        self.assertTrue(all(b[0] == 0 and b[3] == 1 for b in truth))
        self.assertEqual(score_frame(truth, []), (0, 0, 4))

    def test_malformed_rows_fail_even_when_not_a_motor_class(self):
        for row in (b'80 .5 .5 .1 .1', b'-1 .5 .5 .1 .1', b'2 nan .5 .1 .1',
                    b'5 .5 .5 inf .1', b'0 0 .2 .1 .1', b'7 .5 .5 .2 0', b'5 .1 .2 .3'):
            with self.subTest(row=row), self.assertRaises(ValueError):
                vehicle_truth(row)

    def test_match_is_inclusive_one_to_one_and_ignores_detector_class(self):
        pred = Box(0, 0, .5, 1, 0, .9)
        truth = [(0, 0, 1, 1)]
        self.assertEqual(score_frame(truth, [pred, pred._replace(class_id=14)]), (1, 1, 0))
        self.assertEqual(score_frame(truth, [pred._replace(x2=.4999)]), (0, 1, 1))
        self.assertEqual(score_frame(truth * 2, [pred]), (1, 0, 1))
        self.assertEqual(score_frame(vehicle_truth(b'\n'), [pred]), (0, 1, 0))

    def test_best_available_match_by_descending_confidence_not_input_order(self):
        truth = [(0, 0, .5, 1), (.125, 0, .625, 1)]
        only_first = Box(0, 0, .25, 1, 7, .95)
        either = Box(0, 0, .5, 1, 7, .80)
        self.assertEqual(score_frame(truth, [either, only_first]), (2, 0, 0))
        self.assertEqual(score_frame(truth, [either._replace(confidence=.99), only_first]), (1, 1, 1))

    def test_frozen_baseline_class_score_size_clip_and_cross_class_nms(self):
        rows = [(0, 7, .60, .1, 0, .5, .4),              # inclusive score and top boundary
                (0, 14, .60, .15, .05, .2, .1),          # inside first: old 85% containment
                (0, 6, .99, .6, .4, .7, .5),             # isolated high confidence
                (0, 7, .99, 0, .4, .2, .5),              # clipped left edge
                (0, 7, .99, .7, .4, .8, 1),              # clipped bottom
                (0, 7, .59, .7, .4, .8, .5),             # below historical cut
                (0, 7, .99, .7, .4, .71, .5),            # width < 6 original pixels
                (0, 7, .99, .7, .4, .8, .41),            # height < 5 original pixels
                (0, 2, .99, .7, .4, .8, .5)]             # not a VOC motor-vehicle class
        self.assertEqual([(b.class_id, b.confidence) for b in _baseline_boxes(rows)], [(6, .99), (7, .60)])

    def test_pairs_drive_frames_not_label_inventory_or_suffix_matches(self):
        with zipfile.ZipFile(io.BytesIO(), 'w') as archive:
            for i in range(128):
                archive.writestr(f'coco128/images/train2017/{i:012d}.jpg', b'x')
            archive.writestr('coco128/labels/train2017/000000000003.txt', b'')
            archive.writestr('coco128/labels/train2017/000000000128.txt', b'')  # orphan
            archive.writestr('other/coco128/images/train2017/000000000129.jpg', b'x')
            pairs = _members(archive)
            self.assertEqual(len(pairs), 128)
            self.assertEqual(sum(label is None for _, label in pairs), 127)
            self.assertEqual(pairs[3][1].filename, 'coco128/labels/train2017/000000000003.txt')
            archive.writestr('coco128/images/train2017/000000000128.jpg', b'x')
            with self.assertRaisesRegex(ValueError, 'expected 128'):
                _members(archive)


if __name__ == '__main__':
    unittest.main()
