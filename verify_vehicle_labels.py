"""Offline motor-vehicle box benchmark (counts only; never downloads/extracts media).

Supply the unmodified coco128.zip from https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip
or a byte-identical mirror. This is a fixed subset of COCO *train2017*, separate
from our five development photos, not a certified holdout from model training.
All 128 photos use the full frame, no road polygon, no tuning. This measures
single-image detection, not camera approval, lane assignment, tracking or queues.

COCO annotations: CC BY 4.0; each Flickr photo retains its own license
(https://cocodataset.org/#termsofuse). The ZIP includes GPL-3.0 for the
Ultralytics conversion software, not a blanket license for the photographs.
Optional historic baseline: chuanqi305/MobileNet-SSD (existing local weights required).
Current: Megvii YOLOX-Tiny 0.1.1rc0 (Apache-2.0), using the same deployed box filters.
"""
import argparse
import hashlib
import io
import math
from pathlib import Path
import re
import time
import zipfile

from camera_probe import CameraProbeError
from lane_vision import Box, make_detector


_DATASET_SHA256 = '61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e'
_IMAGE = re.compile(r'coco128/images/train2017/([0-9]{12})\.jpg')
_VEHICLES = {2, 3, 5, 7}  # COCO's contiguous YOLO IDs: car, motorcycle, bus, truck.
_BASELINE_FILES = (
    ('deploy.prototxt', 128_000, '2d180f723b3109e21f8287f6b3c691390d07b60eed998327cd3259ffa0e50608'),
    ('mobilenet_iter_73000.caffemodel', 32_000_000, '52eed8be80522c152a17fb56740de705b79881bde1a167e0e747310523685fc7'),
)


def _verified_bytes(path, limit, expected):
    with path.open('rb') as stream:
        data = stream.read(limit + 1)
    if len(data) > limit or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'{path.name}: size or SHA-256 mismatch')
    return data


def _members(archive):
    entries = archive.infolist()
    by_name = {entry.filename: entry for entry in entries}
    if len(entries) > 300 or len(by_name) != len(entries):
        raise ValueError('too many or duplicate ZIP members')
    pairs = []
    for name, image in sorted(by_name.items()):
        match = _IMAGE.fullmatch(name)
        if not match:
            continue
        label = by_name.get(f'coco128/labels/train2017/{match[1]}.txt')
        if not 0 < image.file_size <= 1_000_000 or (label and label.file_size > 64_000):
            raise ValueError('oversize or empty image, or oversize annotation')
        pairs.append((image, label))
    if len(pairs) != 128:
        raise ValueError(f'expected 128 COCO128 image members, found {len(pairs)}')
    return pairs


def vehicle_truth(data):
    """Validate *all* YOLO rows; retain every motor vehicle regardless of size/edge."""
    boxes = []
    for line in data.decode('ascii').splitlines():
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5 or not fields[0].isdigit() or not 0 <= int(fields[0]) < 80:
            raise ValueError('invalid COCO128 label row or class')
        cx, cy, w, h = map(float, fields[1:])
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError('invalid normalized center or dimensions')
        left, top, right, bottom = cx-w/2, cy-h/2, cx+w/2, cy+h/2
        # Rounded decimal centers/sizes in the archive overshoot by <= 0.0000005.
        if min(left, top) < -1e-6 or max(right, bottom) > 1 + 1e-6:
            raise ValueError('ground-truth box outside frame')
        box = (max(0., left), max(0., top), min(1., right), min(1., bottom))
        if _area(box) <= 0:
            raise ValueError('degenerate ground-truth box')
        if int(fields[0]) in _VEHICLES:
            boxes.append(box)
    return boxes


def _overlap(a, b):
    return (max(0., min(a[2], b[2]) - max(a[0], b[0])) *
            max(0., min(a[3], b[3]) - max(a[1], b[1])))


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _iou(a, b):
    intersection = _overlap(a, b)
    return intersection / (_area(a) + _area(b) - intersection)


def match_frame(truth, detections):
    """Return (truth index, detection index) pairs at IoU >= .5.

    Ties retain detector/label order. Predictions already passed each detector's
    native vehicle filter; VOC, COCO and OMZ class IDs are never compared here.
    """
    unmatched = list(range(len(truth)))
    matches = []
    for index, box in sorted(enumerate(detections), key=lambda item: -item[1].confidence):
        if not (0 <= box.x1 < box.x2 <= 1 and 0 <= box.y1 < box.y2 <= 1 and
                math.isfinite(box.confidence) and 0 <= box.confidence <= 1):
            raise ValueError('invalid detector box or confidence')
        if unmatched:
            scores = [_iou(box, truth[i]) for i in unmatched]
            best = max(scores)
            if best >= .5:
                matches.append((unmatched.pop(scores.index(best)), index))
    return matches


def score_frame(truth, detections):
    tp = len(match_frame(truth, detections))
    return tp, len(detections) - tp, len(truth) - tp


def _baseline_boxes(rows):
    # Frozen historical whole-frame decoder. Do not borrow candidate filters.
    boxes = []
    for _, label, score, left, top, right, bottom in rows:
        if label not in {6, 7, 14} or not .60 <= score <= 1:
            continue
        if not (0 < left < right < 1 and 0 <= top < bottom < 1):
            continue
        box = Box(float(left), float(top), float(right), float(bottom), int(label), float(score))
        if (box.x2-box.x1)*320 >= 6 and (box.y2-box.y1)*180 >= 5:
            boxes.append(box)
    kept = []
    for box in sorted(boxes, key=lambda b: -b.confidence):
        for other in kept:
            overlap = _overlap(box, other)
            if (overlap >= .45 * (_area(box) + _area(other) - overlap) or
                    overlap >= .85 * min(_area(box), _area(other))):
                break
        else:
            kept.append(box)
    return kept


def _baseline_detector():
    import cv2
    import numpy as np

    root = Path(__file__).resolve().parent / 'local_data' / 'lane_model'
    proto, weights = (np.frombuffer(_verified_bytes(root/name, limit, digest), np.uint8)
                      for name, limit, digest in _BASELINE_FILES)
    net = cv2.dnn.readNetFromCaffe(proto, weights)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def detect(rgb):
        frame = np.frombuffer(rgb, np.uint8).reshape(180, 320, 3)
        net.setInput(cv2.dnn.blobFromImage(frame, 1 / 127.5, (300, 300), (127.5,) * 3,
                                           swapRB=True, crop=False))
        return _baseline_boxes(net.forward()[0, 0])

    return detect


def verify(dataset, baseline):
    start = time.perf_counter()
    # Check the identity before parsing ZIP metadata or calling the JPEG decoder.
    data = _verified_bytes(dataset, 8_000_000, _DATASET_SHA256)
    import cv2
    import numpy as np

    cv2.setNumThreads(2)
    size = (320, 180) if baseline else (640, 360)
    detector = _baseline_detector() if baseline else make_detector()
    tp = fp = fn = positive = negative_fp = missing = 0
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        pairs = _members(archive)
        for image, label in pairs:
            # Missing .txt is a negative in this YOLO export. Orphan .txt files
            # have no corresponding photo: they are never read/scored as frames.
            truth = vehicle_truth(archive.read(label)) if label else []
            bgr = cv2.imdecode(np.frombuffer(archive.read(image), np.uint8),
                               cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if bgr is None:
                raise ValueError('unreadable JPEG')
            rgb = cv2.cvtColor(cv2.resize(bgr, size, interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            hit, extra, miss = score_frame(truth, detector(rgb.tobytes()))
            tp += hit
            fp += extra
            fn += miss
            positive += bool(truth)
            negative_fp += 0 if truth else extra
            missing += label is None
    print(f"mode={'baseline' if baseline else 'production'} rgb={size[0]}x{size[1]} "
          f'frames={len(pairs)} positive={positive} negative={len(pairs)-positive} missing_labels={missing} '
          f'gt={tp+fn} detections={tp+fp} tp={tp} fp={fp} fn={fn} fp_on_negative={negative_fp} '
          f'wall_seconds={time.perf_counter()-start:.3f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Offline COCO128 class-agnostic motor-vehicle detection at IoU >= 0.50.',
                                     epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, required=True, help='explicit local path to the pinned coco128.zip')
    parser.add_argument('--baseline', action='store_true', help='use historical 320x180 MobileNet-SSD instead of 640x360 production')
    args = parser.parse_args()
    try:
        verify(args.dataset, args.baseline)
    except (CameraProbeError, OSError, ValueError, ImportError, zipfile.BadZipFile) as exc:
        parser.exit(1, f'benchmark failed: {exc}\n')
