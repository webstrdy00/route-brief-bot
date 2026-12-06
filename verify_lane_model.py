"""Explicit public-photo replay through the production detector. Not a road observation."""
import argparse
import hashlib
import subprocess
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

from camera_probe import CameraProbeError
from install_lane_model import DETECTOR_ID
from lane_vision import assess_lane


def _pixels():
    import cv2
    import numpy as np

    url = ('https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/bb17b6c3eef36d80be441ae8e5339be66e8e3b7a'
           '/create_lmdb/Dataset/Images/3.jpg')
    photo = subprocess.check_output(['curl.exe', '-q', '-fsS', '--proto', '=https', '--max-time', '12',
                                     '--max-filesize', '2000000', url], timeout=15)
    if hashlib.sha256(photo).hexdigest() != 'cf1fee62880ca24a9544dd60a75cb4d29288478df3620d2cd78c02375200082a':
        raise ValueError('공개 시험 이미지 해시 불일치')
    rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(photo, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return rgb[253:330, 117:225]


def verify() -> bool:
    import cv2
    import numpy as np

    car = cv2.resize(_pixels(), (140, 100))
    texture = np.random.default_rng(12).integers(40, 130, (180, 320, 1), dtype=np.uint8)
    texture = np.repeat(np.repeat(texture, 2, axis=0), 2, axis=1).repeat(3, axis=2)
    profile = SimpleNamespace(roi=((.02,.33),(.98,.33),(.98,.85),(.02,.85)), axis=((.30,.63),(.70,.63)),
                              max_slow=.010, max_step=.24, min_queue=3)
    scenarios = [('정방향 단일 차량', lambda i: [25+4*i], (True, None)),
                 ('느린 대기열도 통과', lambda i: [14+i, 108+i, 200+i], (True, True)),
                 ('역방향 단일 차량', lambda i: [185-4*i], (None, None))]
    success = True
    for name, positions, expected in scenarios:
        frames = []
        for i in range(41):
            frame = texture.copy()
            for x in positions(i):
                frame[144:244, 2*x:2*x+140] = car
            frames.append((10000+i*.5, frame.tobytes()))
        observed = assess_lane(frames, profile, time.monotonic()+23)
        print(f'공개 사진 합성 재생 · {name}: 통과/정체 {observed} · 기대값 {expected}')
        success &= observed == expected
    return success


def verify_encoded(runs: int = 1) -> bool:
    """Reuse identical synthetic TS bytes, but acquire and infer anew under each deadline."""
    if type(runs) is not int or not 1 <= runs <= 20:
        raise ValueError('반복 횟수는 1~20입니다.')
    import cv2
    import numpy as np
    from lane_calibration import Landmark, landmark_template, validate_image_fields

    car = cv2.resize(_pixels(), (70, 50))
    image = np.random.default_rng(12).integers(40, 130, (180, 320, 1), dtype=np.uint8).repeat(3, axis=2)
    roi = ((.02,.33),(.98,.33),(.98,.85),(.02,.85))
    axis = ((.30,.63),(.70,.63))
    marks = []
    for idx, rect in enumerate(((.02,.02,.12,.12),(.72,.04,.82,.14),(.75,.87,.85,.97))):
        l, t, r, b = rect
        xs = [round(320*(l+(r-l)*i/4)) for i in range(5)]
        ys = [round(180*(t+(b-t)*i/4)) for i in range(5)]
        for row in range(4):
            for col in range(4):
                image[ys[row]:ys[row+1], xs[col]:xs[col+1]] = 24 + 206*((row+col,row,col)[idx] % 2)
        marks.append(Landmark(rect, landmark_template(image.tobytes(), rect)))
    validate_image_fields(dict(roi=list(roi), axis=list(axis),
                               landmarks=[dict(rect=m.rect, gray=list(m.gray)) for m in marks]))
    profile = SimpleNamespace(roi=roi, axis=axis, landmarks=marks, max_slow=.010, max_step=.24, min_queue=3)
    base = 'https://cctvsec.ktict.co.kr/synthetic/'
    payloads = {}
    for j in range(7):
        raw = []
        for n in range(30*j, 30*(j+1)):
            rgb = image.copy()
            for x in (14, 108, 200):
                x += n//5
                rgb[72:122, x:x+70] = car
            raw.append(rgb.tobytes())
        payloads[base+f's{j}.ts'] = subprocess.run(
            ['ffmpeg','-nostdin','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','320x180','-r','10',
             '-i','pipe:0','-an','-c:v','libx264','-bf','0','-pix_fmt','yuv420p','-crf','14','-preset',
             'ultrafast','-threads','1','-output_ts_offset',str(3*j+1),'-mpegts_copyts','1','-muxdelay','0',
             '-f','mpegts','pipe:1'], input=b''.join(raw), capture_output=True, timeout=8, check=True).stdout
    return _run_encoded(base, payloads, profile, runs)


def _run_encoded(base, payloads, profile, runs):
    import camera_window
    from camera_probe import CHECK_BUDGET
    from lane_vision import prepared_detector

    url = base+'index.m3u8'
    passed = 0
    print(f'검출기: {DETECTOR_ID}', flush=True)
    for attempt in range(1, runs + 1):
        # Relative PTS and encoded pixels stay fixed. Only the synthetic wall
        # clock origin moves so later trials test latency, not fixture expiry.
        epoch = time.time() - 35
        lines = ['#EXTM3U','#EXT-X-VERSION:3','#EXT-X-TARGETDURATION:3']
        for j in range(7):
            lines.extend(('#EXT-X-PROGRAM-DATE-TIME:'+datetime.fromtimestamp(epoch+3*j, timezone.utc).isoformat(),
                          '#EXTINF:3.000,', f's{j}.ts'))
        payloads[url] = '\n'.join(lines).encode()
        start = time.monotonic()
        deadline = start + CHECK_BUDGET
        timings = {}
        phase = '수집·디코딩'
        try:
            with (patch.object(camera_window, '_get', side_effect=lambda u, *_: (u, payloads[u])),
                  prepared_detector(profile.roi, deadline, timings=timings) as detect):
                frames = camera_window.fetch_window(url, deadline, clock_offset_s=0., uncertainty_s=.5, detailed=True)
                timings['acquisition_s'] = time.monotonic() - start
                phase = '시야 검사·추론·추적'
                observed = assess_lane(frames, profile, deadline, window_detector=detect)
            elapsed = time.monotonic() - start
            ok = len(frames) == 41 and observed == (True, True) and elapsed <= CHECK_BUDGET
            result = f'{len(frames)}프레임 · 통과/정체 {observed} · 기대값 (True, True)'
        except CameraProbeError as error:
            elapsed = time.monotonic() - start
            result, ok = f'{phase} 실패: {error}', False
        passed += ok
        stages = ' / '.join(f'{k}={v:.2f}' for k,v in timings.items())
        print(f'합성 H.264/TS {attempt}/{runs} · {result} · {elapsed:.2f}초 · '
              f'{"합격" if ok else "불합격"} ({stages})', flush=True)
    print(f'반복 결과 {passed}/{runs} · 공통 기한 {CHECK_BUDGET:g}초')
    return passed == runs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='공개 차량 사진의 통제된 이동 재생 (실시간 CCTV 아님)')
    cases = parser.add_mutually_exclusive_group(required=True)
    cases.add_argument('--replay', action='store_true')
    cases.add_argument('--encoded', action='store_true', help='압축에 따른 위치 흔들림과 지속 대기열 회귀 시험')
    parser.add_argument('--runs', type=int, metavar='N', help='--encoded에서 같은 입력으로 1~20회 독립 반복')
    args = parser.parse_args()
    if args.runs is not None and (not args.encoded or not 1 <= args.runs <= 20):
        parser.error('--runs는 --encoded와 함께 1~20 사이로 지정하세요.')
    try:
        raise SystemExit(0 if (verify_encoded(args.runs or 1) if args.encoded else verify()) else 1)
    except (CameraProbeError, OSError, ImportError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f'검출 모델 검증 실패: {exc}\n')
