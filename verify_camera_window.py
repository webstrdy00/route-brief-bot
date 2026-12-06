"""One bounded live ITS window, using presentation time only; no route decision."""
import argparse
import sys
import time

import camera_probe as probe
from camera_window import fetch_window
from install_lane_model import DETECTOR_ID
from lane_vision import prepared_detector

_FULL_FRAME = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))


def check():
    start = time.monotonic()
    deadline = start + probe.CHECK_BUDGET
    stage = '목록 조회'
    marks = []
    stage_start = start

    def advance(name):
        nonlocal stage_start, stage
        now = time.monotonic()
        marks.append(f'{stage} {now-stage_start:.2f}초')
        stage_start, stage = now, name

    evidence = '차량 통과·정체 미판정'
    worker_timings = {}
    ok = False
    try:
        key = probe.prepare_catalog(deadline)
        url = probe._camera_url(probe._catalog_body(key, 'ex', ('127.0', '127.12', '37.3', '37.44'), deadline))
        advance('검출기 준비 시작')
        with prepared_detector(_FULL_FRAME, deadline, timings=worker_timings) as detect:
            advance('영상 수집·검증·디코딩')
            # Zero offset describes the PROGRAM clock in this diagnostic only.
            frames = fetch_window(url, deadline, clock_offset_s=0., uncertainty_s=.5, detailed=True)
            span = frames[-1][0] - frames[0][0]
            evidence = f'재생 시간축 {span:.3f}초 · 실제 {len(frames)}프레임'
            advance('남은 모델 준비·추론')
            predictions = detect(frames)
        if len(predictions) != len(frames):
            raise probe.CameraProbeError('프레임별 추론 결과 수 불일치')
        hits = sum(bool(boxes) for boxes in predictions)
        probe.remaining(deadline)
        evidence += (f' · 모델 처리 {len(predictions)}프레임'
                     f' · 전체 화면 차량 후보 상자가 있는 프레임 {hits}/{len(frames)}'
                     ' (차량 대수·차로 통과 아님)')
        ok = True
    except probe.CameraProbeError as error:
        evidence += f' · {stage} 실패: {error}'
    advance('완료')
    # Worker initialization overlaps acquisition. Do not add its elapsed time
    # a second time or print arbitrary provider/worker strings in a receipt.
    details = ' / '.join(f'{label} {worker_timings[key]:.2f}초' for key, label in
                         [('model_init_s', '모델 초기화'), ('model_wait_s', '수집 후 준비 대기'),
                          ('window_ipc_s', '픽셀 전송~결과 수신'), ('model_forward_s', '모델 추론')]
                         if key in worker_timings)
    receipt = (f'{probe.CAMERA_NAME} · {evidence}\n검출기: {DETECTOR_ID}\n' + ' / '.join(marks) +
               f' / 합계 {stage_start-start:.2f}초 (공통 기한 {probe.CHECK_BUDGET:g}초)\n'
               + (f'작업자 내부 측정(총합과 중복): {details}\n' if details else '') +
               '수신·연산 진단 전용: 센서 촬영 시각·방향·차로·교통 판정 근거가 아닙니다.')
    return ok, receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true', help='청계운중교 실제 HLS 및 프로젝트 로컬 검출기 검사')
    if not parser.parse_args(argv).live:
        print('미조회 · 검증하려면 --live를 지정하세요.')
        return 0
    ok, receipt = check()
    print(receipt, file=sys.stdout if ok else sys.stderr)
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
