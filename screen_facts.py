"""Program-timeline screen receipts. No route, reviewed lane, or capture clock evidence."""
from contextlib import ExitStack
from dataclasses import dataclass
import math
import re
import time

import camera_probe as probe
import camera_window
import lane_vision
import screen_overlay

_FULL_FRAME = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
_PRIVATE_LABEL_FORM = re.compile(
    r'\d{5}|[a-zA-Z]{10}|[a-zA-Z0-9_-]{16}|\d{2,3}[가-힣]\d{4}|\d{2,4}[- ()]+\d{3,4}[- ]+\d{4}')
_WINDOW_ERRORS = {
    'invalid_label': '목록 지점명 형식 미확인',
    'window_timeout': '영상 수집 시간 초과',
    'window_unavailable': '재생 구간 수신·디코딩 미확인',
    'window_invalid': '프레임 형식 또는 재생 시간축 미확인',
}
_DETECTOR_ERRORS = {
    'unavailable': '로컬 차량 검출기 사용 불가',
    'detector_failed': '로컬 차량 검출 실패',
    'detector_timeout': '차량 검출 시간 초과',
    'count_mismatch': '프레임별 추론 결과 수 불일치',
}


def safe_camera_label(label: object) -> bool:
    """Bound public catalog names; reject URL, coordinate, phone, plate and token forms."""
    return (type(label) is str and label == label.strip()
            and re.fullmatch(r'[가-힣a-zA-Z0-9\[\] ()·_-]{1,90}', label) is not None
            and not _PRIVATE_LABEL_FORM.search(label))


def _public_overlay(labels):
    # The OCR layer is an optional data source, not trusted renderer input.
    return (type(labels) is tuple and len(labels) <= 6
            and all(type(label) is str and screen_overlay.is_public_label(label) for label in labels))


@dataclass(frozen=True, slots=True)
class ScreenFacts:
    label: str
    decoded_frames: int
    program_duration_s: float | None
    vehicle_hit_frames: int | None = None
    detector_status: str = 'unavailable'
    overlay: tuple[str, ...] = ()
    recording: bool = False

    def __post_init__(self):
        n, span, hits = self.decoded_frames, self.program_duration_s, self.vehicle_hit_frames
        if (not safe_camera_label(self.label) or type(n) is not int or not 0 <= n <= 41
                or type(self.detector_status) is not str or not _public_overlay(self.overlay)
                or type(self.recording) is not bool):
            raise ValueError('화면 관측 형식 오류')
        if n == 0:
            valid = span is None and self.detector_status in _WINDOW_ERRORS and not self.overlay and hits is None
        else:
            valid = (type(span) in (int, float) and 0 <= span <= 41 and
                     ((type(hits) is int and 0 <= hits <= n and self.detector_status == 'observed')
                      or (hits is None and self.detector_status in _DETECTOR_ERRORS)))
        if not valid:
            raise ValueError('화면 관측 수치·상태 오류')

    def render(self) -> str:
        fields = [('로컬 시험 녹화본 · 실시간 아님 · 전체 화면' if self.recording else
                   f'국토교통부 ITS · 목록 지점 「{self.label}」 · 전체 화면')]
        if self.decoded_frames:
            fields.append(f'재생 시간축 {self.program_duration_s:.3f}초 · 디코딩 {self.decoded_frames}프레임')
            if self.vehicle_hit_frames is not None:
                fields.append(f'차량 후보 상자가 있는 프레임 {self.vehicle_hit_frames}/{self.decoded_frames}'
                              ' (차량 대수가 아니며 미검출은 빈 도로의 근거가 아님)')
            else:
                fields.append(_DETECTOR_ERRORS[self.detector_status])
            fields.append('화면 글자(OCR): ' + (', '.join(self.overlay) or '미확인'))
        else:
            fields.append(_WINDOW_ERRORS[self.detector_status])
        fields.append('화질·가림 미검수, 진행 방향·센서 촬영 시각 미확인')
        return ' · '.join(fields)


def _timed_out(error, deadline):
    return (time.monotonic() >= deadline or isinstance(error, TimeoutError)
            or (isinstance(error, probe.CameraProbeError) and error.args == (probe.TIMEOUT,)))


def _program_span(frames):
    if not isinstance(frames, (list, tuple)) or not 1 <= len(frames) <= 41:
        return None
    previous = None
    for stamp, pixels in frames:
        if (type(stamp) not in (int, float) or not math.isfinite(stamp)
                or type(pixels) is not bytes or len(pixels) != camera_window.DETAIL_FRAME_BYTES
                or (previous is not None and not 0 < stamp - previous <= 1)):
            return None
        previous = stamp
    return previous - frames[0][0]


def observe_screen(label: str, url: str, deadline: float) -> ScreenFacts:
    """Inspect one explicitly selected HLS window, in memory, before an absolute monotonic deadline."""
    try:
        probe.validate_media_url(url)
    except probe.CameraProbeError:
        return ScreenFacts(label if safe_camera_label(label) else '지점 미확인', 0, None,
                           detector_status='window_unavailable' if safe_camera_label(label) else 'invalid_label')
    return _observe(label, deadline, lambda until: camera_window.fetch_window(
        url, until, clock_offset_s=0., uncertainty_s=.5, detailed=True), recording=False)


def observe_decoded_screen(label: str, frames, deadline: float) -> ScreenFacts:
    """Offline-only path: observe supplied presentation-timed pixels, never a live source."""
    return _observe(label, deadline, lambda _: frames, recording=True)


def _observe(label, deadline, load_frames, *, recording):
    def failed(status):
        return ScreenFacts(label, 0, None, detector_status=status, recording=recording)

    if not safe_camera_label(label):
        label = '지점 미확인'
        return failed('invalid_label')
    if type(deadline) not in (int, float) or not 0 < deadline < math.inf:
        return failed('window_timeout')
    # Cleanup and delivery of an in-budget partial receipt must fit the caller's cutoff too.
    deadline = min(deadline, time.monotonic() + probe.CHECK_BUDGET) - .5
    workers = ExitStack()
    try:
        try:
            probe.remaining(deadline)
        except probe.CameraProbeError as error:
            status = 'window_timeout' if _timed_out(error, deadline) else 'window_unavailable'
            return failed(status)

        # Prewarm while fetching. A missing local environment must not veto decoding or OCR.
        try:
            detect = workers.enter_context(lane_vision.prepared_detector(_FULL_FRAME, deadline))
        except Exception:
            detect = None
        try:
            # Offset zero follows EXT-X-PROGRAM-DATE-TIME, not the camera sensor clock.
            frames = load_frames(deadline)
            probe.remaining(deadline)
            span = _program_span(frames)
        except Exception as error:
            status = 'window_timeout' if _timed_out(error, deadline) else 'window_unavailable'
            return failed(status)
        if span is None:
            return failed('window_invalid')

        hits, status = None, 'unavailable'
        if detect is not None:
            try:
                probe.remaining(deadline)
                predictions = detect(frames)
                probe.remaining(deadline)
                if not isinstance(predictions, (list, tuple)):
                    status = 'detector_failed'
                elif len(predictions) != len(frames):
                    status = 'count_mismatch'
                elif all(isinstance(row, (list, tuple)) for row in predictions):
                    hits, status = sum(bool(row) for row in predictions), 'observed'
                else:
                    status = 'detector_failed'
            except Exception as error:
                status = 'detector_timeout' if _timed_out(error, deadline) else 'detector_failed'
    finally:
        try:
            workers.close()
        except Exception:
            pass  # Teardown diagnostics may contain private process input, not screen evidence.

    # OCR never overwrites a completed detector or window observation (or vice versa).
    overlay = ()
    try:
        probe.remaining(deadline)
        labels = screen_overlay.read_overlay(frames, deadline)
        probe.remaining(deadline)
        if _public_overlay(labels):
            overlay = labels
    except Exception:
        pass  # Neither raw OCR nor a library exception may appear in a chat or receipt.
    return ScreenFacts(label, len(frames), span, hits, status, overlay, recording=recording)
