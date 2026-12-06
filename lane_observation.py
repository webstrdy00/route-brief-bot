"""Render only a reviewed, still-current lane observation, never a whole-route clearance."""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import isfinite

from cctv_frames import MAX_FRAME_AGE

_KST = timezone(timedelta(hours=9))


@dataclass(frozen=True)
class LaneObservation:
    camera: str
    lane: str
    first: float
    last: float
    uncertainty: float
    expires: float
    passing: bool | None
    congested: bool | None
    # Optional literal screen text; not used for clock, direction, or the verdict.
    overlay: tuple[str, ...] | None = None

    def is_current(self, now: float) -> bool:
        return all(isfinite(x) for x in (self.first, self.last, self.uncertainty, self.expires, now)) and not (
            self.uncertainty < 0 or self.first >= self.last or self.last + self.uncertainty > now
            or now - self.last + self.uncertainty > MAX_FRAME_AGE or now >= self.expires
        )

    def render(self, now: float) -> str:
        if not self.is_current(now):
            return '촬영 시각 또는 검수 유효기간 확인 실패 · 차량 통과·정체 미판정'
        crossing = {True: '차량 통과 관측', False: '관측 창에서 통과 미확인', None: '차량 통과 판단 불가'}[self.passing]
        queue = {True: '지속 서행·정체 관측', False: '관측 창에서 지속 정체 신호 없음', None: '지속 정체 판단 불가'}[self.congested]
        start = datetime.fromtimestamp(self.first, _KST).strftime('%Y-%m-%d %H:%M:%S')
        end = datetime.fromtimestamp(self.last, _KST).strftime('%H:%M:%S')
        return (f'국토교통부 ITS · {self.camera} · {self.lane} · 촬영 {start}~{end} KST '
                f'(검수 시각 오차 ±{self.uncertainty:g}초) · {crossing} / {queue} · 해당 차로 관측 구간 한정')
