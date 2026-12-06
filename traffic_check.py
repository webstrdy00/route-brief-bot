import argparse
import json
from itertools import groupby
from pathlib import Path

from kakao_routes import decode_kakao
from naver_routes import decode_naver
from tmap_routes import decode_tmap
from traffic_routes import Route, RouteOptions, Segment, TrafficState, compare_routes


CASES = {
    "suwon-pangyo": "수원역 → 판교역",
    "seoul-yeouido": "서울시청 → 여의도공원",
}
PROVIDERS = {
    "kakao": ("", decode_kakao),
    "naver": ("naver_", decode_naver),
    "tmap": ("tmap_", decode_tmap),
}
FIXTURES = Path(__file__).resolve().parent / "fixtures"


def minutes(seconds: int) -> int:
    return max(1, (seconds + 30) // 60) if seconds else 0


def route_line(label: str, route: Route) -> str:
    toll = f"통행료 {route.toll_krw:,}원" if route.toll_krw is not None else "통행료 미확인"
    return f"{label} 약 {minutes(route.duration_s)}분 · {route.distance_m / 1000:g} km · {toll}"


def slow_road(segment: Segment) -> tuple[str, str] | None:
    if segment.state in (TrafficState.CONGESTED, TrafficState.DELAYED, TrafficState.SLOW) and segment.distance_m > 0:
        return segment.name or "이름 미확인 도로", segment.state.value
    return None


def traffic_line(label: str, route: Route) -> str:
    if route.impassable:
        return f"{label} 교통 상태 · 사고로 통행 불가 표시"

    bottlenecks = []
    for key, group in groupby(route.segments, key=slow_road):
        if key is not None:
            road, state = key
            bottlenecks.append((road, state, sum(segment.distance_m for segment in group)))
    bottlenecks.sort(key=lambda item: item[2], reverse=True)
    coverage = route.traffic_coverage
    if bottlenecks:
        status = ", ".join(f"{road} {distance / 1000:g} km {state}" for road, state, distance in bottlenecks[:2])
    elif coverage is not None and coverage >= 0.7:
        status = "확인된 구간에 정체·지체 표시 없음"
    else:
        status = "정체 정보 일부 미확인"

    if coverage is None:
        status += " · 상태 확인 범위 미확인"
    else:
        status += f" · 교통 상태 확인 {coverage:.0%}"
        if bottlenecks and coverage < 0.7:
            status += " · 나머지 구간 일부 미확인"
    return f"{label} 교통 상태 · {status}"


def render_sample(title: str, options: RouteOptions) -> str:
    lines = [f"[합성 샘플 · {options.provider}] {title}"]
    result = compare_routes(options)
    if result is None:
        if options.traffic_disruption:
            lines.append("경로 확인 실패 · 출발지, 도착지 또는 경유지 주변 교통 장애 표시")
        else:
            lines.append("유효한 경로 없음")
        return "\n".join(lines)

    lines.extend([route_line("기본 경로", result.baseline), traffic_line("기본 경로", result.baseline)])
    alternative = result.alternative
    saving = result.saved_s
    if alternative is None or saving is None:
        if options.returned_count <= 1:
            lines.append("대체 경로 미제공")
        else:
            lines.append("비교할 수 있는 대체 경로 없음")
        return "\n".join(lines)

    lines.extend([route_line("대체 경로", alternative), traffic_line("대체 경로", alternative)])
    if result.baseline.impassable:
        lines.append("기본 경로 통행 불가 표시 · 대체 경로의 해당 구간 회피 여부 미확인")
    elif result.meaningful_saving:
        lines.append(f"우회 시 약 {minutes(saving)}분 절감")
    elif saving == 0:
        lines.append("기본 경로와 대체 경로의 예상 시간 같음")
    elif saving > 0:
        lines.append(f"대체 경로 약 {minutes(saving)}분 빠름 · 우회 권장 기준 미달")
    else:
        lines.append(f"대체 경로 약 {minutes(-saving)}분 더 소요")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="카카오·네이버·티맵의 합성 교통 데이터를 비교합니다.")
    parser.add_argument("--case", choices=CASES, help="한 경로만 실행합니다.")
    parser.add_argument("--provider", choices=PROVIDERS, help="한 공급자만 표시합니다.")
    args = parser.parse_args()

    selected_cases = (args.case,) if args.case else CASES
    selected_providers = (args.provider,) if args.provider else PROVIDERS
    reports = []
    for case in selected_cases:
        fixture = case.replace("-", "_") + ".json"
        for provider in selected_providers:
            prefix, decode = PROVIDERS[provider]
            payload = json.loads((FIXTURES / (prefix + fixture)).read_text(encoding="utf-8"))
            reports.append(render_sample(CASES[case], decode(payload)))
    print("\n\n".join(reports))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
