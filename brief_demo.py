import argparse
import asyncio
import json
import re
import time
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Awaitable, Callable, Mapping

from brief_schedule import Outcome, run_brief
from camera_plan import Camera, CameraMatch, RoadBinding, RoadView, match_camera, verified_views
from cctv_frames import Observation, SYNTHETIC_SCENE, inspect_frames, synthetic_frames
from live_routes import Transport, make_live_jobs
from lane_observation import LaneObservation
from live_trip import resolve_live_trip
from offline_trip import Trip, parse_trip
from route_candidates import PROVIDER_NAMES, Candidate, ProviderResult, group_candidates, normalize_provider
from route_decision import decide
from traffic_check import route_line, traffic_line


FIXTURES = Path(__file__).resolve().parent / "fixtures"
KST = timezone(timedelta(hours=9))
SAMPLE_NOW = datetime(2026, 11, 28, 8, 31, 5, tzinfo=KST).timestamp()
FILE_PREFIXES = {"kakao": "", "naver": "naver_", "tmap": "tmap_"}
CAMERA_JOB = "route-camera-checks"
OPTION_NAMES = {
    "RECOMMEND": "추천", "alternative": "대안", "traoptimal": "추천", "trafast": "빠른 길",
    "0": "추천", "2": "최소시간",
}
STATUS_NAMES = {
    "ok": "조회 성공", "partial": "일부 응답", "no_route": "경로 없음", "not_requested": "요청 안 함",
    "not_configured": "설정 없음", "auth_failed": "인증 실패", "timeout": "시간 초과",
    "rate_limited": "호출 한도", "invalid_response": "응답 형식 오류", "failed": "조회 실패", "pending": "확인 중",
}
VIDEO_FAILURES = {
    "stale": "오래된 영상",
    "time_unknown": "촬영 시각 확인 못함",
    "still_only": "정지 영상만 있음",
    "frozen": "정지 화면 감지",
    "obscured": "차로 화면 가림",
    "few_vehicles": "차량 부족",
    "short_window": "관측 시간 부족",
    "insufficient_frames": "판독 가능한 프레임 부족",
}
EAST_VIEW = RoadView("sample-east-main", "판교 방면", "본선", "진행 차로")
LINK_VIEW = RoadView("sample-link-main", "판교 방면", "본선", "진행 차로")
EAST_CAMERA = Camera("sample-east-01", "예시 동부 진입로", EAST_VIEW)
LINK_CAMERA = Camera("sample-link-01", "예시 수원 연결도로", LINK_VIEW)

BINDINGS = (
    RoadBinding("kakao", "RECOMMEND", "예시 동부 진입로", (127.0175, 37.2875), (127.035, 37.297), EAST_VIEW),
    RoadBinding("naver", "traoptimal", "예시 수원 연결도로", (127.0100, 37.2860), (127.0485, 37.3120), LINK_VIEW),
)
CAMERAS = (EAST_CAMERA, LINK_CAMERA)
VIDEO_SCENES = {EAST_CAMERA.id: "passing", LINK_CAMERA.id: "queued"}


@dataclass(frozen=True)
class DisplayRoute:
    candidate: Candidate
    match: CameraMatch | None
    views: frozenset[RoadView]


def observed_time(timestamp: float, *, include_date: bool = False) -> str:
    pattern = "%Y-%m-%d %H:%M:%S KST" if include_date else "%H:%M:%S KST"
    return datetime.fromtimestamp(timestamp, KST).strftime(pattern)


def capture(camera: Camera) -> Observation:
    frames = synthetic_frames(VIDEO_SCENES[camera.id], SAMPLE_NOW - 1)
    return inspect_frames(frames, SYNTHETIC_SCENE, SAMPLE_NOW)


def format_cctv(display: DisplayRoute, evidence: Mapping[str, Outcome], shared: bool) -> str:
    if display.match is None:
        return "CCTV · 일치하는 CCTV 없음 · 지도 정보 기준"
    camera = display.match.camera
    outcome = evidence.get(camera.id)
    if outcome is None or outcome.status == "pending":
        return "CCTV · 확인 중"
    if outcome.status == "timeout":
        return "CCTV · 확인 시간 초과 · 지도 정보 기준"
    if outcome.status != "ok" or not isinstance(outcome.value, Observation):
        return "CCTV · 영상 수신 또는 판독 실패 · 지도 정보 기준"

    observed = outcome.value
    if observed.status != "observed" or observed.captured_at is None:
        reason = VIDEO_FAILURES.get(observed.status) or VIDEO_FAILURES.get(observed.reason, "영상 판독 못함")
        return f"CCTV · {reason} · 지도 정보 기준"

    findings = []
    if observed.reason == "few_vehicles":
        findings.append("차량 부족")
    if observed.passing is True:
        findings.append("차량 통과 관측")
    if observed.congested is True:
        findings.append("지속 정체 관측")
    if observed.passing is False:
        findings.append("관측 창에서 통과 미확인")
    if observed.congested is False:
        findings.append("확인한 지점에 지속 정체 신호 없음")
    detail = " · ".join(findings or ["교통 흐름 판독 보류"])
    if shared:
        detail += " · 후보들의 공통 구간"
    if len(display.match.members) < len(display.candidate.members):
        matched_providers = dict.fromkeys(PROVIDER_NAMES[member.provider] for member in display.match.members)
        detail += f" · {', '.join(matched_providers)}의 경로에서 일치한 구간"
    return f"CCTV · {camera.name} {camera.view.direction} · {observed_time(observed.captured_at)} · {detail}"


def format_provider(job: str, outcome: Outcome) -> str:
    provider, _, option_id = job.partition(":")
    label = PROVIDER_NAMES[provider]
    if option_id:
        label += f" {OPTION_NAMES[option_id]}"
    if outcome.status != "ok" or not isinstance(outcome.value, ProviderResult):
        return f"{label} {STATUS_NAMES.get(outcome.status, '조회 실패')}"
    result = outcome.value
    status = STATUS_NAMES.get(result.status, result.status)
    missing = [
        f"{OPTION_NAMES.get(option.option, option.option)} {STATUS_NAMES.get(option.status, option.status)}"
        for option in result.options if option.status != "ok" and option.option != option_id
    ]
    if missing:
        status += "(" + ", ".join(missing) + ")"
    return f"{label} {status}"


def known_closures(evidence: Mapping[str, Outcome]) -> frozenset[RoadView] | None:
    closures = evidence.get("incidents")
    if closures is None or closures.status != "ok" or not isinstance(closures.value, frozenset):
        return None
    return closures.value


def road_observation(display: DisplayRoute, evidence: Mapping[str, Outcome]) -> Observation | None:
    if display.match is None:
        return None
    outcome = evidence.get(display.match.camera.id)
    if outcome is not None and outcome.status == "ok" and isinstance(outcome.value, Observation):
        if outcome.value.status == "observed" and outcome.value.captured_at is not None:
            return outcome.value
    return None


def _per_candidate(evidence, job):
    result = evidence.get(job)
    return result.value if result and result.status == "ok" and isinstance(result.value, dict) else {}


SCREEN_JOB = "screen_only"


def _screen_detail(evidence, cid):
    from screen_facts import ScreenFacts
    outcome = evidence.get(SCREEN_JOB)
    if outcome is not None:
        if outcome.status == "pending":
            return "선택한 도로 주변 카메라 화면 확인 중"
        if outcome.status == "timeout":
            return "확인 시간 초과 · 화면 판독 결과 없음"
        receipt = _per_candidate(evidence, SCREEN_JOB).get(cid)
        if isinstance(receipt, ScreenFacts):
            return receipt.render()
        if isinstance(receipt, str):  # Fixed diagnostics from check_screen_camera, never raw OCR.
            return receipt
    return "화면 확인 실패 · 판독 결과 없음"


def _video_verdict(displays, ranked, observations, clear_ids, *, final, pending, live_route, verify_cctv, camera_id):
    """Map ranking orders checks. It cannot supply missing passage, queue or official evidence."""
    eligible = [d.candidate for d in displays if d.candidate.id not in ranked.blocked_ids]
    if not eligible:
        reason = "모든 후보에 통제 또는 통행 불가 보고" if displays else "현재 경로를 확인하지 못했어요."
        return None, f"추천 보류 · {reason}"
    if pending:
        return None, "확인 중 · 영상과 공식 통제 확인 전에는 경로를 제안하지 않습니다."
    eligible.sort(key=lambda c: c != ranked.selected)
    for c in eligible:
        obs = observations.get(c.id)
        if obs and obs.passing is True and obs.congested is False and c.id in clear_ids:
            if not final:
                return None, "확인 중 · 최종 답변 시점에 영상과 공식 보고의 유효성을 다시 확인합니다."
            return c, (f"영상 근거 제안: {c.id} 경로 · 관측 차로에서 차량이 지나갔고 지속 대기열은 관측되지 않았습니다. "
                       "경로 전체가 아닌 촬영 구간 기준입니다.")
    usable = {c.id for c in eligible}
    if any(cid in ranked.blocked_ids and obs.passing is True and obs.congested is False
           for cid, obs in observations.items()):
        reason = "차량 통과를 본 경로에는 통제 또는 통행 불가 보고가 있어 제외했습니다. 확인된 대안이 없습니다."
    elif live_route and not verify_cctv:
        reason = "영상 미조회 · 아래 지도 ETA는 참고값입니다."
    elif live_route and camera_id is None:
        reason = "해당 방향의 검수된 영상 확인 지점이 없습니다."
    elif any(cid in usable and o.passing is True and o.congested is False for cid, o in observations.items()):
        reason = "관측 차로의 통과와 대기열 부재는 확인했으나, 해당 후보의 공식 돌발·통제 확인 조건을 충족하지 못했습니다."
    elif any(cid in usable and o.congested is True for cid, o in observations.items()):
        reason = "관측 차로에 지속 정체가 있어 제안할 수 없습니다."
    else:
        reason = "최신 영상으로 차량 통과와 지속 대기열 부재를 함께 확인하지 못했습니다."
    return None, f"추천 보류 · {reason}"


def render_message(
    trip: Trip,
    routes: Mapping[str, Outcome],
    displays: tuple[DisplayRoute, ...],
    evidence: Mapping[str, Outcome],
    *,
    final: bool,
    live_route: bool = False,
    camera_id: str | None = None,
    verify_cctv: bool = False,
    inspect_screen: bool = False,
    screen_id: str | None = None,
) -> str:
    title = "최종 답변" if final else "첫 답변"
    heading = f"실시간 지도 경로 · {title}" if live_route else f"오프라인 합성 예시 · {title}"
    now = time.time()
    incidents = {cid: report.at_time(now) for cid, report in _per_candidate(evidence, "incidents").items()}
    video = _per_candidate(evidence, CAMERA_JOB)
    closures = known_closures(evidence) or frozenset()
    closed = {cid for cid, report in incidents.items() if report.closed}
    observations = {cid: obs for cid, obs in video.items() if live_route and cid == camera_id
                    and isinstance(obs, LaneObservation) and obs.is_current(now)}
    clear_ids = {cid for cid, report in incidents.items() if report.status == "ok_empty" and not report.closed}
    for display in displays:
        if display.views & closures:
            closed.add(display.candidate.id)
        if not live_route and display.match and len(display.match.members) == len(display.candidate.members):
            obs = road_observation(display, evidence)
            if obs:
                observations[display.candidate.id] = obs
            if known_closures(evidence) is not None and not display.views & closures:
                clear_ids.add(display.candidate.id)
    congested = {cid for cid, obs in observations.items() if obs.congested is True}
    decision = decide(tuple(d.candidate for d in displays), closed_ids=frozenset(closed),
                      congested_ids=frozenset(congested))
    proposal, headline = _video_verdict(
        displays, decision, observations, clear_ids,
        final=final,
        pending=not final and any(o.status == "pending" for o in evidence.values()),
        live_route=live_route, verify_cctv=verify_cctv, camera_id=camera_id,
    )
    if screen_id and not proposal:
        headline = ("확인 중 · 도로 주변 화면을 읽고 있습니다. 해당 차로의 통행 여부는 미확인입니다."
                    if not final and evidence.get(SCREEN_JOB) and evidence[SCREEN_JOB].status == "pending"
                    else "추천 보류 · 화면 판독과 해당 경로의 통과·정체 검증은 별개입니다.")
    lines = [f"[{heading}] {headline}", trip.title]
    if inspect_screen:
        if screen_id:
            lines.append(f"화면 판독 ({screen_id} 경로 주변) · {_screen_detail(evidence, screen_id)}")
        elif camera_id is not None:
            from screen_overlay import is_public_label
            observed = observations.get(camera_id)
            labels = tuple(x for x in (observed.overlay or ()) if is_public_label(x)) if observed else ()
            text = ", ".join(labels) or ("확인 중" if not final and CAMERA_JOB in evidence
                                        and evidence[CAMERA_JOB].status == "pending" else "미확인")
            lines.append(f"화면 판독 ({camera_id} 경로 검수 차로) · 화면 표시 글자: {text} · 방향·촬영 시각의 근거 아님")
        elif camera_id is None:
            lines.append("화면 판독 · 미조회 · 검사할 후보 도로를 특정하지 못했습니다.")
    if proposal:
        lines.append(f"제안 경로 · {proposal.id} · {proposal.label}")
    details = decision.visible
    inspected = proposal.id if proposal else camera_id or screen_id
    if inspected and inspected not in {c.id for c in details}:
        target = next((d.candidate for d in displays if d.candidate.id == inspected), None)
        if target is not None:
            details = (*details[:2], target)
    lines.append("공급자 · " + " / ".join(format_provider(provider, outcome) for provider, outcome in routes.items()))
    if displays:
        lines.append(f"전체 {len(displays)}개 검토 · {len(details)}개 표시")
    visible = {candidate.id for candidate in details}
    hidden_vetoes = [d.candidate.id for d in displays if d.candidate.id not in visible
                     and d.candidate.id in decision.blocked_ids]
    for cid in hidden_vetoes:
        reason = "공식 전면통제 보고" if cid in closed else "지도 통행 불가 보고"
        lines.append(f"추천 제외 · {cid} · {reason}")
    camera_uses = Counter(display.match.camera.id for display in displays if display.match is not None)
    for display in displays:
        candidate = display.candidate
        if candidate.id not in visible:
            continue
        lines.append(f"{candidate.id} 경로 · {candidate.label}")
        for member in candidate.members:
            label = f"{PROVIDER_NAMES[member.provider]} {OPTION_NAMES.get(member.option, member.option)}"
            received = observed_time(member.received_at, include_date=live_route)
            lines.append(f"  {route_line(label, member.route)} · {received} 조회")
            lines.append(f"  {traffic_line(label, member.route)}")
        if live_route:
            if candidate.id == screen_id:
                cctv = "화면 판독과 별도 · 차로 방향·촬영 시각 미검증 · 차량 통과·정체 미판정"
            elif not verify_cctv:
                cctv = "미조회"
            elif camera_id is None:
                cctv = "미조회 · 확인할 검수 차로 없음 · 차량 통과·정체 미판정"
            else:
                cctv = "미조회 · 우선 확인 대상 아님 · 차량 통과·정체 미판정"
            camera_check = evidence.get(CAMERA_JOB)
            if camera_check is not None and candidate.id == camera_id:
                if camera_check.status == "pending":
                    detail = "선택한 차로 확인 중"
                elif camera_check.status == "timeout":
                    detail = "확인 시간 초과"
                elif camera_check.status == "ok" and isinstance(camera_check.value, dict):
                    detail = camera_check.value.get(candidate.id, "카메라 확인 실패")
                else:
                    detail = "카메라 확인 실패"
                cctv = detail.render(now) if isinstance(detail, LaneObservation) else f"{detail} · 차량 통과·정체 미판정"
            lines.append(f"  CCTV · {cctv} / 공식 통제 · {_incident_detail(evidence, incidents, candidate.id)}")
            if candidate.id in decision.map_blocked_ids:
                lines.append("  지도 통행 정보 · 통행 불가 보고 · 추천 제외")
            continue
        shared = display.match is not None and camera_uses[display.match.camera.id] > 1
        lines.append(f"  {format_cctv(display, evidence, shared)}")
        if known_closures(evidence) is None:
            lines.append("  공식 통제 · 확인 못함" if final else "  공식 통제 · 확인 중")
        elif display.views & closures:
            lines.append("  공식 통제 · 이 경로 진행 방향 전면통제 보고")
        elif candidate.id in decision.blocked_ids:
            lines.append("  지도 통행 정보 · 통행 불가 보고")
        else:
            lines.append("  공식 통제 · 합성 조회 범위에 전면통제 보고 없음")

    if not displays:
        message = "현재 경로를 확인하지 못했어요."
        lines.append(message + " CCTV · 미조회 / 공식 통제 · 미조회" if live_route else message)
    return "\n".join(lines)


def _incident_detail(evidence, incidents, cid):
    outcome = evidence.get("incidents")
    if outcome is None:
        from route_incidents import NO_PLAN_DETAIL
        return NO_PLAN_DETAIL
    if outcome.status != "ok":
        return {"pending": "확인 중", "timeout": "확인 시간 초과"}.get(outcome.status, "조회 실패")
    return incidents[cid].detail if cid in incidents else "미확인 · 검수 범위 밖"


async def load_route(provider: str, trip: Trip) -> ProviderResult:
    path = FIXTURES / f"{FILE_PREFIXES[provider]}{trip.key}.json"
    text = await asyncio.to_thread(path.read_text, encoding="utf-8")
    result = normalize_provider(provider, json.loads(text), received_at=SAMPLE_NOW)
    compatible = tuple(
        member for member in result.routes
        if not member.path or endpoints_match(member.path, trip)
    )
    if compatible == result.routes:
        return result
    rejected_options = {member.option for member in result.routes} - {member.option for member in compatible}
    options = tuple(
        replace(option, status="invalid_response") if option.option in rejected_options else option
        for option in result.options
    )
    return replace(result, status="partial" if compatible else "invalid_response", routes=compatible, options=options)


def endpoints_match(path: tuple[tuple[float, float], ...], trip: Trip) -> bool:
    return all(
        abs(value - expected) <= 0.0001
        for point, place in ((path[0], trip.origin), (path[-1], trip.destination))
        for value, expected in zip(point, place.position)
    )


async def demo(
    trip: Trip, *, closures: frozenset[RoadView] = frozenset(), live_route: bool = False,
    verify_cctv: bool = False, inspect_screen: bool = False, on_message: Callable[[str], None] | None = None,
    environ: Mapping[str, str] | None = None, transport: Transport | None = None,
    reply: Callable[[str, str | None], Awaitable[str]] | None = None,
) -> tuple[str, ...]:
    if (verify_cctv or inspect_screen) and not live_route:
        raise ValueError("화면 확인·차로 검사는 --live-route와 함께 사용해야 합니다.")

    displays = ()
    camera_id = None
    screen_id = None
    messages = []

    def publish(text: str) -> None:
        messages.append(text)
        if on_message is not None:
            on_message(text)

    async def send(text: str) -> str:
        message_id = await reply(text, None) if reply is not None else "console-message-1"
        publish(text)
        return message_id

    async def finalize(message_id: str, text: str) -> None:
        if reply is not None:
            await reply(text, message_id)
        elif message_id != "console-message-1":
            raise ValueError("잘못된 콘솔 메시지 ID")
        publish(text)

    async def official_events() -> frozenset[RoadView]:
        return closures

    async def inspect(camera: Camera) -> Observation:
        return await asyncio.to_thread(capture, camera)

    def plan_evidence(routes: Mapping[str, Outcome]):
        nonlocal displays, camera_id, screen_id
        usable = [value.value for value in routes.values() if value.status == "ok" and isinstance(value.value, ProviderResult)]
        candidates = group_candidates(usable)
        if live_route:
            displays = tuple(DisplayRoute(candidate, None, frozenset()) for candidate in candidates)
            jobs = {}
            if not candidates:
                return jobs
            from route_incidents import plan_incidents, fetch_incidents
            plan = plan_incidents(candidates)
            if plan is not None:
                jobs["incidents"] = lambda: asyncio.to_thread(fetch_incidents, plan)
            if verify_cctv or inspect_screen:
                initial = decide(candidates)
                if initial.selected is not None:
                    ordered = (initial.selected, *(c for c in candidates if c.id != initial.selected.id))
                    if verify_cctv:
                        from route_camera import plan_decision_camera, check_decision_camera
                        incident_covered = frozenset(cid for cid, links in plan.candidates if links) if plan else frozenset()
                        planned = plan_decision_camera(ordered, blocked_ids=initial.blocked_ids,
                                                       incident_covered=incident_covered)
                        if planned:
                            target, = planned
                            camera_id = target.id
                            if inspect_screen:
                                jobs[CAMERA_JOB] = lambda: asyncio.to_thread(check_decision_camera, target, inspect_overlay=True)
                            else:
                                jobs[CAMERA_JOB] = lambda: asyncio.to_thread(check_decision_camera, target)
                    if inspect_screen and camera_id is None:
                        from route_camera import plan_screen_camera, check_screen_camera
                        screens = plan_screen_camera(ordered, blocked_ids=initial.blocked_ids)
                        if screens:
                            screen_target, = screens
                            screen_id = screen_target.id
                            jobs[SCREEN_JOB] = lambda: asyncio.to_thread(check_screen_camera, screen_target)
            return jobs
        displays = tuple(
            DisplayRoute(
                candidate,
                match_camera(candidate, BINDINGS, CAMERAS),
                frozenset(view for member in candidate.members for view in verified_views(member, BINDINGS)),
            )
            for candidate in candidates
        )
        if not displays:
            return {}
        jobs = {"incidents": official_events}
        for display in displays:
            if display.match is not None:
                camera = display.match.camera
                jobs[camera.id] = lambda camera=camera: inspect(camera)
        return jobs

    if live_route:
        route_jobs = make_live_jobs(trip, environ=environ, transport=transport)
    else:
        route_jobs = {provider: lambda provider=provider: load_route(provider, trip) for provider in PROVIDER_NAMES}

    def render(routes, evidence, *, final=False):
        return render_message(trip, routes, displays, evidence, final=final, live_route=live_route,
                              camera_id=camera_id, verify_cctv=verify_cctv,
                              inspect_screen=inspect_screen, screen_id=screen_id)

    await run_brief(
        route_jobs=route_jobs,
        plan_evidence=plan_evidence,
        render_initial=render,
        render_final=lambda routes, evidence: render(routes, evidence, final=True),
        send=send,
        finalize=finalize,
    )
    return tuple(messages)


def main() -> int:
    parser = argparse.ArgumentParser(description="출발 전 교통 판단 (기본: 오프라인 합성 예시)", allow_abbrev=False)
    parser.add_argument("--live-route", action="store_true", help="키가 설정된 공급자의 실제 길찾기 API 조회")
    parser.add_argument("--verify-cctv", action="store_true",
                        help="판단에 영향을 줄 수 있는 검수 분기 차로 최대 한 곳 자동 확인")
    parser.add_argument("--inspect-screen", action="store_true",
                        help="도로 주변 CCTV 한 곳의 전체 화면 판독 · 미검수 결과는 경로 추천에 쓰지 않음")
    parser.add_argument("--origin-choice", metavar="선택코드", help="이름이 같은 장소 중 출발지 선택")
    parser.add_argument("--destination-choice", metavar="선택코드", help="이름이 같은 장소 중 목적지 선택")
    parser.add_argument("--place-source", choices=("local", "tmap", "kakao"),
                        help="실시간 장소 검색: 프로젝트 지명 색인(기본), 티맵 주소·장소 검색 또는 카카오 로컬")
    parser.add_argument("--via", action="append", default=[], metavar="지점", help="실시간 경유지 (순서대로 최대 5개)")
    parser.add_argument("--via-choice", action="append", default=[], metavar="번호:선택코드",
                        help="이름이 같은 경유지 선택 (예: 첫 번째 경유지는 1:선택코드)")
    parser.add_argument("trip", nargs="?", default="수원역 → 판교역", help="출발지 → 목적지")
    args = parser.parse_args()
    separator = ""

    def show(text: str) -> None:
        nonlocal separator
        print(separator + text, flush=True)
        separator = "\n"

    try:
        if args.live_route:
            via_choices = {}
            for item in args.via_choice:
                choice = re.fullmatch(r"([1-5]):([0-9a-f]{16})", item)
                if not choice or int(choice[1]) in via_choices:
                    parser.error("--via-choice에는 경유지별로 표시된 번호:선택코드를 한 번씩 입력하세요.")
                via_choices[int(choice[1])] = choice[2]
            trip = resolve_live_trip(args.trip, origin_choice=args.origin_choice,
                                     destination_choice=args.destination_choice, via=args.via,
                                     via_choices=via_choices, place_source=args.place_source or "local")
        elif (args.via or args.via_choice or args.origin_choice or args.destination_choice or args.verify_cctv
              or args.inspect_screen or args.place_source):
            parser.error("장소 선택·경유지·카메라 검사는 --live-route에서만 사용할 수 있습니다.")
        else:
            trip = parse_trip(args.trip)
        asyncio.run(demo(trip, live_route=args.live_route, verify_cctv=args.verify_cctv,
                         inspect_screen=args.inspect_screen, on_message=show))
    except ValueError as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
