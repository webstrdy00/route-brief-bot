import asyncio
import json
import re
import threading
import unittest
from dataclasses import replace
from functools import partial
from unittest.mock import Mock, patch, sentinel

import brief_demo
from brief_schedule import run_brief
from camera_plan import RoadBinding, match_camera
from cctv_frames import SYNTHETIC_SCENE, inspect_frames, synthetic_frames
from live_routes import make_live_jobs
from lane_observation import LaneObservation
from offline_trip import parse_trip
from route_candidates import Candidate, normalize_provider
from route_incidents import IncidentPlan, IncidentResult
from traffic_routes import TrafficState


def candidate_block(message, letter):
    lines = message.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"{letter} 경로 ·"))
    lines = lines[start:]
    end = next((index for index, line in enumerate(lines[1:], 1) if not line.startswith("  ")), len(lines))
    return "\n".join(lines[:end])


def displayed_ids(message):
    return re.findall(r"^([A-Z]+) 경로 ·", message, re.MULTILINE)


def assert_no_proposal(test, message, *, pending=False):
    headline = message.lstrip("\n").splitlines()[0]
    test.assertIn("확인 중" if pending else "추천 보류", headline)
    test.assertNotRegex(headline, r"(?:추천|제안|대안 후보): [A-Z]+ 경로")
    test.assertNotRegex(message, r"(?m)^(?:선택 후보|제안 경로) · [A-Z]+ ·")


def plan_camera_a(candidates, *, blocked_ids, incident_covered):
    return (next(c for c in candidates if c.id == "A"),)


def kakao_jobs(trip, *, durations=(1200, 900), **kwargs):
    async def kakao():
        routes = [{"result_code": 0, "summary": {"duration": duration, "distance": 20000}}
                  for duration in durations]
        return normalize_provider("kakao", {"routes": routes}, received_at=1704067200.0)

    return {"kakao": kakao}


class OfflineBriefTests(unittest.IsolatedAsyncioTestCase):
    async def test_default_mode_ignores_configured_credentials(self):
        transport = Mock(side_effect=AssertionError("offline network call"))
        _, final = await brief_demo.demo(
            parse_trip("서울시청 → 여의도공원"), environ={"KAKAO_REST_API_KEY": "test"}, transport=transport,
        )
        transport.assert_not_called()
        self.assertIn("오프라인 합성 예시", final)

    async def test_actual_synthetic_frames_are_linked_to_the_right_route(self):
        printed = threading.Event()
        real_capture = brief_demo.capture

        def capture(camera):
            self.assertTrue(printed.wait(timeout=3))
            return real_capture(camera)

        with (
            patch("route_camera.check_route_cameras") as diagnostic,
            patch("route_camera.plan_decision_camera") as planner,
            patch("route_camera.check_decision_camera") as probe,
            patch("route_incidents.plan_incidents") as incidents,
            patch("brief_demo.capture", side_effect=capture),
        ):
            first, final = await brief_demo.demo(
                parse_trip("수원역에서 판교역까지 지금 막혀?"), on_message=lambda _: printed.set(),
            )
        for mock in (diagnostic, planner, probe, incidents):
            mock.assert_not_called()
        self.assertTrue(first.startswith("[오프라인 합성 예시 · 첫 답변] "))
        assert_no_proposal(self, first, pending=True)
        self.assertRegex(final.splitlines()[0], r"^\[오프라인 합성 예시 · 최종 답변\] 영상 근거 제안: A 경로")
        for message in (first, final):
            self.assertCountEqual(displayed_ids(message), ["A", "B", "D"])
            self.assertIn("전체 6개 검토 · 3개 표시", message)
            self.assertNotRegex(message, r"(?:추천|제안|대안 후보): D 경로")
        self.assertIn("CCTV · 확인 중", candidate_block(first, "A"))
        self.assertIn("차량 통과 관측", candidate_block(final, "A"))
        self.assertIn("지속 정체 관측", candidate_block(final, "B"))
        self.assertIn("일치하는 CCTV 없음", candidate_block(final, "D"))
        self.assertNotIn("지속 정체 관측", candidate_block(final, "A"))
        self.assertIn("카카오 조회 성공 / 네이버 조회 성공 / 티맵 조회 성공", final)

    async def test_exact_official_closure_takes_priority_over_moving_vehicles(self):
        _, final = await brief_demo.demo(parse_trip("수원역 → 판교역"), closures=frozenset({brief_demo.EAST_VIEW}))
        self.assertIn("차량 통과 관측", candidate_block(final, "A"))
        self.assertIn("전면통제 보고", candidate_block(final, "A"))
        self.assertNotIn("이 경로 진행 방향 전면통제", candidate_block(final, "B"))
        assert_no_proposal(self, final)

    async def test_one_provider_failure_keeps_other_candidates(self):
        real_load = brief_demo.load_route

        async def load(provider, trip):
            if provider == "naver":
                raise OSError("example-secret")
            return await real_load(provider, trip)

        with patch("brief_demo.load_route", side_effect=load):
            _, final = await brief_demo.demo(parse_trip("수원역 → 판교역"))
        self.assertIn("네이버 조회 실패", final)
        self.assertIn("티맵 조회 성공", final)
        self.assertIn("카카오 조회 성공", final)
        self.assertNotIn("example-secret", final)

    async def test_map_impassable_veto_precedes_favorable_footage(self):
        original_load = brief_demo.load_route

        async def load(provider, trip):
            result = await original_load(provider, trip)
            if provider != "kakao":
                return result
            baseline, *others = result.routes
            first, *rest = baseline.route.segments
            route = replace(baseline.route, segments=(replace(first, state=TrafficState.IMPASSABLE), *rest))
            return replace(result, routes=(replace(baseline, route=route), *others))

        with patch("brief_demo.load_route", side_effect=load):
            _, final = await brief_demo.demo(parse_trip("수원역 → 판교역"))
        block = candidate_block(final, "A")
        self.assertIn("차량 통과 관측", block)
        self.assertIn("통행 불가 보고", block)
        assert_no_proposal(self, final)

    async def test_expired_frames_never_appear_as_passage(self):
        def capture(camera):
            frames = synthetic_frames("passing", brief_demo.SAMPLE_NOW - 121)
            return inspect_frames(frames, SYNTHETIC_SCENE, brief_demo.SAMPLE_NOW)

        with patch("brief_demo.capture", side_effect=capture):
            _, final = await brief_demo.demo(parse_trip("수원역 → 판교역"))
        self.assertIn("오래된 영상", candidate_block(final, "A"))
        self.assertNotIn("차량 통과 관측", final)
        assert_no_proposal(self, final)

    async def test_verified_common_camera_is_read_once_for_two_distinct_routes(self):
        trip = parse_trip("수원역 → 판교역")
        original_load = brief_demo.load_route
        shared_segments = (await original_load("kakao", trip)).routes[0].route.segments[:2]
        kakao_binding = brief_demo.BINDINGS[0]
        naver_binding = RoadBinding(
            "naver", "traoptimal", kakao_binding.segment_name, kakao_binding.entrance,
            kakao_binding.exit, kakao_binding.view,
        )

        async def load(provider, requested_trip):
            result = await original_load(provider, requested_trip)
            if provider != "naver":
                return result
            first, *others = result.routes
            exit_segment = replace(
                first.route.segments[-1], name="예시 다른 분기",
                vertices=(kakao_binding.exit, (127.0801, 37.3333), requested_trip.destination.position),
            )
            route = replace(first.route, segments=(*shared_segments, exit_segment))
            return replace(result, routes=(replace(first, route=route), *others))

        with (
            patch("brief_demo.load_route", side_effect=load),
            patch("brief_demo.BINDINGS", (kakao_binding, naver_binding)),
            patch("brief_demo.capture", wraps=brief_demo.capture) as capture,
        ):
            _, final = await brief_demo.demo(trip)
        capture.assert_called_once_with(brief_demo.EAST_CAMERA)
        self.assertIn("공통 구간", candidate_block(final, "A"))
        self.assertIn("공통 구간", candidate_block(final, "B"))
        unchecked, = set(displayed_ids(final)) - {"A", "B"}
        self.assertIn("일치하는 CCTV 없음", candidate_block(final, unchecked))

    async def test_reverse_overpass_and_parallel_camera_are_excluded(self):
        trip = parse_trip("수원역 → 판교역")
        member = (await brief_demo.load_route("kakao", trip)).routes[0]
        original = Candidate("A", (member,))
        camera = brief_demo.EAST_CAMERA
        self.assertIsNotNone(match_camera(original, brief_demo.BINDINGS, (camera,)))

        for distinct in ({"direction": "수원 방면"}, {"level": "고가"}, {"road_id": "parallel-road"}, {"lane": "램프"}):
            with self.subTest(distinct=distinct):
                mismatched = replace(camera, view=replace(camera.view, **distinct))
                self.assertIsNone(match_camera(original, brief_demo.BINDINGS, (mismatched,)))

        reversed_route = replace(member.route, segments=tuple(
            replace(segment, vertices=segment.vertices[::-1]) for segment in reversed(member.route.segments)
        ))
        opposite = Candidate("B", (replace(member, route=reversed_route),))
        self.assertIsNone(match_camera(opposite, brief_demo.BINDINGS, (camera,)))

    def test_input_requires_both_places_and_resolves_known_aliases(self):
        self.assertEqual(parse_trip("서울특별시청 -> 여의도공원").title, "서울시청 → 여의도공원")
        with self.assertRaisesRegex(ValueError, "출발지와 목적지"):
            parse_trip("판교역 갈까?")
        with self.assertRaisesRegex(ValueError, "어느 시청"):
            parse_trip("시청 → 여의도공원")


class LiveBriefTests(unittest.IsolatedAsyncioTestCase):
    now = 1021.
    sample = LaneObservation("시험 카메라", "동향 1차로", 1000., 1020., .5, 3000., True, False)
    empty = IncidentResult("ok_empty", "ITS 확인 링크 내 일치 돌발 없음(경로 전체 아님)", False, 1020., 1080.)

    def setUp(self):
        plan = patch("route_incidents.plan_incidents", return_value=None)
        fetch = patch("route_incidents.fetch_incidents", side_effect=AssertionError("unplanned incident lookup"))
        diagnostic = patch("route_camera.check_route_cameras", side_effect=AssertionError("diagnostic lookup"))
        self.plan_incidents = plan.start()
        self.fetch_incidents = fetch.start()
        self.diagnostic = diagnostic.start()
        self.addCleanup(plan.stop)
        self.addCleanup(fetch.stop)
        self.addCleanup(diagnostic.stop)
        self.addCleanup(self.diagnostic.assert_not_called)

    async def render_live_evidence(self, video, reports, *, target="A", make_jobs=kakao_jobs):
        def plan(candidates, *, blocked_ids, incident_covered):
            self.assertEqual(incident_covered, set(reports or {}))
            return (next(c for c in candidates if c.id == target),)

        self.plan_incidents.return_value = (
            IncidentPlan(tuple((cid, (sentinel.link,)) for cid in reports), (0, 1, 0, 1))
            if reports is not None else None)
        self.fetch_incidents.side_effect = None
        self.fetch_incidents.return_value = reports
        with (patch("brief_demo.make_live_jobs", make_jobs),
              patch("brief_demo.time.time", return_value=self.now),
              patch("route_camera.plan_decision_camera", side_effect=plan),
              patch("route_camera.check_decision_camera", return_value=video)):
            _, final = await brief_demo.demo(parse_trip("수원역 → 판교역"), live_route=True, verify_cctv=True)
        return final

    async def test_single_route_needs_both_passage_and_negative_queue_reading(self):
        for passing in (True, False, None):
            for congested in (True, False, None):
                with self.subTest(passing=passing, congested=congested):
                    sample = replace(self.sample, passing=passing, congested=congested)
                    final = await self.render_live_evidence(
                        {"A": sample}, {"A": self.empty}, make_jobs=partial(kakao_jobs, durations=(1200,)),
                    )
                    self.assertEqual(displayed_ids(final), ["A"])
                    block = candidate_block(final, "A")
                    self.assertIn(sample.render(self.now), block)
                    self.assertIn(self.empty.detail, block)
                    if passing is True and congested is False:
                        self.assertTrue(final.startswith("[실시간 지도 경로 · 최종 답변] 영상 근거 제안: A 경로"))
                    else:
                        assert_no_proposal(self, final)

    async def test_fast_receipts_are_not_proposals_until_final_freshness_check(self):
        trip = parse_trip("수원역 → 판교역")
        provider = await brief_demo.load_route("kakao", trip)
        candidate = Candidate("A", (provider.routes[0],))
        displays = (brief_demo.DisplayRoute(candidate, None, frozenset()),)
        evidence = {"incidents": brief_demo.Outcome("ok", {"A": self.empty}),
                    brief_demo.CAMERA_JOB: brief_demo.Outcome("ok", {"A": self.sample})}
        with patch("brief_demo.time.time", side_effect=(self.now, self.now, self.empty.valid_until)):
            results = [brief_demo.render_message(trip, {}, displays, evidence, final=f, live_route=True,
                                                verify_cctv=True, camera_id="A") for f in (False, True, True)]
        assert_no_proposal(self, results[0], pending=True)
        self.assertIn("영상 근거 제안: A 경로", results[1].splitlines()[0])
        assert_no_proposal(self, results[2])

    async def test_favorable_video_still_needs_current_scoped_official_check_on_same_candidate(self):
        reports = (
            None,  # No configured official query.
            {"B": self.empty},  # Other route only.
            {"A": replace(self.empty, valid_until=self.now)},
            {"A": replace(self.empty, received_at=None, valid_until=None)},
            {"A": IncidentResult("timeout", "ITS 조회 시간 초과")},
            {"A": IncidentResult("unconfirmed", "검증 방향 링크 영향 미확인")},
            {"A": IncidentResult("partial", "일부 차로 통제 보고", False, 1020., 1080.)},
            {"A": IncidentResult("reported", "돌발 보고", False, 1020., 1080.)},
            {"A": IncidentResult("closed", "진행 방향 전면통제 보고", True, 1020., 1080.)},
        )
        for report in reports:
            with self.subTest(report=report):
                final = await self.render_live_evidence({"A": self.sample}, report)
                assert_no_proposal(self, final)
                block = candidate_block(final, "A")
                self.assertIn("차량 통과 관측", block)
                self.assertIn("관측 창에서 지속 정체 신호 없음", block)
                self.assertNotIn("시험 카메라", candidate_block(final, "B"))
                if report and "A" in report:
                    self.assertIn(report["A"].at_time(self.now).detail, block)

    async def test_unselected_or_stale_positive_result_never_qualifies_with_normal_official_check(self):
        for video in ({"B": self.sample}, {"A": replace(self.sample, first=800., last=900.)}):
            with self.subTest(video=video):
                final = await self.render_live_evidence(video, {"A": self.empty, "B": self.empty})
                assert_no_proposal(self, final)
                self.assertNotIn("차량 통과 관측", final)

    async def test_verified_alternative_can_be_promoted_from_outside_three_rows_without_renumbering(self):
        def fixture_jobs(trip, **kwargs):
            return {p: partial(brief_demo.load_route, p, trip) for p in ("kakao", "naver", "tmap")}

        final = await self.render_live_evidence({"E": self.sample}, {"E": self.empty}, target="E", make_jobs=fixture_jobs)
        self.assertTrue(final.startswith("[실시간 지도 경로 · 최종 답변] 영상 근거 제안: E 경로"))
        self.assertIn("전체 6개 검토 · 3개 표시", final)
        ids = displayed_ids(final)
        self.assertEqual(len(ids), 3)
        self.assertEqual(len(set(ids)), 3)
        self.assertIn("티맵 최소시간 약 38분", candidate_block(final, "E"))
        for cid in ids:
            self.assertEqual("시험 카메라" in candidate_block(final, cid), cid == "E")

    async def test_reviewed_observation_only_appears_on_its_candidate_and_rechecks_age(self):
        sample = LaneObservation("시험 카메라", "동향 1차로", 1000., 1020., .5, 3000., True, True)
        for now, expected in ((1140., False), (1139.5, True)):
            printed = threading.Event()

            def probe(candidate):
                self.assertTrue(printed.wait(timeout=3))
                return {candidate.id: sample}

            with (self.subTest(now=now), patch("brief_demo.time.time", return_value=now),
                  patch("brief_demo.make_live_jobs", kakao_jobs),
                  patch("route_camera.plan_decision_camera", side_effect=plan_camera_a) as planner,
                  patch("route_camera.check_decision_camera", side_effect=probe) as check):
                first, final = await brief_demo.demo(
                    parse_trip("서울시청 → 여의도공원"), live_route=True, verify_cctv=True,
                    on_message=lambda _: printed.set(),
                )
                planner.assert_called_once()
                ordered, = planner.call_args.args
                self.assertEqual([c.id for c in ordered], ["A", "B"])
                self.assertEqual(planner.call_args.kwargs, {"blocked_ids": frozenset(), "incident_covered": frozenset()})
                check.assert_called_once_with(ordered[0])
                assert_no_proposal(self, first, pending=True)
                self.assertNotIn("차량 통과 관측", first)
                assert_no_proposal(self, final)
                self.assertEqual("차량 통과 관측" in candidate_block(final, "A"), expected)
                self.assertEqual("지속 서행·정체 관측" in candidate_block(final, "A"), expected)
                self.assertEqual("검수 유효기간 확인 실패" in candidate_block(final, "A"), not expected)
                self.assertNotIn("차량 통과 관측", candidate_block(final, "B"))
                self.assertNotIn("시험 카메라", candidate_block(final, "B"))
                self.assertIn("CCTV · 미조회", candidate_block(final, "B"))
                self.assertIn("미판정", candidate_block(final, "B"))
                self.assertIn("공식 통제 · 미조회", candidate_block(final, "A"))

    async def test_live_results_use_only_this_requests_sources_times_and_evidence(self):
        trip = parse_trip("수원역 → 판교역")
        keys = {"KAKAO_REST_API_KEY": "test", "TMAP_APP_KEY": "test"}
        receipt = 1704067200.0   # 2024-01-01 09:00 KST

        def transport(request, timeout):
            if request.get_method() == "GET":
                routes = [{"result_code": 0, "summary": {"duration": 1260, "distance": 20100, "fare": {"toll": 500}}}]
                return 200, json.dumps({"routes": routes}).encode()
            if json.loads(request.data)["searchOption"] == 0:
                return 429, b""
            feature = {"type": "Feature", "properties": {"totalTime": 900, "totalDistance": 19500, "totalFare": 800}}
            return 200, json.dumps({"type": "FeatureCollection", "features": [feature]}).encode()

        with (
            patch("brief_demo.make_live_jobs", side_effect=lambda *a, **kw: make_live_jobs(*a, now=lambda: receipt, **kw)),
            patch("brief_demo.load_route") as fixtures,
            patch("brief_demo.match_camera") as cameras,
            patch("brief_demo.capture") as capture,
            patch("route_camera.plan_decision_camera") as planner,
            patch("route_camera.check_decision_camera") as probe,
        ):
            message, = await brief_demo.demo(trip, live_route=True, environ=keys, transport=transport,
                                              closures=frozenset({brief_demo.EAST_VIEW}))
        fixtures.assert_not_called()
        cameras.assert_not_called()
        capture.assert_not_called()
        planner.assert_not_called()
        probe.assert_not_called()
        self.plan_incidents.assert_called_once()
        self.fetch_incidents.assert_not_called()
        self.assertTrue(message.startswith("[실시간 지도 경로 · 첫 답변] "))
        assert_no_proposal(self, message)
        self.assertIn("네이버 설정 없음", message)
        self.assertIn("티맵 추천 호출 한도", message)
        self.assertIn("카카오 추천 약 21분 · 20.1 km · 통행료 500원 · 2024-01-01 09:00:00 KST 조회", candidate_block(message, "A"))
        self.assertIn("티맵 최소시간 약 15분 · 19.5 km · 통행료 800원", candidate_block(message, "B"))
        for letter in "AB":
            self.assertIn("CCTV · 미조회 / 공식 통제 · 미조회", candidate_block(message, letter))
        for text in ("합성", "통제 보고", "차량 통과 관측", "08:31:05", "확인 중"):
            self.assertNotIn(text, message)

    async def test_no_keys_returns_statuses_without_falling_back(self):
        transport = Mock()
        message, = await brief_demo.demo(parse_trip("서울시청 → 여의도공원"), live_route=True, environ={}, transport=transport)
        transport.assert_not_called()
        self.assertIn("카카오 설정 없음", message)
        self.assertIn("추천 보류 · 현재 경로를 확인하지 못했어요", message.splitlines()[0])
        self.assertNotIn("A 경로", message)

    async def test_verify_cctv_rejects_offline_before_fetching_routes(self):
        with (
            patch("brief_demo.make_live_jobs") as routes,
            patch("brief_demo.load_route") as fixtures,
            patch("route_camera.plan_decision_camera") as planner,
            patch("route_camera.check_decision_camera") as probe,
        ):
            with self.assertRaisesRegex(ValueError, "--live-route"):
                await brief_demo.demo(parse_trip("수원역 → 판교역"), verify_cctv=True)
        routes.assert_not_called()
        fixtures.assert_not_called()
        planner.assert_not_called()
        probe.assert_not_called()

    async def test_verify_cctv_skips_request_without_usable_routes(self):
        with (patch("route_camera.plan_decision_camera") as planner,
              patch("route_camera.check_decision_camera") as probe):
            message, = await brief_demo.demo(parse_trip("수원역 → 판교역"), live_route=True, verify_cctv=True, environ={})
        planner.assert_not_called()
        probe.assert_not_called()
        self.plan_incidents.assert_not_called()
        self.fetch_incidents.assert_not_called()
        self.assertIn("현재 경로를 확인하지 못했어요", message)
        self.assertIn("CCTV · 미조회", message)
        self.assertNotIn("확인 중", message)

    async def test_fourth_candidate_keeps_its_id_when_first_three_are_impassable(self):
        async def load(provider, trip):
            result = await brief_demo.load_route(provider, trip)
            baseline, *alternatives = result.routes
            start, *rest = baseline.route.segments
            blocked = replace(baseline.route, segments=(replace(start, state=TrafficState.IMPASSABLE), *rest))
            return replace(result, routes=(replace(baseline, route=blocked), *alternatives))

        trip = parse_trip("서울시청 → 여의도공원")
        jobs = {provider: partial(load, provider, trip) for provider in ("kakao", "naver", "tmap")}
        with (
            patch("brief_demo.make_live_jobs", return_value=jobs),
            patch("route_camera.plan_decision_camera", return_value=()) as planner,
            patch("route_camera.check_decision_camera") as probe,
        ):
            message, = await brief_demo.demo(trip, live_route=True, verify_cctv=True)

        self.plan_incidents.assert_called_once()
        candidates, = self.plan_incidents.call_args.args
        self.assertEqual([c.id for c in candidates], list("ABCD"))
        a, b, c, d = candidates
        planner.assert_called_once_with((d, a, b, c), blocked_ids=frozenset("ABC"), incident_covered=frozenset())
        probe.assert_not_called()
        self.fetch_incidents.assert_not_called()
        assert_no_proposal(self, message)
        self.assertIn("전체 4개 검토 · 3개 표시", message)
        self.assertCountEqual(displayed_ids(message), ["A", "B", "D"])
        self.assertIn("티맵 최소시간 약 25분", candidate_block(message, "D"))
        self.assertIn("추천 제외 · C · 지도 통행 불가 보고", message)
        for letter in displayed_ids(message):
            block = candidate_block(message, letter)
            self.assertIn("CCTV · 미조회", block)
            self.assertIn("차량 통과·정체 미판정", block)
            self.assertIn("공식 통제 · 미조회", block)

    async def test_incident_only_request_checks_hidden_fourth_before_final_decision(self):
        trip = parse_trip("수원역 → 판교역")
        jobs = {p: partial(brief_demo.load_route, p, trip) for p in ("kakao", "naver", "tmap")}
        now = 12345.
        printed = threading.Event()

        def fetch(plan):
            self.assertTrue(printed.wait(timeout=3))
            return {"D": IncidentResult("closed", "ITS 진행 방향 전면통제 보고", True, now, now + 120)}

        self.plan_incidents.return_value = sentinel.plan
        self.fetch_incidents.side_effect = fetch
        with (patch("brief_demo.make_live_jobs", return_value=jobs),
              patch("brief_demo.time.time", return_value=now),
              patch("route_camera.plan_decision_camera") as planner, patch("route_camera.check_decision_camera") as probe):
            first, final = await brief_demo.demo(trip, live_route=True, on_message=lambda _: printed.set())
        self.plan_incidents.assert_called_once()
        candidates, = self.plan_incidents.call_args.args
        self.assertEqual([c.id for c in candidates], list("ABCDEF"))
        self.fetch_incidents.assert_called_once_with(sentinel.plan)
        planner.assert_not_called()
        probe.assert_not_called()
        assert_no_proposal(self, first, pending=True)
        self.assertIn("공식 통제 · 확인 중", candidate_block(first, "D"))
        assert_no_proposal(self, final)
        self.assertIn("추천 제외 · D · 공식 전면통제 보고", final)
        self.assertCountEqual(displayed_ids(final), ["A", "B", "C"])
        for cid in displayed_ids(final):
            block = candidate_block(final, cid)
            self.assertNotIn("전면통제 보고", block)
            self.assertIn("공식 통제 · 미확인", block)

    async def test_official_absence_or_timeout_is_not_clearance_or_a_veto(self):
        self.plan_incidents.return_value = sentinel.plan
        for report in (self.empty, IncidentResult("timeout", "ITS 돌발 조회 시간 초과")):
            with (self.subTest(status=report.status), patch("brief_demo.make_live_jobs", kakao_jobs),
                  patch("brief_demo.time.time", return_value=self.now)):
                self.fetch_incidents.side_effect = None
                self.fetch_incidents.return_value = {"A": report}
                _, final = await brief_demo.demo(parse_trip("수원역 → 판교역"), live_route=True)
                self.fetch_incidents.assert_called_with(sentinel.plan)
                assert_no_proposal(self, final)
                self.assertIn(f"공식 통제 · {report.detail}", candidate_block(final, "A"))
                self.assertNotIn(report.detail, candidate_block(final, "B"))
                self.assertIn("미확인 · 검수 범위 밖", candidate_block(final, "B"))
                for claim in ("통제 없음", "통행 가능", "전면통제 보고", "추천 제외"):
                    self.assertNotIn(claim, final)

    async def test_official_closure_expiring_at_final_delivery_is_not_used_in_headline(self):
        async def immediate(worker, plan):
            return worker(plan)

        clock = Mock(return_value=1000.)
        self.plan_incidents.return_value = sentinel.plan
        self.fetch_incidents.side_effect = None
        self.fetch_incidents.return_value = {"A": IncidentResult("closed", "검증 링크 전면통제", True, 999., 1001.)}

        def expire(_):
            clock.return_value = 1001.

        with (patch("brief_demo.make_live_jobs", kakao_jobs),
              patch("brief_demo.time.time", clock), patch("asyncio.to_thread", side_effect=immediate)):
            first, final = await brief_demo.demo(parse_trip("수원역 → 판교역"), live_route=True, on_message=expire)
        self.fetch_incidents.assert_called_once_with(sentinel.plan)
        assert_no_proposal(self, first)
        self.assertIn("공식 통제 · 검증 링크 전면통제", candidate_block(first, "A"))
        assert_no_proposal(self, final)
        self.assertNotIn("검증 링크 전면통제", final)
        self.assertIn("미확인", candidate_block(final, "A"))

    async def test_probe_error_preserves_routes_and_does_not_expose_exception(self):
        with (
            patch("brief_demo.make_live_jobs", kakao_jobs),
            patch("route_camera.plan_decision_camera", side_effect=plan_camera_a),
            patch("route_camera.check_decision_camera", side_effect=OSError("private-stream-url")) as probe,
        ):
            _, final = await brief_demo.demo(parse_trip("수원역 → 판교역"), live_route=True, verify_cctv=True)
        probe.assert_called_once()
        assert_no_proposal(self, final)
        self.assertIn("카메라 확인 실패", candidate_block(final, "A"))
        self.assertNotIn("카메라 확인 실패", candidate_block(final, "B"))
        self.assertIn("CCTV · 미조회", candidate_block(final, "B"))
        self.assertNotIn("private-stream-url", final)
        self.assertNotIn("시간 초과", final)
        self.assertIn("약 20분", candidate_block(final, "A"))
        self.assertIn("약 15분", candidate_block(final, "B"))

    async def test_probe_deadline_is_a_timeout_not_a_failed_or_successful_receipt(self):
        clock = Mock()
        clock.now.return_value = 0

        async def alarm(deadline):
            if deadline == 36:
                clock.now.return_value = deadline
            else:
                await asyncio.Event().wait()

        async def stalled_worker(fn, candidates):
            await asyncio.Event().wait()

        clock.sleep_until = alarm
        with (
            patch("brief_demo.make_live_jobs", kakao_jobs),
            patch("brief_demo.run_brief", partial(run_brief, clock=clock)),
            patch("route_camera.plan_decision_camera", side_effect=plan_camera_a),
            patch("route_camera.check_decision_camera") as probe,
            patch("asyncio.to_thread", side_effect=stalled_worker) as worker,
        ):
            first, final = await asyncio.wait_for(
                brief_demo.demo(parse_trip("수원역 → 판교역"), live_route=True, verify_cctv=True), timeout=3,
            )
        worker.assert_awaited_once()
        self.assertIs(worker.await_args.args[0], probe)
        self.assertEqual(worker.await_args.args[1].id, "A")
        self.assertIn("확인 중", candidate_block(first, "A"))
        assert_no_proposal(self, first, pending=True)
        assert_no_proposal(self, final)
        self.assertIn("CCTV · 확인 시간 초과", candidate_block(final, "A"))
        self.assertNotIn("시간 초과", candidate_block(final, "B"))
        self.assertNotIn("검사 실패", final)
        self.assertIn("공식 통제 · 미조회", candidate_block(final, "A"))


class RouteCameraConsoleTests(unittest.TestCase):
    def test_cli_binds_selected_place_to_its_waypoint_index(self):
        token = "a123b456c789def0"
        with (
            patch("sys.argv", ["brief_demo.py", "--live-route", "--place-source", "tmap",
                               "--via", "시청", "--via", "중앙역", "--via-choice", "2:" + token,
                               "수원역 → 판교역"]),
            patch("brief_demo.resolve_live_trip", return_value=parse_trip("수원역 → 판교역")) as resolver,
            patch("brief_demo.make_live_jobs", kakao_jobs),
            patch("route_incidents.plan_incidents", return_value=None),
            patch("builtins.print"),
        ):
            self.assertEqual(brief_demo.main(), 0)
        self.assertEqual(resolver.call_args.kwargs["via_choices"], {2: token})
        self.assertEqual(resolver.call_args.kwargs["via"], ["시청", "중앙역"])
        self.assertEqual(resolver.call_args.kwargs["place_source"], "tmap")

    def test_candidate_specific_receipts_and_first_print_before_worker_completes(self):
        printed = threading.Event()
        trip = parse_trip("수원역 → 판교역")
        jobs = {"kakao": partial(brief_demo.load_route, "kakao", trip)}
        pinned = None

        def plan(candidates, *, blocked_ids, incident_covered):
            nonlocal pinned
            target, = plan_camera_a(candidates, blocked_ids=blocked_ids, incident_covered=incident_covered)
            pinned = replace(target)
            return (pinned,)

        def probe(candidate):
            if not printed.wait(timeout=3):
                raise AssertionError("Initial output was not printed while the camera worker was running")
            return {candidate.id: f"시험지점-{candidate.id}"}

        with (
            patch("sys.argv", ["brief_demo.py", "--live-route", "--verify-cctv", trip.title]),
            patch("brief_demo.make_live_jobs", return_value=jobs),
            patch("route_incidents.plan_incidents", return_value=None),
            patch("route_camera.plan_decision_camera", side_effect=plan) as planner,
            patch("route_camera.check_decision_camera", side_effect=probe) as camera,
            patch("route_camera.check_route_cameras") as diagnostic,
            patch("builtins.print", side_effect=lambda *a, **kw: printed.set()) as output,
            patch("brief_demo.capture") as synthetic,
        ):
            self.assertEqual(brief_demo.main(), 0)

        planner.assert_called_once()
        candidates, = planner.call_args.args
        self.assertEqual([c.id for c in candidates], ["B", "A"])
        camera.assert_called_once()
        self.assertIs(camera.call_args.args[0], pinned)
        diagnostic.assert_not_called()
        synthetic.assert_not_called()
        first, final = output.call_args_list
        for call in (first, final):
            self.assertTrue(call.kwargs["flush"])
            for letter in "AB":
                block = candidate_block(call.args[0], letter)
                self.assertIn("차량 통과·정체 미판정 / 공식 통제 · 미조회", block)
                self.assertNotIn("청계운중교", block)
            self.assertIn("CCTV · 미조회", candidate_block(call.args[0], "B"))
            for claim in ("차량 통과 관측", "지속 정체 관측", "전면통제 보고", "우회 검토", "합성"):
                self.assertNotIn(claim, call.args[0])
        self.assertTrue(first.args[0].startswith("[실시간 지도 경로 · 첫 답변] "))
        assert_no_proposal(self, first.args[0], pending=True)
        self.assertIn("확인 중", candidate_block(first.args[0], "A"))
        self.assertNotIn("확인 중", candidate_block(first.args[0], "B"))
        self.assertNotIn("시험지점", first.args[0])
        self.assertTrue(final.args[0].lstrip("\n").startswith("[실시간 지도 경로 · 최종 답변] "))
        assert_no_proposal(self, final.args[0])
        self.assertIn("시험지점-A", candidate_block(final.args[0], "A"))
        self.assertNotIn("시험지점", candidate_block(final.args[0], "B"))
