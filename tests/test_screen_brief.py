"""Synthetic live-mode requests. No credentials, network, stored video or detector required."""

import json
import unittest
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from unittest.mock import patch

import brief_demo
import camera_probe
import route_camera
import route_incidents
import screen_facts
from incident_wire import Reply
from lane_calibration import LaneProfile
from lane_observation import LaneObservation
from offline_trip import Place, Trip


ROAD, OTHER = "합성대로", "합성우회로"
TRACE = ((128.9995, 35.1), (129.0, 35.1), (129.0005, 35.1))
DETOUR = (TRACE[0], (129.0, 35.104), TRACE[-1])
TRIP = Trip("screen-fixture", Place("합성 출발", "", TRACE[0]), Place("합성 도착", "", TRACE[-1]))
CAMERA, RIVAL = "[합성대로] 합성교", "[합성우회로] 합성분기"
URL = "https://cctvsec.ktict.co.kr/synthetic/screen.m3u8"
EMPTY = "ITS 검증 방향 링크 1개 내 현재 일치 돌발 미검출(경로 전체 아님)"


def map_reply(request, timeout):
    if request.get_method() != "GET" or request.host != "apis-navi.kakaomobility.com":
        raise AssertionError("unexpected map request")
    routes = []
    for name, points, duration in ((ROAD, TRACE, 60), (OTHER, DETOUR, 120)):
        road = dict(name=name, distance=100, traffic_state=0, vertexes=[v for point in points for v in point])
        routes.append(dict(result_code=0, summary=dict(duration=duration, distance=100), sections=[dict(roads=[road])]))
    return 200, json.dumps(dict(routes=routes)).encode()


def config(path, limit):
    if path == route_incidents.LINKS:
        return dict(version=1, links=[dict(link_id="999999999", reviewed=True, providers=["kakao"], road_name=ROAD,
                                           direction="상행", anchors=[list(p) for p in TRACE])])
    if path == route_incidents.KEYS:
        return dict(ITS_EVENT_API_KEY="fixture", confirmed_event_timezone="UTC")
    raise AssertionError("unexpected config path")


def empty_reply(query):
    return Reply(200, b"<response><header><resultCode>0</resultCode><resultMsg>SUCCESS</resultMsg></header>"
                 b"<body><totalCount>0</totalCount><items/></body></response>",
                 format_datetime(datetime.now(timezone.utc), usegmt=True))


class ScreenBriefTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        mock = stack.enter_context
        mock(patch.object(route_incidents, "_local_json", side_effect=config))
        self.events = mock(patch.object(route_incidents, "send", side_effect=empty_reply))
        self.profiles = mock(patch.object(route_camera, "load_profiles", return_value={}))
        self.planner = mock(patch.object(route_camera, "plan_screen_camera", wraps=route_camera.plan_screen_camera))
        self.approved_check = mock(patch.object(route_camera, "check_decision_camera",
                                                wraps=route_camera.check_decision_camera))
        self.key = mock(patch.object(camera_probe, "prepare_catalog", return_value="fixture"))
        rows = [dict(cctvname=label, cctvurl=url, cctvformat="HLS", coordx=point[0], coordy=point[1])
                for label, point, url in ((CAMERA, TRACE[1], URL), (RIVAL, DETOUR[1], URL.replace("screen", "rival")))]
        self.catalog = mock(patch.object(camera_probe, "fetch_catalog", return_value=rows))
        # Controlled receipt at the media boundary; encoded_screen_brief.py exercises actual inference.
        self.receipt = screen_facts.ScreenFacts(CAMERA, 41, 20.0, 12, "observed")
        self.observe = mock(patch.object(screen_facts, "observe_screen", return_value=self.receipt))

    async def request(self, **flags):
        first, final = await brief_demo.demo(TRIP, live_route=True, transport=map_reply,
                                             environ={"KAKAO_REST_API_KEY": "fixture"}, **flags)
        self.events.assert_called_once()
        self.assertIn("첫 답변", first)
        self.assertIn("최종 답변] 추천 보류", final)
        for message in (first, final):
            self.assertNotIn("영상 근거 제안:", message)
            self.assertNotIn("제안 경로 ·", message)
        self.assertIn("전체 2개 검토 · 2개 표시", final)
        a, b = final.split(f"\nA 경로 · {ROAD}", 1)[1].split(f"\nB 경로 · {OTHER}", 1)
        self.assertIn(EMPTY, a)
        self.assertNotIn(EMPTY, b)
        return final

    def assert_screen_read_once(self, final):
        self.planner.assert_called_once()
        self.key.assert_called_once()
        self.catalog.assert_called_once()
        self.observe.assert_called_once()
        self.assertEqual(self.observe.call_args.args[:2], (CAMERA, URL))
        self.approved_check.assert_not_called()
        lines = [line for line in final.splitlines() if self.receipt.render() in line]
        self.assertEqual(len(lines), 1)
        self.assertIn("A 경로 주변", lines[0])
        self.assertNotIn(RIVAL, final)
        self.assertIn("차량 통과·정체 미판정", final.split(f"\nB 경로 · {OTHER}", 1)[0])
        self.assertNotIn("차량 통과 관측", final)
        self.assertNotIn("관측 창에서 지속 정체 신호 없음", final)

    async def test_explicit_screen_mode_reads_one_unreviewed_camera_without_lane_approval(self):
        self.assert_screen_read_once(await self.request(inspect_screen=True))
        self.profiles.assert_not_called()

    async def test_both_flags_use_screen_when_no_approved_plan_exists(self):
        self.assert_screen_read_once(await self.request(inspect_screen=True, verify_cctv=True))
        self.profiles.assert_called_once()

    async def test_plain_route_does_not_even_plan_a_screen_read(self):
        final = await self.request()
        self.assertNotIn("화면 판독", final)
        for mock in (self.planner, self.profiles, self.approved_check, self.key, self.catalog, self.observe):
            mock.assert_not_called()

    async def test_verify_alone_does_not_enter_screen_lookup_when_no_lane_is_approved(self):
        final = await self.request(verify_cctv=True)
        self.assertNotIn("화면 판독", final)
        self.profiles.assert_called_once()
        for mock in (self.planner, self.approved_check, self.key, self.catalog, self.observe):
            mock.assert_not_called()

    def approve_station(self, station):
        now = datetime.now(timezone.utc)
        profile = LaneProfile(station, ROAD, "동행 합성 1차로", TRACE,
                              ((.1, .3), (.9, .3), (.9, .9), (.1, .9)), ((.3, .6), (.7, .6)), (),
                              .01, .24, 3, 0., .5, now - timedelta(hours=1), now + timedelta(hours=1))
        self.profiles.return_value = {station: profile}
        return profile

    async def test_verify_only_keeps_positional_lane_check_without_screen_text(self):
        self.approve_station("[합성대로] 검수교")
        final = await self.request(verify_cctv=True)
        self.approved_check.assert_called_once()
        target, = self.approved_check.call_args.args
        self.approved_check.assert_called_once_with(target)
        self.assertEqual(target.id, "A")
        self.catalog.assert_called_once()
        self.assertNotIn("화면 판독", final)
        self.planner.assert_not_called()
        self.observe.assert_not_called()

    async def test_both_flags_prefer_approved_and_do_not_retry_after_catalog_miss(self):
        # The approved station is absent, but the catalog contains usable unreviewed cameras.
        # A fallback query (even for the same candidate) would violate the one-site contract.
        self.approve_station("[합성대로] 검수교")
        final = await self.request(verify_cctv=True, inspect_screen=True)
        self.approved_check.assert_called_once()
        self.assertEqual(self.approved_check.call_args.args[0].id, "A")
        self.assertEqual(self.approved_check.call_args.kwargs, {"inspect_overlay": True})
        self.assertIn("검수 카메라의 정확한 단일 목록 지점 미확인", final)
        self.key.assert_called_once()
        self.catalog.assert_called_once()
        self.planner.assert_not_called()
        self.observe.assert_not_called()

    async def test_both_flags_use_only_whitelisted_text_from_one_approved_read(self):
        profile = self.approve_station(CAMERA)
        now = datetime.now(timezone.utc).timestamp()
        # The same lane window yielded one public label and incomplete traffic evidence.
        # Unexpected labels cannot reach the screen row or authorize a proposal.
        sample = LaneObservation(CAMERA, profile.lane, now - 23, now - 3, .5, profile.expires_at.timestamp(),
                                 True, None, ("상행", "비공개 합성 문자열"))
        with patch.object(route_camera, "_observe_lane", return_value=sample) as observe_lane:
            final = await self.request(verify_cctv=True, inspect_screen=True)
        self.approved_check.assert_called_once()
        self.assertEqual(self.approved_check.call_args.kwargs, {"inspect_overlay": True})
        observe_lane.assert_called_once()
        self.assertEqual(observe_lane.call_args.kwargs, {"inspect_overlay": True})
        self.key.assert_called_once()
        self.catalog.assert_called_once()
        self.planner.assert_not_called()
        self.observe.assert_not_called()
        self.assertIn("화면 판독 (A 경로 검수 차로) · 화면 표시 글자: 상행", final)
        self.assertNotIn("비공개 합성 문자열", final)
        self.assertIn("차량 통과 관측 / 지속 정체 판단 불가", final)
