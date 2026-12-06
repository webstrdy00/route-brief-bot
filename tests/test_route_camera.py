"""Synthetic regional ITS rows only: no keys, processes, URLs or frames from the live service."""

import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

import camera_probe as probe
import route_camera as rc
from route_candidates import Candidate, RouteMember
from traffic_routes import Route, Segment, TrafficState


URL = "https://cctvsec.ktict.co.kr/synthetic.m3u8?signed=fake"
a, b = (128.9, 35.1), (129.1, 35.1)


def segment(name, *points):
    return Segment(name, 1000, TrafficState.UNKNOWN, None, tuple(points))


def candidate(cid, *segments):
    route = Route(300, 1000 * len(segments), None, segments)
    return Candidate(cid, (RouteMember("kakao", "RECOMMEND", "recommended", route, 0),))


def row(label, x=129., y=35.1, url=URL, fmt="HLS"):
    return dict(cctvname=label, coordx=x, coordy=y, cctvurl=url, cctvformat=fmt)


class RouteCameraTests(unittest.TestCase):
    def setUp(self):
        self.key = self.mock_io("prepare_catalog", "fake-key")
        self.catalog = self.mock_io("fetch_catalog", [])
        self.stream = self.mock_io("probe_stream", "2프레임 디코딩 · HLS 전송 구간 시작 미제공")

    def mock_io(self, name, returns):
        mock = Mock(return_value=returns)
        patcher = patch.object(probe, name, mock)
        patcher.start()
        self.addCleanup(patcher.stop)
        return mock

    def test_nonpilot_highway_point_to_line_and_bounded_catalog(self):
        # A camera in the interior of the directed edge is kilometers from either vertex.
        self.catalog.return_value = [row("[동해선] 합성교"), row("[동해선] 먼교", y=35.11)]
        receipt = rc.check_route_cameras((candidate("A", segment("동해고속도로", a, b)),))["A"]
        key, kind, bounds, deadline = self.catalog.call_args.args
        self.assertEqual((key, kind), ("fake-key", "ex"))
        xmin, xmax, ymin, ymax = map(float, bounds)
        self.assertTrue(xmin < 129 < xmax and ymin < 35.1 < ymax)
        self.assertLess(xmax - xmin, .09)
        self.assertLess(ymax - ymin, .09)
        self.key.assert_called_once_with(deadline)
        self.stream.assert_called_once_with(URL, deadline)
        for literal in ("도로 후보만", "[동해선] 합성교", "2프레임 디코딩", "촬영 시각 미확인"):
            self.assertIn(literal, receipt)
        for literal in ("fake-key", "signed", "https:", "129.", "35.1", "청계운중교", "차량 통과 관측",
                        "통과·정체 판정 보류", "경로 형상 일부"):
            self.assertNotIn(literal, receipt)

    def test_city_only_no_coverage_is_scoped_and_distinct_from_errors(self):
        c = candidate("B", segment("해안대로", a, b))
        self.assertIn("조회한 도로 구간", rc.check_route_cameras((c,))["B"])
        self.assertEqual(self.catalog.call_args.args[1], "its")
        self.catalog.side_effect = probe.CameraProbeError("CCTV 전송 실패")
        error = rc.check_route_cameras((c,))["B"]
        self.assertIn("목록 조회 실패", error)
        self.assertNotIn("CCTV 없음", error)
        self.key.side_effect = probe.CameraProbeError("ITS 로컬 키 설정 없음 또는 형식 오류")
        self.assertIn("로컬 키", rc.check_route_cameras((c,))["B"])
        self.assertEqual(self.catalog.call_count, 2)
        self.stream.assert_not_called()

    def test_no_usable_local_edge_or_name_does_not_open_key(self):
        result = rc.check_route_cameras((candidate("A", segment("해안대로")), candidate("B", segment("", a, b)),
                                         candidate("C", segment("국도7호선", a, a), segment("국도7호선", b))))
        self.assertEqual(set(result), {"A", "B", "C"})
        self.assertTrue(all("형상 근거 부족" in reason for reason in result.values()))
        self.key.assert_not_called()
        self.catalog.assert_not_called()

    def test_same_road_discontinuity_matches_real_edge_but_never_the_gap(self):
        # Both real edges fall inside ONE catalog window. The camera on their
        # invented connecting edge would match if the vertices were flattened.
        c = candidate("A", segment("국도 제7호선", (128.996, 35.1), (128.998, 35.1)),
                      segment("7번 국도", (129.002, 35.1), (129.003, 35.1)))
        self.assertFalse(c.path)
        self.catalog.return_value = [row("[국도7호선] 틈새교", x=129.)]
        receipt = rc.check_route_cameras((c,))["A"]
        self.assertIn("CCTV 없음", receipt)
        self.catalog.assert_called_once()
        self.stream.assert_not_called()
        self.catalog.return_value = [row("[국도7호선] 틈새교", x=129.), row("[국도7호선] 합성교", x=129.0025)]
        receipt = rc.check_route_cameras((c,))["A"]
        self.assertIn("합성교", receipt)
        self.assertIn("경로 형상 일부", receipt)
        self.assertNotIn("틈새교", receipt)
        self.stream.assert_called_once()

    def test_missing_geometry_breaks_run_and_never_discards_usable_neighbor(self):
        p, q, r, s = ((128.997, 35.1), (128.999, 35.1), (129.001, 35.1), (129.003, 35.1))
        for broken in (segment("동해 고속도로"), segment("동해 고속도로", q), segment("동해 고속도로", q, q)):
            with self.subTest(broken=broken):
                c = candidate("A", segment("동해 고속 도로", p, q), broken, segment("동해고속도로", q, r),
                              segment("동해고속도로 진입로", r, s))
                targets = rc._plans(c, float("inf"))
                self.assertEqual({t.points for t in targets}, {(p, q), (q, r), (r, s)})
                self.assertEqual({t.query[0] for t in targets if t.road == "동해선"}, {"ex"})
                self.assertTrue(all(t.partial_geometry for t in targets))
                self.assertNotEqual(rc._road_key("동해고속도로 진입로"), rc._road_key("동해고속도로"))

    def test_selected_label_registry_note_is_installation_not_lane_or_observation(self):
        c = candidate("A", segment("수도권 제1순환 고속도로", a, b))
        exact = "[수도권제1순환선] 청계운중교"
        note = "도로공사 운영대장(2026-04-23) 설치 방향: 판교 (화면 차로 아님)"
        with patch.object(rc, "operator_direction", side_effect=lambda name: note if name == exact else "") as registry:
            for label in (exact, exact + "2"):
                self.catalog.return_value = [row(label)]
                receipt = rc.check_route_cameras((c,))["A"]
                registry.assert_called_with(label)
                self.assertEqual(note in receipt, label == exact)
                self.assertIn("촬영 방향·차로·촬영 시각 미확인", receipt)
                self.assertNotIn("차량 통과 관측", receipt)

    def test_parallel_cross_road_far_ramp_and_opposite_not_attached(self):
        c = candidate("A", segment("해안대로", a, b))  # eastbound
        for bad in (row("[해안대교] 다른도로"), row("[해안대로] 먼지점", y=35.102), row("[해안대로] 서행"),
                    row("[해안대로] 동행 서행"), row("[해안대로] 나들목 진입로"), row("[해안대로] 부산방향"),
                    row("[해안대로] 휴게소2(보행자)"), row("[해안대로] 주차장")):
            with self.subTest(label=bad["cctvname"]):
                self.catalog.return_value = [bad]
                self.assertNotIn("2프레임", rc.check_route_cameras((c,))["A"])
        self.stream.assert_not_called()
        self.catalog.return_value = [row("[해안대로] 합성교 (동행)")]
        result = rc.check_route_cameras((c, candidate("B", segment("해안대로", b, a))))
        self.assertIn("2프레임", result["A"])
        self.assertIn("방향 표기 불일치", result["B"])
        self.assertNotIn("2프레임", result["B"])
        self.stream.assert_called_once()

    def test_duplicate_shortlist_queries_and_transport_not_shared_between_routes(self):
        c, d = candidate("A", segment("국도7호선", a, b)), candidate("B", segment("국도7호", b, a))
        self.catalog.return_value = [row("[국도7호선] 합성교")]
        result = rc.check_route_cameras((c, d))
        self.catalog.assert_called_once()
        self.assertEqual(self.catalog.call_args.args[1], "its")
        self.stream.assert_called_once()
        self.assertIn("2프레임", result["A"])
        self.assertIn("영상 관측 미공유", result["B"])
        self.assertNotIn("2프레임", result["B"])

    def test_unsupported_format_untrusted_url_and_unsafe_label_never_open_media(self):
        c = candidate("A", segment("국도7호선", a, b))
        for bad, expected in ((row("[국도7호선] 미지원", fmt="MP4"), "형식 미지원"),
                              (row("[국도7호선] 비허용", url="http://example.test/secret"), "주소 미허용"),
                              (row("[국도7호선] https://example.test"), "CCTV 없음"),
                              (row("[국도7호선] 위치누락", x=None), "위치 정보 불완전")):
            self.catalog.return_value = [bad]
            r = rc.check_route_cameras((c,))["A"]
            self.assertIn(expected, r)
            self.assertNotIn("example.test", r)
        self.stream.assert_not_called()

    def test_partial_catalog_failure_keeps_camera_and_route_specific_decoder_failure(self):
        c = candidate("A", segment("동해고속도로", a, b), segment("국도7호선", b, (129.3, 35.1)))

        def regional(key, kind, bounds, deadline):
            if kind == "ex":
                raise probe.CameraProbeError("ITS 인증 실패")
            return [row("[국도7호선] 합성교", x=129.2)]

        self.catalog.side_effect = regional
        self.stream.side_effect = probe.CameraProbeError("연속 두 프레임 디코딩 실패")
        result = rc.check_route_cameras((c,))["A"]
        self.assertIn("[국도7호선] 합성교", result)
        self.assertIn("목록 일부 조회 실패", result)
        self.assertIn("영상 확인 실패", result)
        self.assertNotIn("CCTV 없음", result)

    def test_long_trip_scopes_number_and_size_of_windows_and_streams(self):
        candidates = []
        for i, cid in enumerate("ABCD"):
            y = 35.1 + i / 4
            candidates.append(candidate(cid, segment("동해고속도로", (126, y), (129, y)),
                                        segment("국도7호선", (129, y), (129.4, y)),
                                        segment("해안대로", (129.4, y), (129.5, y))))

        def regional(key, kind, bounds, deadline):
            xmin, xmax, ymin, ymax = map(float, bounds)
            self.assertLess(xmax - xmin, .09)
            self.assertLess(ymax - ymin, .09)
            x, y = (xmin + xmax) / 2, (ymin + ymax) / 2
            return [row(f"[동해선] 합성교{int(y * 100)}", x=x, y=y, url=URL + str(y))] if kind == "ex" else []

        self.catalog.side_effect = regional
        result = rc.check_route_cameras(tuple(candidates))
        self.assertEqual(set(result), set("ABC"))
        self.assertEqual(self.catalog.call_count, 6)
        deadlines = {call.args[-1] for call in self.catalog.call_args_list + self.stream.call_args_list}
        self.assertEqual(len(deadlines), 1)
        self.assertEqual(self.stream.call_count, 3)
        self.assertTrue(all("촬영 시각 미확인" in r and "2프레임" in r for r in result.values()))

    def test_setup_catalog_and_decoder_use_one_budget_and_late_catalog_does_not_start_media(self):
        clock = Mock(return_value=100.)
        c = candidate("A", segment("국도7호선", a, b))

        def late_catalog(key, kind, bounds, deadline):
            self.assertGreater(deadline, 100.)
            self.assertLessEqual(deadline, 124.)
            clock.return_value = deadline + 1
            return [row("[국도7호선] 합성교")]

        self.catalog.side_effect = late_catalog
        with patch.object(rc.time, "monotonic", clock):
            result = rc.check_route_cameras((c,))["A"]
        self.assertIn("시간 초과", result)
        self.assertNotIn("2프레임", result)
        self.stream.assert_not_called()

    def test_api_error_envelope_never_masquerades_as_an_empty_catalog(self):
        with self.assertRaisesRegex(probe.CameraProbeError, "^ITS 목록 API 오류$"):
            probe._catalog_rows(b'{"response":{"header":{"resultCode":"401","msg":"fake-key"},"data":[]}}')


class SelectiveCameraTests(unittest.TestCase):
    points = ((129., 35.1), (129.0003, 35.1), (129.0006, 35.1))
    label = "[동해선] 모의교"

    def setUp(self):
        # Synthetic loader/transport boundaries; never consult local profiles, keys, or ITS.
        self.profile = SimpleNamespace(
            camera=self.label, road="동해선", route_anchors=self.points, roi=(), lane="동행 1차로",
            clock_offset_s=.3, uncertainty_s=.5,
            reviewed_at=datetime.fromtimestamp(100, timezone.utc), expires_at=datetime.fromtimestamp(500, timezone.utc),
        )
        self.reviews = self.mock(rc, "load_profiles", {self.label: self.profile})
        self.key = self.mock(probe, "prepare_catalog", "test")
        self.catalog = self.mock(probe, "fetch_catalog", [row(self.label, *self.points[1])])
        self.stream = self.mock(probe, "probe_stream", None)
        self.diagnostic = self.mock(rc, "check_route_cameras", {})
        self.owner = candidate("D", segment("동해고속도로", *self.points))
        self.far_points = tuple((x, y + .01) for x, y in self.points)
        self.far = candidate("A", segment("동해고속도로", *self.far_points))

    def mock(self, module, name, result):
        patcher = patch.object(module, name, return_value=result)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def tearDown(self):
        self.stream.assert_not_called()
        self.diagnostic.assert_not_called()

    def review_far_site(self):
        far = SimpleNamespace(**{**vars(self.profile), "camera": "[동해선] 가교", "route_anchors": self.far_points})
        self.reviews.return_value[far.camera] = far

    def test_empty_vetoed_duplicate_ids_or_invalid_profiles_authorize_no_video(self):
        self.assertFalse(rc.plan_decision_camera(()))
        self.assertFalse(rc.plan_decision_camera((self.owner,), blocked_ids=frozenset("D")))
        self.assertFalse(rc.plan_decision_camera((self.owner, Candidate("D", self.far.members))))
        self.reviews.assert_not_called()
        self.reviews.return_value = {}
        self.assertFalse(rc.plan_decision_camera((self.owner,)))
        self.reviews.side_effect = probe.CameraProbeError("차로 검수 파일 형식·근거 또는 유효기간 오류")
        self.assertFalse(rc.plan_decision_camera((self.far, self.owner)))
        self.key.assert_not_called()
        self.catalog.assert_not_called()

    def test_fourth_candidate_grouped_members_and_exclusion_of_vetoed_routes(self):
        rivals = (self.far, Candidate("B", self.far.members), Candidate("C", self.far.members))
        grouped = Candidate("D", self.owner.members * 2)
        choices = (*rivals, grouped)
        for batch, blocked in (((grouped,), ""), (choices, ""), (choices, "ABC"),
                               ((*choices, Candidate("E", grouped.members)), "E")):
            with self.subTest(batch_size=len(batch), blocked=blocked):
                planned, = rc.plan_decision_camera(batch, blocked_ids=frozenset(blocked))
                self.assertEqual((planned.id, planned.members), (grouped.id, grouped.members))
        self.assertFalse(rc.plan_decision_camera(choices, blocked_ids=frozenset("D")))
        self.assertFalse(rc.plan_decision_camera((*rivals, Candidate("D", grouped.members + self.far.members))))
        reverse = candidate("R", segment("동해고속도로", *self.points[::-1]))
        self.assertFalse(rc.plan_decision_camera((Candidate("D", grouped.members + reverse.members),)))
        self.key.assert_not_called()

    def test_selection_follows_caller_priority_not_label_or_provider_order(self):
        self.review_far_site()
        for first, last in ((self.owner, self.far), (self.far, self.owner)):
            choice, = rc.plan_decision_camera((first, last))
            self.assertEqual(choice.id, first.id)
        self.key.assert_not_called()

    def test_only_camera_budget_goes_to_candidate_with_both_sources(self):
        self.review_far_site()
        shared = Candidate("S", self.owner.members)
        choices = (self.far, self.owner, shared)
        # A has a unique view and comes first, but only D has an audited official link.
        choice, = rc.plan_decision_camera(choices, incident_covered=frozenset("D"))
        self.assertEqual(choice.id, "D")
        # Official coverage cannot undo a veto or supply a camera review.
        choice, = rc.plan_decision_camera(choices, blocked_ids=frozenset("D"), incident_covered=frozenset("D"))
        self.assertEqual(choice.id, "A")
        self.reviews.return_value.pop(self.label)
        choice, = rc.plan_decision_camera(choices, incident_covered=frozenset("D"))
        self.assertEqual(choice.id, "A")
        self.catalog.assert_not_called()

    def test_nonmatch_is_not_absence_on_any_rival_member_or_unnamed_edge(self):
        self.review_far_site()
        remote = candidate("R", segment("우회로", *((x, y - .01) for x, y in self.points)))
        for competitor in (
            candidate("B", segment("동해고속도로", *self.points)),
            candidate("B", segment("동해고속도로", *self.points[::-1])),
            candidate("B", segment("", *self.points)),
            candidate("B", segment("측도", *((x, y + .0002) for x, y in self.points))),
            candidate("B", segment("가로", (129., 35.098), (129., 35.102))),  # Crossing edge, not vertices.
            Candidate("B", remote.members + self.owner.members),
        ):
            with self.subTest(competitor=competitor):
                # Even a vetoed rival can invalidate exclusivity. Prefer far's truly separate review.
                planned, = rc.plan_decision_camera((self.owner, self.far, competitor), blocked_ids=frozenset("B"))
                self.assertEqual(planned.id, self.far.id)
        self.assertFalse(rc.plan_decision_camera((candidate("B", segment("동해고속도로", *self.points[::-1])),)))
        self.key.assert_not_called()

    def test_incomplete_rival_cannot_establish_exclusivity_or_prevent_a_matched_check(self):
        self.review_far_site()
        # Without B, far would be the only demonstrably separate site. With B incomplete,
        # neither is demonstrably separate, so inspect the first positive match instead.
        shared = Candidate("S", self.owner.members)
        planned, = rc.plan_decision_camera((self.owner, shared, self.far))
        self.assertEqual(planned.id, self.far.id)
        for incomplete in (
            candidate("B"), Candidate("B", ()), candidate("B", segment("동해고속도로", *self.points), segment("누락")),
            candidate("B", segment("우회로", *self.far_points), segment("우회로", (129., 36.), (129.1, 36.))),
        ):
            with self.subTest(incomplete=incomplete):
                planned, = rc.plan_decision_camera((incomplete, self.owner, shared, self.far))
                self.assertEqual(planned.id, self.owner.id)
        self.key.assert_not_called()

    def test_shared_same_direction_review_attaches_one_observation_to_priority_target_only(self):
        shared = Candidate("S", self.owner.members)
        observation = rc.LaneObservation(self.label, self.profile.lane, 178., 198., .5, 500., True, None)
        for ordered in ((shared, self.owner), (self.owner, shared)):
            with self.subTest(first=ordered[0].id), patch.object(rc, "_observe_lane", return_value=observation) as observe:
                planned, = rc.plan_decision_camera(ordered)
                self.catalog.reset_mock()
                self.assertEqual(rc.check_decision_camera(planned), {ordered[0].id: observation})
                self.catalog.assert_called_once()
                observe.assert_called_once()

    def test_runtime_cannot_switch_to_another_valid_but_shared_station_on_this_route(self):
        def point(x, y):
            return 129. + x*.0003, 35.1 + y*.0003

        common = segment("공통로", *self.points)
        unique = tuple(point(i, 0) for i in (10, 11, 12))
        near = candidate("C", common, segment("동해고속도로", *(point(i, 0) for i in range(2, 21))))
        bypass = candidate("A", common, segment("측도", *(point(2, i) for i in range(11)),
                                                *(point(i, 10) for i in range(3, 21)),
                                                *(point(20, i) for i in range(9, -1, -1))))
        shared = SimpleNamespace(**{**vars(self.profile), "camera": "[공통로] 가교", "road": "공통로"})
        reviewed = SimpleNamespace(**{**vars(self.profile), "route_anchors": unique})
        self.reviews.return_value = {shared.camera: shared, reviewed.camera: reviewed}
        planned, = rc.plan_decision_camera((near, bypass))
        self.catalog.return_value = [row(shared.camera, *self.points[1])]
        with patch.object(rc, "_observe_lane") as observe:
            result = rc.check_decision_camera(planned)
        self.assertEqual({near.id}, result.keys())
        self.assertIn("단일 목록 지점 미확인", result[near.id])
        self.catalog.assert_called_once()
        observe.assert_not_called()

    def test_bare_revoked_or_changed_target_cannot_open_catalog(self):
        planned, = rc.plan_decision_camera((self.owner, self.far))
        self.assertIsInstance(rc.check_decision_camera(self.owner)["D"], str)
        self.reviews.return_value = {}
        self.assertIn("검수 자료 변경", rc.check_decision_camera(planned)["D"])
        changed = SimpleNamespace(**{**vars(self.profile), "clock_offset_s": -.9})
        self.reviews.return_value[self.label] = changed
        self.assertIn("검수 자료 변경", rc.check_decision_camera(planned)["D"])
        self.reviews.side_effect = probe.CameraProbeError("유효기간 오류")
        self.assertIn("유효기간 오류", rc.check_decision_camera(planned)["D"])
        self.key.assert_not_called()
        self.catalog.assert_not_called()

    def test_http_errors_are_terminal_without_alternate_target_query_or_media(self):
        self.review_far_site()
        planned, = rc.plan_decision_camera((self.owner, self.far))
        for failure in (probe.CameraProbeError("ITS 인증 실패"), probe.CameraHttpError(429), probe.CameraHttpError(503)):
            self.catalog.reset_mock()
            self.catalog.side_effect = failure
            with self.subTest(failure=failure), patch.object(rc, "_observe_lane") as observe:
                self.assertIn(str(failure), rc.check_decision_camera(planned)["D"])
                self.catalog.assert_called_once()
                observe.assert_not_called()

    def test_no_unreviewed_nearby_duplicate_relocated_or_invalid_media(self):
        planned, = rc.plan_decision_camera((self.owner, self.far))
        station = row(self.label, *self.points[1])
        alias = dict(station, cctvname=self.label.replace(" ", ""))
        for rows in ([], [row("[동해선] 인접교")], [alias], [alias, station], [station, station],
                     [station, dict(station, cctvname="[동해선] 다른교")], [dict(station, coordx=129.006)],
                     [dict(station, cctvurl="http://example.test/")], [dict(station, cctvformat="MP4")]):
            with self.subTest(rows=rows), patch.object(rc, "_observe_lane") as observe:
                self.catalog.reset_mock()
                self.catalog.return_value = rows
                self.assertIsInstance(rc.check_decision_camera(planned)["D"], str)
                self.catalog.assert_called_once()
                observe.assert_not_called()

    def test_single_route_exact_station_uses_reviewed_window_and_abstains_on_clock_or_landmark_failure(self):
        planned, = rc.plan_decision_camera((self.owner,))
        for end, stable, passage, expected in ((198., True, True, "통과 관측"), (198., True, None, "통과 판단 불가"),
                                               (198., False, True, "시야 불일치"), (499.5, True, True, "유효기간 밖")):
            frames = ((end-20, b"a"), (end, b"b"))
            with (self.subTest(end=end, stable=stable, passage=passage), patch("lane_vision.prepared_detector"),
                  patch("camera_window.fetch_window", return_value=frames) as window,
                  patch.object(rc, "scene_matches", return_value=stable) as landmarks,
                  patch("lane_vision.assess_lane", return_value=(passage, None)) as classifier):
                self.catalog.reset_mock()
                receipt = rc.check_decision_camera(planned)["D"]
                self.catalog.assert_called_once()
                key, kind, _, deadline = self.catalog.call_args.args
                self.assertEqual((key, kind), ("test", "ex"))
                window.assert_called_once_with(URL, deadline, clock_offset_s=.3, uncertainty_s=.5, detailed=True)
                if end == 198. and stable:
                    self.assertIsInstance(receipt, rc.LaneObservation)
                    self.assertIn(expected, receipt.render(200.))
                    classifier.assert_called_once()
                else:
                    self.assertIn(expected, receipt)
                    classifier.assert_not_called()
                if end != 198.:
                    landmarks.assert_not_called()


class ScreenCameraTests(unittest.TestCase):
    label = "[합성대로] 합성교"

    def setUp(self):
        from screen_facts import ScreenFacts

        self.owner = candidate("D", segment("합성대로", a, b))
        self.facts = ScreenFacts(self.label, 41, 20., 12, "observed")
        self.reviews = self.mock("route_camera.load_profiles")
        self.lane = self.mock("route_camera._observe_lane")
        self.transport = self.mock("camera_probe.probe_stream")
        self.key = self.mock("camera_probe.prepare_catalog", "fake-key")
        self.catalog = self.mock("camera_probe.fetch_catalog", [row(self.label)])
        self.observe = self.mock("screen_facts.observe_screen", self.facts)
        stop = patch.object(rc, "_screen_catalog_stop", None)
        stop.start()
        self.addCleanup(stop.stop)

    def mock(self, path, result=None):
        patcher = patch(path, return_value=result)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def tearDown(self):
        self.reviews.assert_not_called()
        self.lane.assert_not_called()
        self.transport.assert_not_called()

    def test_planner_is_offline_and_bare_candidates_cannot_open_catalog(self):
        other = Candidate("A", self.owner.members)
        for batch, blocked in (((), ""), ((self.owner, self.owner), ""), ((self.owner,), "D"),
                               ((candidate("A", segment("", a, b)),), ""), ((Candidate("A", ()),), "")):
            self.assertFalse(rc.plan_screen_camera(batch, blocked_ids=frozenset(blocked)))
        planned, = rc.plan_screen_camera((other, self.owner), blocked_ids=frozenset("A"))
        self.assertEqual((planned.id, planned.members), (self.owner.id, self.owner.members))
        self.assertNotIn("128.9", repr(planned))
        self.assertIn("미선정", rc.check_screen_camera(self.owner)["D"])
        self.assertIn("미선정", rc.check_decision_camera(planned)["D"])
        self.key.assert_not_called()
        self.catalog.assert_not_called()
        self.observe.assert_not_called()

    def test_one_window_one_feed_one_candidate_independent_typed_result(self):
        # Identical rival route must not inherit the receipt. A second distinct station is eligible.
        other = Candidate("A", self.owner.members)
        self.catalog.return_value.append(row("[합성대로] 먼교", y=35.1006, url=URL + "-far"))
        planned, = rc.plan_screen_camera((self.owner, other))
        self.assertEqual(rc.check_screen_camera(planned), {"D": self.facts})
        self.catalog.assert_called_once()
        key, kind, bounds, deadline = self.catalog.call_args.args
        self.assertEqual((key, kind), ("fake-key", "its"))
        self.assertEqual(bounds, planned.target.query[1])
        self.key.assert_called_once_with(deadline)
        self.observe.assert_called_once_with(self.label, URL, deadline)
        self.assertNotIsInstance(self.facts, rc.LaneObservation)

    def test_reject_grouped_missing_reversed_distant_and_gap_geometry_before_query(self):
        for rival in (
            candidate("R", segment("다른대로", a, b)),
            candidate("R", segment("합성대로", b, a)),
            candidate("R", segment("합성대로", (128.9, 35.102), (129.1, 35.102))),
            candidate("R", segment("합성대로", a, (128.997, 35.1)), segment("합성대로", (129.003, 35.1), b)),
        ):
            group = Candidate("D", self.owner.members + rival.members)
            self.assertFalse(rc.plan_screen_camera((group,)))
        self.key.assert_not_called()
        self.catalog.assert_not_called()

    def test_check_actual_site_against_each_member_not_just_road_or_midpoint(self):
        fork = candidate("R", segment("합성대로", a, (129., 35.1), (129.01, 35.11)))
        group = Candidate("D", self.owner.members + fork.members)
        planned, = rc.plan_screen_camera((group,))
        self.catalog.return_value = [row(self.label, x=129.009)]
        self.assertIsInstance(rc.check_screen_camera(planned)["D"], str)
        self.observe.assert_not_called()
        self.catalog.return_value = [row(self.label, x=128.998)]
        self.assertEqual(rc.check_screen_camera(planned), {"D": self.facts})
        self.observe.assert_called_once()

    def test_no_arbitrary_road_ramp_unsafe_label_or_out_of_range_camera_and_no_other_window(self):
        trip = candidate("D", segment("동해고속도로", a, b), segment("합성대로", b, (129.3, 35.1)))
        planned, = rc.plan_screen_camera((trip,))
        self.catalog.return_value = [row("[다른선] 합성교"), row(self.label, x=129.2), row("[동해선] 합성교", y=35.11),
                                     row("[동해선] 측도"), row("[동해선] 합성교 010-1234-5678")]
        self.assertIsInstance(rc.check_screen_camera(planned)["D"], str)
        self.catalog.assert_called_once()
        self.assertEqual(self.catalog.call_args.args[1], "ex")
        self.observe.assert_not_called()

    def test_duplicate_name_or_feed_anywhere_in_region_disqualifies_site(self):
        planned, = rc.plan_screen_camera((self.owner,))
        for duplicate in (
            row(self.label, url=URL + "-other"),
            row("합성대로 합성교", y=35.11, url=URL + "-other"),
            row("합성대로합성교", y=35.11, url=URL + "-other"),
            row("[무관도로] 다른교", y=35.11),
            row("[무관도로] 다른교", url=URL.replace("cctvsec.ktict.co.kr", "CCTVSEC.KTICT.CO.KR:443")),
        ):
            with self.subTest(duplicate=duplicate["cctvname"]):
                self.catalog.return_value = [row(self.label), duplicate]
                self.assertIn("중복", rc.check_screen_camera(planned)["D"])
        self.observe.assert_not_called()

    def test_no_fallback_or_later_queries_after_explicit_auth_or_limit_failure(self):
        planned, = rc.plan_screen_camera((self.owner,))
        for error, reason in ((probe.CameraProbeError("ITS 인증 실패"), "인증 실패"),
                              (probe.CameraHttpError(403), "인증 실패"), (probe.CameraHttpError(429), "한도 초과")):
            with self.subTest(reason=reason), patch.object(rc, "_screen_catalog_stop", None):
                self.catalog.reset_mock()
                self.key.reset_mock()
                self.catalog.side_effect = error
                for _ in range(2):
                    result = rc.check_screen_camera(planned)["D"]
                    self.assertIn(reason, result)
                    self.assertIn("재시작", result)
                self.key.assert_called_once()
                self.catalog.assert_called_once()
                self.observe.assert_not_called()

    def test_overlapping_request_does_not_queue_a_second_catalog_query(self):
        planned, = rc.plan_screen_camera((self.owner,))
        with rc._screen_catalog_lock:
            self.assertIn("중복 조회 생략", rc.check_screen_camera(planned)["D"])
        self.catalog.assert_not_called()
        self.key.assert_not_called()

    def test_catalog_or_reader_failures_do_not_leak_or_trigger_another_attempt(self):
        planned, = rc.plan_screen_camera((self.owner,))
        for boundary in (self.catalog, self.observe):
            for error in (probe.CameraProbeError(URL), RuntimeError("fake-key " + URL)):
                with self.subTest(error=type(error).__name__):
                    self.catalog.reset_mock()
                    self.observe.reset_mock()
                    boundary.side_effect = error
                    detail = rc.check_screen_camera(planned)["D"]
                    self.assertIsInstance(detail, str)
                    self.assertLess(len(detail), 100)
                    self.assertNotIn("fake-key", detail)
                    self.assertNotIn("signed", detail)
                    self.catalog.assert_called_once()
                    self.assertEqual(self.observe.call_count, int(boundary is self.observe))
                    boundary.side_effect = None
        self.observe.return_value = URL
        self.assertIn("형식 오류", rc.check_screen_camera(planned)["D"])
        self.catalog.return_value = "fake-key " + URL
        self.assertIn("목록 응답 형식 오류", rc.check_screen_camera(planned)["D"])

    def test_late_catalog_never_reads_media(self):
        clock = Mock(return_value=100.)
        planned, = rc.plan_screen_camera((self.owner,))

        def expired(key, kind, bounds, deadline):
            clock.return_value = deadline + 1
            return [row(self.label)]

        self.catalog.side_effect = expired
        with patch.object(rc.time, "monotonic", clock):
            self.assertIn("시간 초과", rc.check_screen_camera(planned)["D"])
        self.catalog.assert_called_once()
        self.observe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
