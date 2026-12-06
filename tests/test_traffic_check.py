import json
import subprocess
import sys
import unittest
from dataclasses import replace

from kakao_routes import decode_kakao
from naver_routes import decode_naver
from tmap_routes import decode_line, decode_tmap
from traffic_check import FIXTURES, render_sample
from traffic_routes import Comparison, TrafficState, compare_routes


def fixture(file_name):
    return json.loads((FIXTURES / file_name).read_text(encoding="utf-8"))


class TrafficCheckTests(unittest.TestCase):
    def test_suwon_alternative(self):
        options = decode_kakao(fixture("suwon_pangyo.json"))
        result = compare_routes(options)
        self.assertEqual(result.baseline.duration_s, 2880)
        self.assertEqual(result.alternative.distance_m, 30500)
        self.assertEqual(result.alternative.toll_krw, 1200)
        self.assertEqual(result.saved_s, 540)
        self.assertTrue(result.meaningful_saving)
        report = render_sample("수원역 → 판교역", options)
        for text in ("합성 샘플", "예시 동부 진입로 2 km 정체", "약 9분 절감"):
            self.assertIn(text, report)

    def test_seoul_single_route_partial_coverage(self):
        options = decode_kakao(fixture("seoul_yeouido.json"))
        result = compare_routes(options)
        self.assertEqual(result.baseline.duration_s, 2040)
        self.assertEqual(result.baseline.traffic_coverage, 0.5)
        self.assertIsNone(result.alternative)
        report = render_sample("서울시청 → 여의도공원", options)
        self.assertIn("정체 정보 일부 미확인", report)
        self.assertIn("대체 경로 미제공", report)

    def test_unknown_code_is_not_free_flow(self):
        payload = fixture("seoul_yeouido.json")
        payload["routes"][0]["sections"][0]["roads"][0]["traffic_state"] = 999
        route = decode_kakao(payload).routes[0]
        self.assertIs(route.segments[0].state, TrafficState.UNKNOWN)
        self.assertEqual(route.traffic_coverage, 0.0)

    def test_unusable_route_geometry_is_not_a_comparable_alternative(self):
        payload = fixture("suwon_pangyo.json")
        payload["routes"][1]["sections"][0]["roads"][0]["vertexes"] = [127.0, 37.2, 127.1]
        options = decode_kakao(payload)
        self.assertIsNone(compare_routes(options).alternative)
        self.assertIn("비교할 수 있는 대체 경로 없음", render_sample("샘플", options))

    def test_repeated_route_is_not_an_alternative(self):
        payload = fixture("seoul_yeouido.json")
        payload["routes"].append(payload["routes"][0])
        options = decode_kakao(payload)
        self.assertIsNone(compare_routes(options).alternative)
        self.assertIn("비교할 수 있는 대체 경로 없음", render_sample("샘플", options))

    def test_impassable_alternative_is_excluded(self):
        payload = fixture("suwon_pangyo.json")
        payload["routes"][1]["sections"][0]["roads"][0]["traffic_state"] = 6
        self.assertIsNone(compare_routes(decode_kakao(payload)).alternative)

    def test_impassable_base_does_not_claim_a_verified_detour(self):
        payload = fixture("suwon_pangyo.json")
        payload["routes"][0]["sections"][0]["roads"][0]["traffic_state"] = 6
        report = render_sample("샘플", decode_kakao(payload))
        self.assertIn("회피 여부 미확인", report)
        self.assertNotIn("우회 시 약", report)

    def test_route_failure_codes(self):
        general = decode_kakao({"routes": [{"result_code": 1}]})
        incident = decode_kakao({"routes": [{"result_code": 105}]})
        self.assertIn("유효한 경로 없음", render_sample("샘플", general))
        self.assertIn("주변 교통 장애", render_sample("샘플", incident))

    def test_bad_summary_is_skipped_and_toll_absence_is_preserved(self):
        payload = fixture("suwon_pangyo.json")
        payload["routes"][0]["summary"]["duration"] = False
        del payload["routes"][1]["summary"]["fare"]
        options = decode_kakao(payload)
        self.assertEqual(len(options.routes), 1)
        self.assertIsNone(options.routes[0].toll_krw)

    def test_both_saving_thresholds(self):
        options = decode_kakao(fixture("suwon_pangyo.json"))
        baseline, alternative = options.routes
        for initial_s, saving_s, expected in ((3000, 300, True), (3600, 300, False), (1200, 299, False)):
            with self.subTest(initial_s=initial_s, saving_s=saving_s):
                comparison = Comparison(
                    replace(baseline, duration_s=initial_s),
                    replace(alternative, duration_s=initial_s - saving_s),
                )
                self.assertEqual(comparison.meaningful_saving, expected)

    def test_naver_millisecond_eta_and_alternative(self):
        options = decode_naver(fixture("naver_suwon_pangyo.json"))
        result = compare_routes(options)
        self.assertEqual(result.baseline.duration_s, 44 * 60)
        self.assertEqual(result.baseline.distance_m, 27600)
        self.assertEqual(result.alternative.toll_krw, 1800)
        self.assertEqual(result.saved_s, 6 * 60)
        report = render_sample("샘플", options)
        self.assertIn("3.5 km 정체", report)
        self.assertIn("6.5 km 서행", report)

    def test_naver_sections_only_cover_part_of_route(self):
        options = decode_naver(fixture("naver_seoul_yeouido.json"))
        self.assertAlmostEqual(options.routes[0].traffic_coverage, 4300 / 9700)
        report = render_sample("샘플", options)
        self.assertIn("일부 미확인", report)
        self.assertIn("대체 경로 미제공", report)

    def test_naver_error_code_is_interpreted_by_its_own_adapter(self):
        report = render_sample("샘플", decode_naver({"code": 105}))
        self.assertIn("유효한 경로 없음", report)
        self.assertNotIn("교통 장애", report)

    def test_tmap_separate_options_keep_recommended_baseline(self):
        payload = fixture("tmap_suwon_pangyo.json")
        payload["responses"].reverse()
        options = decode_tmap(payload)
        result = compare_routes(options)
        self.assertEqual(result.baseline.duration_s, 45 * 60)
        self.assertEqual(result.alternative.duration_s, 38 * 60)
        self.assertIn("1.4 km 정체", render_sample("샘플", options))

    def test_tmap_traffic_coverage_and_small_detour_saving(self):
        options = decode_tmap(fixture("tmap_seoul_yeouido.json"))
        self.assertAlmostEqual(options.routes[0].traffic_coverage, 5000 / 9200)
        report = render_sample("샘플", options)
        self.assertIn("5 km 지체", report)
        self.assertIn("우회 권장 기준 미달", report)

    def test_tmap_multiple_spans_preserve_geometry_distance_and_unknown_gaps(self):
        points = [[0, y] for y in (0, 1, 3, 4, 5, 6, 7)]
        traffic = [[1, 2, 4, 9], [2, 3, 1, 45], [4, 5, 99, 20]]
        segments = decode_line({"coordinates": points, "traffic": traffic}, {"distance": 701})
        U = TrafficState.UNKNOWN
        self.assertEqual([s.state for s in segments], [U, TrafficState.CONGESTED, TrafficState.FREE, U, U, U])
        self.assertEqual([s.speed_kph for s in segments], [None, 9, 45, None, None, None])
        self.assertEqual([s.distance_m for s in segments], [100, 200, 101, 100, 100, 100])
        for index, segment in enumerate(segments):
            self.assertEqual(segment.vertices, tuple(map(tuple, points[index:index + 2])))

    def test_tmap_ambiguous_spans_do_not_create_known_coverage(self):
        points = [[0, 0], [0, 1], [0, 2]]
        for rows in ([], [[0, 1, 4, 9], [0, 2, 1, 30]], [[0, 3, 4, 9]], [[0, 2, 1]]):
            with self.subTest(rows=rows):
                segment, = decode_line({"coordinates": points, "traffic": rows}, {"distance": 125})
                self.assertEqual(segment.state, TrafficState.UNKNOWN)
                self.assertEqual(segment.vertices, tuple(map(tuple, points)))
                self.assertEqual(segment.distance_m, 125)

    def test_cli_shows_each_provider_for_both_cases(self):
        output = subprocess.check_output(
            [sys.executable, "-X", "utf8", "-B", str(FIXTURES.parent / "traffic_check.py")],
            encoding="utf-8",
        )
        providers = ("카카오모빌리티", "네이버 지도", "티맵")
        for case in ("수원역 → 판교역", "서울시청 → 여의도공원"):
            for provider in providers:
                with self.subTest(case=case, provider=provider):
                    self.assertIn(f"[합성 샘플 · {provider}] {case}", output)


if __name__ == "__main__":
    unittest.main()
