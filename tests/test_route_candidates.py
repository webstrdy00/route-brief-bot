import json
import unittest
from pathlib import Path

from route_candidates import OptionResult, ProviderResult, RouteMember, group_candidates, normalize_provider
from traffic_routes import Route, Segment, TrafficState


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def segment(name, *points):
    return Segment(name, 1000, TrafficState.FREE, 42, points)


def member(provider, *segments, role="recommended", seconds=600, option="default"):
    return RouteMember(provider, option, role, Route(seconds, 5000, 0, segments), 2.0)


def result(provider, *members):
    return ProviderResult(provider, "ok", members, (), 2.0)


class NormalizeProviderTests(unittest.TestCase):
    def test_each_provider_preserves_options_and_route_details(self):
        cases = (
            ("kakao", "suwon_pangyo.json", ("RECOMMEND", "alternative"), 2880, 28000, 0),
            ("naver", "naver_suwon_pangyo.json", ("traoptimal", "trafast"), 2640, 27600, 1000),
            ("tmap", "tmap_suwon_pangyo.json", ("0", "2"), 2700, 27400, 800),
        )
        for provider, filename, options, seconds, meters, fee in cases:
            with self.subTest(provider=provider):
                normalized = normalize_provider(provider, fixture(filename), received_at=3.0)
                recommended, alternate = normalized.routes
                self.assertEqual(normalized.status, "ok")
                self.assertEqual(tuple(option.option for option in normalized.options), options)
                self.assertEqual((recommended.role, alternate.role), ("recommended", "alternative"))
                self.assertEqual(recommended.route.duration_s, seconds)
                self.assertEqual(recommended.route.distance_m, meters)
                self.assertEqual(recommended.route.toll_krw, fee)
                self.assertEqual(recommended.received_at, 3.0)
                self.assertEqual(recommended.path[0], (127.0003, 37.2657))
                self.assertEqual(recommended.path[-1], (127.1114, 37.3948))

    def test_tmap_minimum_time_stays_alternative_when_recommended_fails(self):
        payload = fixture("tmap_suwon_pangyo.json")
        fastest = payload["responses"][1]
        payload["responses"] = [{"searchOption": 0, "status": "auth_failed"}, fastest]
        fastest["received_at"] = 2.0
        normalized = normalize_provider("tmap", payload, received_at=4.0)
        self.assertEqual(normalized.status, "ok")
        self.assertEqual(normalized.options, (OptionResult("0", "auth_failed"), OptionResult("2", "ok")))
        self.assertEqual(tuple(route.role for route in normalized.routes), ("alternative",))
        self.assertEqual(normalized.routes[0].received_at, 2.0)

    def test_tmap_keeps_recommendation_when_alternative_fails(self):
        payload = fixture("tmap_suwon_pangyo.json")
        payload["responses"][1] = {"searchOption": 2, "response": {"status": "timeout"}}
        normalized = normalize_provider("tmap", payload, received_at=3.0)
        self.assertEqual(normalized.options[1], OptionResult("2", "timeout"))
        self.assertEqual(tuple(route.role for route in normalized.routes), ("recommended",))

    def test_tmap_rejects_options_outside_the_offline_request(self):
        payload = fixture("tmap_suwon_pangyo.json")
        payload["responses"][1]["searchOption"] = 1
        normalized = normalize_provider("tmap", payload, received_at=3.0)
        self.assertEqual(normalized.options[1], OptionResult("unknown", "invalid_response"))
        self.assertEqual(tuple(route.role for route in normalized.routes), ("recommended",))

    def test_naver_missing_recommendation_preserves_option_identity(self):
        payload = fixture("naver_suwon_pangyo.json")
        del payload["route"]["traoptimal"]
        normalized = normalize_provider("naver", payload, received_at=3.0)
        self.assertEqual(normalized.options[0], OptionResult("traoptimal", "no_route"))
        self.assertEqual(normalized.routes[0].role, "alternative")
        self.assertEqual(normalized.routes[0].option, "trafast")

    def test_kakao_first_failure_does_not_promote_a_later_route(self):
        payload = fixture("suwon_pangyo.json")
        payload["routes"][0] = {"result_code": 105}
        normalized = normalize_provider("kakao", payload, received_at=3.0)
        self.assertEqual(normalized.options[0], OptionResult("RECOMMEND", "no_route", 105))
        self.assertEqual(normalized.routes[0].role, "alternative")

    def test_failure_status_and_malformed_response_are_distinct(self):
        for provider in ("kakao", "naver", "tmap"):
            with self.subTest(provider=provider):
                self.assertEqual(normalize_provider(provider, {"status": "timeout"}, received_at=6.0).status, "timeout")
                self.assertEqual(normalize_provider(provider, None, received_at=6.0).status, "invalid_response")


class GroupCandidatesTests(unittest.TestCase):
    start = (127.0, 37.0)
    mid = (127.1, 37.1)
    end = (127.2, 37.2)

    def test_same_ordered_geometry_keeps_both_sources_without_averaging(self):
        kakao = member("kakao", segment("간선도로", self.start, self.mid, self.end), seconds=620)
        naver = member("naver", segment("", self.start, self.mid), segment("간선도로", self.mid, self.end), seconds=660)
        candidates = group_candidates((result("naver", naver), result("kakao", kakao)))
        self.assertEqual(tuple(candidate.id for candidate in candidates), ("A",))
        self.assertEqual(candidates[0].path, (self.start, self.mid, self.end))
        self.assertEqual(candidates[0].label, "간선도로")
        self.assertEqual(tuple((m.provider, m.route.duration_s) for m in candidates[0].members), (("kakao", 620), ("naver", 660)))

    def test_direction_parallel_geometry_and_conflicting_road_identity_stay_separate(self):
        first = member("kakao", segment("간선도로", self.start, self.mid, self.end))
        reverse = member("naver", segment("간선도로", self.end, self.mid, self.start))
        parallel = member("naver", segment("간선도로", self.start, (127.10002, 37.1), self.end))
        upper = member("naver", segment("고가도로", self.start, self.mid, self.end))
        for other in (reverse, parallel, upper):
            with self.subTest(option=other):
                candidates = group_candidates((result("kakao", first), result("naver", other)))
                self.assertEqual(len(candidates), 2)

    def test_geometry_gap_does_not_become_a_road_or_group(self):
        segments = (segment("본선", self.start, self.mid), segment("연결로", (127.15, 37.15), self.end))
        first, second = member("kakao", *segments), member("naver", *segments)
        candidates = group_candidates((result("kakao", first), result("naver", second)))
        self.assertEqual(len(candidates), 2)
        self.assertEqual(candidates[0].path, ())

    def test_provider_order_and_all_alternatives_survive_arrival_order(self):
        kakao = member("kakao", segment("첫 추천", self.start, (127.15, 37.0), self.end), seconds=1200)
        naver = member("naver", segment("둘째 추천", self.start, (127.1, 37.0), self.end), seconds=1000)
        tmap = member("tmap", segment("셋째 추천", self.start, (127.05, 37.0), self.end), seconds=1100)
        alternate = member("kakao", segment("대안", self.start, self.end), role="alternative", seconds=650)
        results = (result("tmap", tmap), result("naver", naver), result("kakao", alternate, kakao))
        candidates = group_candidates(iter(results))
        self.assertEqual(tuple(c.id for c in candidates), ("A", "B", "C", "D"))
        self.assertEqual(tuple(c.members[0] for c in candidates), (kakao, naver, tmap, alternate))
        self.assertEqual(group_candidates(reversed(results)), candidates)

    def test_a_group_is_completed_even_when_an_alternative_arrives_last(self):
        kakao = member("kakao", segment("공통도로", self.start, self.mid, self.end))
        naver = member("naver", segment("네이버 기본", self.start, (127.15, 37.0), self.end))
        naver_alt = member("naver", segment("공통도로", self.start, self.mid, self.end), role="alternative", seconds=620)
        candidates = group_candidates((result("kakao", kakao), result("naver", naver, naver_alt)))
        self.assertEqual(candidates[0].members, (kakao, naver_alt))

    def test_more_than_twenty_six_groups_keep_distinct_letter_ids(self):
        members = [member("kakao", segment(f"선택지 {i}", self.start, self.end), role="alternative") for i in range(28)]
        candidates = group_candidates((result("kakao", *members),))
        self.assertEqual(tuple(c.id for c in candidates[25:]), ("Z", "AA", "AB"))
        self.assertEqual(len({c.id for c in candidates}), 28)


if __name__ == "__main__":
    unittest.main()
