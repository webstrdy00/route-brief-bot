import json
import re
import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from live_trip import resolve_live_trip
from local_gazetteer import NamedPoint
from offline_trip import SEOUL, SUWON, parse_trip


KEYS = {"KAKAO_REST_API_KEY": "test-local-only"}


def keyword(name="중앙역", address="경기 안산시 예시로 1", x="126.84", poi="1234"):
    return {"id": poi, "place_name": name, "road_address_name": address, "address_name": "",
            "x": x, "y": "37.31"}


def response(*rows, total=None, is_end=True):
    meta = {"total_count": len(rows) if total is None else total, "is_end": is_end}
    return 200, json.dumps({"meta": meta, "documents": list(rows)}, ensure_ascii=False).encode()


class LivePlaceTests(unittest.TestCase):
    def test_alias_coordinate_and_waypoint_order_do_not_read_keys_or_call_local(self):
        wire = Mock()
        with patch("live_trip.project_keys") as keys, patch("live_trip.search_places") as search:
            trip = resolve_live_trip("수원역(KTX)에서 서울특별시청까지 지금 막혀?", via=["127.12, 37.23", "판교역"],
                                     transport=wire)
        self.assertEqual(trip.origin, SUWON)
        self.assertEqual(trip.destination, SEOUL)
        self.assertEqual(trip.waypoints[0].position, (127.12, 37.23))
        self.assertEqual(trip.title, "수원역 → 확정 경유지 1 → 판교역 → 서울시청")
        keys.assert_not_called()
        search.assert_not_called()
        wire.assert_not_called()

    def test_reversed_alias_pair_is_only_valid_for_live(self):
        self.assertEqual(resolve_live_trip("판교역 -> 수원역").destination, SUWON)
        with self.assertRaisesRegex(ValueError, "지원 경로"):
            parse_trip("판교역 -> 수원역")
        with self.assertRaisesRegex(ValueError, "지원 장소"):
            parse_trip("127.1,37.2 → 수원역")

    def test_invalid_coordinates_and_extra_separators_never_initiate_search_for_either_endpoint(self):
        wire = Mock()
        cases = ["127.1,", ",37.2", "nan, 37", "128,37,12", "127.42 37.12", "37,127", "127,40",
                 "127;37", "--", "140,37", "판교역 -> 수원역", "127.5/37.2", " "]
        for bad in cases:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve_live_trip("미등록역 → " + bad, transport=wire, credentials=KEYS)
        wire.assert_not_called()

    def test_waypoint_shape_count_and_adjacent_positions(self):
        wire = Mock()
        for via in ([""], ["판교역 → 서울시청"], ["수원역"] * 6, ["판교역", "127.1114,37.3948"], "판교역"):
            with self.subTest(via=via), self.assertRaises(ValueError):
                resolve_live_trip("수원역 -> 서울시청", via=via, transport=wire, credentials=KEYS)
        with self.assertRaisesRegex(ValueError, "위치가 같"):
            resolve_live_trip("수원역 -> 127.0003,37.2657", transport=wire)
        self.assertEqual(resolve_live_trip("수원역 -> 수원역", via=["서울시청"], transport=wire).waypoints, (SEOUL,))
        wire.assert_not_called()

    def test_address_and_keyword_use_separate_fixed_endpoints_and_address_never_becomes_title(self):
        address = "서울 중구 세종대로 110"
        wire = Mock(side_effect=[response({"address_name": address, "x": "126.98", "y": "37.57"}),
                                 response(keyword())])
        with patch("live_trip.project_keys", return_value=KEYS) as keys:
            trip = resolve_live_trip(address + " → 중앙역", transport=wire, place_source="kakao")
        keys.assert_called_once_with()
        self.assertEqual(trip.title, "확정 출발지 → 중앙역")
        self.assertEqual(trip.origin.position, (126.98, 37.57))
        self.assertEqual(trip.destination.position, (126.84, 37.31))
        for call, kind, q in zip(wire.call_args_list, ("address", "keyword"), (address, "중앙역")):
            req, timeout = call.args
            uri = urlsplit(req.full_url)
            self.assertEqual((uri.scheme, uri.netloc, uri.path), ("https", "dapi.kakao.com", f"/v2/local/search/{kind}.json"))
            params = parse_qs(uri.query)
            self.assertEqual(params["query"], [q])
            if kind == "address":
                self.assertEqual(params["analyze_type"], ["exact"])
            self.assertNotIn(KEYS["KAKAO_REST_API_KEY"], req.full_url)
            self.assertEqual(req.get_header("Authorization"), "KakaoAK test-local-only")
            self.assertLessEqual(timeout, 5)

    def test_keyword_selection_survives_reorder_but_not_location_or_role_or_query_change(self):
        one, two = keyword(), keyword(address="부산 중구 예시로 2", x="129.03", poi="5678")
        wire = Mock(return_value=response(one, two))
        def resolve(text, **opts):
            return resolve_live_trip(text, transport=wire, credentials=KEYS, place_source="kakao", **opts)
        with self.assertRaises(ValueError) as prompt:
            resolve("중앙역 → 수원역")
        choices = re.findall(r"--origin-choice ([a-f0-9]{16})", str(prompt.exception))
        self.assertEqual(len(choices), 2)
        self.assertIn("2. 중앙역 · 부산 중구 예시로 2", str(prompt.exception))
        self.assertNotIn("129.03", str(prompt.exception))
        token = choices[1]
        wire.return_value = response(two, one)
        self.assertEqual(resolve("중앙역 → 수원역", origin_choice=token).origin.position, (129.03, 37.31))
        for text, opts in (("중앙 → 수원역", {"origin_choice": token}), ("수원역 → 중앙역", {"destination_choice": token})):
            with self.assertRaisesRegex(ValueError, "일치하지"):
                resolve(text, **opts)
        wire.return_value = response(dict(two, x="129.01"))
        with self.assertRaisesRegex(ValueError, "일치하지"):
            resolve("중앙역 → 수원역", origin_choice=token)
        with self.assertRaisesRegex(ValueError, "선택 코드"):
            resolve("중앙역 → 수원역", origin_choice="2")

    def test_partial_page_is_not_unique_and_ambiguous_via_gives_bounded_options(self):
        rows = [keyword(name=f"박물관 {i}", poi=str(i)) for i in range(7)]
        wire = Mock(return_value=response(rows[0], total=7, is_end=False))
        with self.assertRaisesRegex(ValueError, "--destination-choice"):
            resolve_live_trip("서울시청 → 중앙역", transport=wire, credentials=KEYS, place_source="kakao")
        wire.return_value = response(*rows, total=7)
        with self.assertRaises(ValueError) as prompt:
            resolve_live_trip("수원역 → 판교역", via=["박물관"], transport=wire, credentials=KEYS, place_source="kakao")
        self.assertRegex(str(prompt.exception), r"--via-choice 1:[a-f0-9]{16}")
        self.assertEqual(len(re.findall(r"^\d+\. ", str(prompt.exception), re.M)), 5)
        self.assertNotIn("--origin-choice", str(prompt.exception))

    def test_project_key_is_required_and_transport_and_decode_errors_are_private(self):
        wire = Mock(side_effect=OSError("private query 127.1234 authorization-secret"))
        with patch("live_trip.project_keys", return_value={}), self.assertRaisesRegex(ValueError, "설정 없음"):
            resolve_live_trip("미등록역 → 판교역", transport=wire, place_source="kakao")
        wire.assert_not_called()
        with self.assertRaisesRegex(ValueError, "연결하지") as error:
            resolve_live_trip("미등록역 → 판교역", transport=wire, credentials=KEYS, place_source="kakao")
        self.assertNotIn("private", str(error.exception))
        for wire_response, reason in (((401, b"private"), "인증"), ((429, b"private"), "한도"), (response(), "결과가 없"),
                                      ((200, b"private"), "응답"), (response(dict(keyword(), x="nan")), "응답"),
                                      (response(keyword(name="비공개 127.1234,37.456")), "응답"),
                                      (response(keyword(name=KEYS["KAKAO_REST_API_KEY"])), "응답")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason) as error:
                resolve_live_trip("미등록역 → 판교역", transport=Mock(return_value=wire_response),
                                  credentials=KEYS, place_source="kakao")
            self.assertNotIn("127.1234", str(error.exception))
            self.assertNotIn(KEYS["KAKAO_REST_API_KEY"], str(error.exception))

    def test_default_source_does_not_send_unknown_name_or_address_to_any_provider(self):
        wire = Mock()
        with patch("live_trip.project_keys") as keys, patch("live_trip.search_places", return_value=(0, ())) as search:
            for private in ("없는 시설명", "예시대로 129"):
                with self.assertRaisesRegex(ValueError, "경도,위도") as prompt:
                    resolve_live_trip(private + " → 판교역", transport=wire)
                self.assertNotIn(private, str(prompt.exception))
                self.assertIn("--place-source tmap", str(prompt.exception))
                search.assert_called_with(private)
            with self.assertRaisesRegex(ValueError, "--place-source"):
                resolve_live_trip("수원역 → 판교역", place_source="auto", transport=wire)
        keys.assert_not_called()
        wire.assert_not_called()

    def test_tmap_address_and_poi_requests_prefer_entry_points_not_centers(self):
        address = "부산광역시 연제구 중앙대로 1001"
        row = dict(newMatchFlag="N51", remainder="", city_do="부산광역시", gu_gun="연제구",
                   newRoadName="중앙대로", newBuildingIndex="1001", newLon="129.1", newLat="35.1",
                   newLonEntr="129.2", newLatEntr="35.2")
        poi = dict(id="123", name="예시공원", frontLon="128.3", frontLat="35.3", noorLon="128.1", noorLat="35.1",
                   upperAddrName="경남", middleAddrName="예시군", lowerAddrName="예시면")
        def reply(**payload):
            return 200, json.dumps(payload).encode()
        wire = Mock(side_effect=[reply(coordinateInfo={"totalCount": "1", "coordinate": [row]}),
                                 reply(searchPoiInfo={"totalCount": "1", "pois": {"poi": [poi]}})])
        opts = dict(place_source="tmap", transport=wire, credentials={"TMAP_APP_KEY": "test-private-app-key"})
        trip = resolve_live_trip(address + " → 예시공원", **opts)
        self.assertEqual(trip.title, "확정 출발지 → 예시공원")
        self.assertEqual(trip.origin.position, (129.2, 35.2))
        self.assertEqual(trip.destination.position, (128.3, 35.3))
        for call, path, field, term in zip(wire.call_args_list, ("geo/fullAddrGeo", "pois"),
                                          ("fullAddr", "searchKeyword"), (address, "예시공원")):
            req, timeout = call.args
            url = urlsplit(req.full_url)
            self.assertEqual((url.scheme, url.netloc, url.path), ("https", "apis.openapi.sk.com", "/tmap/" + path))
            self.assertEqual(req.get_header("Appkey"), "test-private-app-key")
            self.assertNotIn("test-private", req.full_url)
            params = parse_qs(url.query)
            self.assertEqual(params[field], [term])
            self.assertEqual(params["coordType" if field == "fullAddr" else "resCoordType"], ["WGS84GEO"])
            self.assertEqual(params["count"], ["5"])
        for uncertain in (dict(row, newMatchFlag="N52"), dict(row, remainder="비공개 나머지")):
            wire.side_effect = None
            wire.return_value = reply(coordinateInfo={"totalCount": 1, "coordinate": [uncertain]})
            with self.assertRaisesRegex(ValueError, "정확 일치 미확인") as prompt:
                resolve_live_trip(address + " → 수원역", **opts)
            self.assertNotIn("비공개", str(prompt.exception))

    def test_tmap_unique_fuzzy_poi_requires_choice_at_that_waypoint_and_rejects_stale_selection(self):
        poi = dict(id="1234", name="예시 중앙 공원", upperAddrName="충북", middleAddrName="예시군",
                   noorLon="127.1", noorLat="36.1", frontLon="", frontLat="")
        def response_for(row):
            return 200, json.dumps({"searchPoiInfo": {"totalCount": "1", "pois": {"poi": [row]}}}).encode()
        wire = Mock(return_value=response_for(poi))
        opts = dict(place_source="tmap", transport=wire, credentials={"TMAP_APP_KEY": "synthetic"})
        def resolve(**choices):
            return resolve_live_trip("서울시청 → 수원역", via=["판교역", "중앙공원"], **choices, **opts)
        for invalid in ({0: "0" * 16}, {3: "0" * 16}, {True: "0" * 16}, {2: None}, {1: "0" * 16}, {2: "bad"}):
            with self.assertRaisesRegex(ValueError, "--via-choice"):
                resolve(via_choices=invalid)
        wire.assert_not_called()
        with self.assertRaisesRegex(ValueError, "--via-choice 2:") as prompt:
            resolve()
        token = re.search(r"--via-choice 2:([0-9a-f]{16})", str(prompt.exception))[1]
        self.assertEqual(resolve(via_choices={2: token}).waypoints[1].position, (127.1, 36.1))
        with self.assertRaisesRegex(ValueError, "일치하지"):
            resolve_live_trip("서울시청 → 수원역", via=["중앙공원"], via_choices={1: token}, **opts)
        wire.return_value = response_for(dict(poi, noorLon="127.2"))
        with self.assertRaisesRegex(ValueError, "일치하지"):
            resolve(via_choices={2: token})

    def test_tmap_rejects_untrusted_fields_and_never_sends_contact_or_user_secret(self):
        keys = {"TMAP_APP_KEY": "test-private"}
        wire = Mock()
        for term in ("예시 test-private", "https://private.example", "예시 010-1234-5678"):
            with self.assertRaisesRegex(ValueError, "검색하지"):
                resolve_live_trip(term + " → 수원역", place_source="tmap", transport=wire, credentials=keys)
        with self.assertRaisesRegex(ValueError, "설정 없음"):
            resolve_live_trip("예시역 → 수원역", place_source="tmap", transport=wire, credentials={})
        wire.assert_not_called()
        for result, expected in (((403, b"test-private"), "권한"), ((200, b"[]"), "응답"),
                                 ((200, b'{"searchPoiInfo":{"totalCount":"1","pois":{}}}'), "응답")):
            wire.return_value = result
            with self.assertRaisesRegex(ValueError, expected) as error:
                resolve_live_trip("예시역 → 수원역", place_source="tmap", transport=wire, credentials=keys)
            self.assertNotIn("test-private", str(error.exception))

    def test_default_candidates_include_region_feature_and_id_while_selection_binds_to_point(self):
        one = NamedPoint(19, "동명역", "가도", "RSTN", (128.2, 37.9))
        two = NamedPoint(29, "동명역", "나도", "RSTP", (129.5, 37.1))
        wire = Mock()
        with patch("live_trip.search_places", return_value=(2, (one, two))) as search:
            with self.assertRaises(ValueError) as prompt:
                resolve_live_trip("동명역 → 수원역", transport=wire)
            self.assertIn("2. 동명역 · 나도 · RSTP · GeoNames:29", str(prompt.exception))
            self.assertNotIn("129.5", str(prompt.exception))
            codes = re.findall(r"--origin-choice ([a-f0-9]{16})", str(prompt.exception))
            search.return_value = (2, (two, one))
            trip = resolve_live_trip("동명역 → 수원역", origin_choice=codes[1], transport=wire)
            self.assertEqual(trip.origin.position, two.position)
            with self.assertRaisesRegex(ValueError, "해당 --via에 표시된 GeoNames:번호"):
                resolve_live_trip("판교역 → 수원역", via=["동명역"], transport=wire)
            search.return_value = (1, (one,))
            with self.assertRaisesRegex(ValueError, "일치하지"):
                resolve_live_trip("동명역 → 수원역", origin_choice=codes[1], transport=wire)
        wire.assert_not_called()
