import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import URLError
from urllib.parse import parse_qs, quote, urlsplit
from urllib.request import Request

from live_routes import RouteConfigError, make_live_jobs
from offline_trip import TRIPS
from route_candidates import ProviderResult


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
KEYS = {
    "KAKAO_REST_API_KEY": "test-kakao-key",
    "NAVER_MAPS_CLIENT_ID": "test-naver-id",
    "NAVER_MAPS_CLIENT_SECRET": "test-naver-secret",
    "TMAP_APP_KEY": "test-tmap-key",
}
ENDPOINTS = {
    "kakao": ("apis-navi.kakaomobility.com", "/v1/directions"),
    "naver": ("maps.apigw.ntruss.com", "/map-direction/v1/driving"),
    "tmap": ("apis.openapi.sk.com", "/tmap/routes"),
}
AUTH_HEADERS = {
    "kakao": {"authorization": "KakaoAK test-kakao-key"},
    "naver": {"x-ncp-apigw-api-key-id": "test-naver-id", "x-ncp-apigw-api-key": "test-naver-secret"},
    "tmap": {"appkey": "test-tmap-key"},
}
# Approximate map points in api/*_directions.http, in longitude, latitude order.
POINTS = {
    "suwon_pangyo": ((127.0003, 37.2657), (127.1114, 37.3948)),
    "seoul_yeouido": ((126.9770, 37.5665), (126.9261, 37.5260)),
}


def response_bodies(trip):
    bodies = {
        "kakao": (FIXTURES / f"{trip.key}.json").read_bytes(),
        "naver": (FIXTURES / f"naver_{trip.key}.json").read_bytes(),
    }
    # The paired fixture is two separate HTTP responses, not one wire payload.
    for entry in json.loads((FIXTURES / f"tmap_{trip.key}.json").read_bytes())["responses"]:
        bodies[f"tmap:{entry['searchOption']}"] = json.dumps(entry["response"], ensure_ascii=False).encode()
    return bodies


class FakeTransport:
    def __init__(self):
        self.calls = []
        self.timestamp = 1_712_345_678.25
        self.response = None

    def __call__(self, request, timeout):
        self.calls.append((request, timeout))
        self.timestamp += 0.75
        if isinstance(self.response, Exception):
            raise self.response
        return self.response

    def now(self):
        return self.timestamp


class LiveRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_all_jobs_send_the_same_ordered_waypoints(self):
        stops = (TRIPS[1].destination, TRIPS[1].origin)
        trip = replace(TRIPS[0], waypoints=stops)
        expected = [f"{x},{y}" for x, y in (p.position for p in stops)]
        wire = FakeTransport()
        wire.response = (200, b"{}")
        for name, job in make_live_jobs(trip, environ=KEYS, transport=wire).items():
            with self.subTest(job=name):
                await job()
                request, _ = wire.calls[-1]
                if name.startswith("tmap:"):
                    actual = json.loads(request.data)["passList"].split("_")
                else:
                    actual = parse_qs(urlsplit(request.full_url).query)["waypoints"][0].split("|")
                self.assertEqual(actual, expected)

    async def test_missing_local_file_never_uses_global_credentials(self):
        wire = FakeTransport()
        with TemporaryDirectory() as tmp, patch("live_routes.PROJECT_KEYS", Path(tmp) / "missing.json"), patch.dict(os.environ, KEYS):
            for job in make_live_jobs(TRIPS[0], transport=wire).values():
                self.assertEqual((await job()).status, "not_configured")
        self.assertFalse(wire.calls)

    async def test_local_key_is_used_without_exporting_or_inheriting_other_keys(self):
        wire = FakeTransport()
        wire.response = (200, b'{"routes":[]}')
        with TemporaryDirectory() as tmp, patch.dict(os.environ, KEYS):
            config = Path(tmp) / "routes.local.json"
            config.write_text('{"KAKAO_REST_API_KEY":"local-only"}', encoding="utf-8-sig")
            with patch("live_routes.PROJECT_KEYS", config):
                jobs = make_live_jobs(TRIPS[0], transport=wire)
                self.assertEqual((await jobs["kakao"]()).status, "no_route")
                self.assertEqual((await jobs["naver"]()).status, "not_configured")
            self.assertEqual(os.environ["KAKAO_REST_API_KEY"], KEYS["KAKAO_REST_API_KEY"])
        (request, _), = wire.calls
        self.assertEqual(request.get_header("Authorization"), "KakaoAK local-only")

    def test_invalid_configuration_fails_without_echoing_values(self):
        with TemporaryDirectory() as tmp:
            config = Path(tmp) / "routes.local.json"
            with patch("live_routes.PROJECT_KEYS", config):
                for text in ("secret-marker", '{"wrong":"secret-marker"}', '{"TMAP_APP_KEY":["secret-marker"]}'):
                    config.write_text(text, encoding="utf-8")
                    with self.assertRaises(RouteConfigError) as error:
                        make_live_jobs(TRIPS[0])
                    self.assertNotIn("secret-marker", str(error.exception))

    def assert_request(self, job, request, trip):
        self.assertIsInstance(request, Request)
        provider = job.split(":")[0]
        url = urlsplit(request.full_url)
        self.assertEqual(url.scheme, "https")
        self.assertEqual((url.netloc, url.path), ENDPOINTS[provider])
        headers = {name.lower(): value for name, value in request.header_items()}
        auth_names = {name for auth in AUTH_HEADERS.values() for name in auth}
        self.assertEqual({k: v for k, v in headers.items() if k in auth_names}, AUTH_HEADERS[provider])
        self.assertEqual(headers["accept"], "application/json")
        query = parse_qs(url.query, keep_blank_values=True)
        start, end = POINTS[trip.key]
        if provider == "tmap":
            self.assertEqual(request.get_method(), "POST")
            self.assertEqual(query, {"version": ["1"]})
            self.assertEqual(headers["content-type"].split(";")[0].strip().lower(), "application/json")
            self.assertEqual(json.loads(request.data), {
                "startX": start[0], "startY": start[1], "endX": end[0], "endY": end[1],
                "startName": quote(trip.origin.name), "endName": quote(trip.destination.name),
                "reqCoordType": "WGS84GEO", "resCoordType": "WGS84GEO", "carType": 1,
                "searchOption": int(job.split(":")[1]), "totalValue": 1, "trafficInfo": "Y",
            })
        else:
            self.assertEqual(request.get_method(), "GET")
            self.assertIsNone(request.data)
            if provider == "kakao":
                coordinate_keys = ("origin", "destination")
                options = {"alternatives": ["true"], "summary": ["false"], "roadevent": ["0"], "priority": ["RECOMMEND"]}
            else:
                coordinate_keys = ("start", "goal")
                options = {"cartype": ["1"], "option": ["traoptimal:trafast"]}
            for name, point in zip(coordinate_keys, (start, end)):
                coordinate, = query.pop(name)
                self.assertEqual(tuple(map(float, coordinate.split(","))), point)
            self.assertEqual(query, options)

    async def test_each_job_sends_one_documented_request_and_dates_its_own_routes(self):
        for trip in TRIPS:
            wire = FakeTransport()
            jobs = make_live_jobs(trip, environ=KEYS, transport=wire, now=wire.now)
            self.assertEqual(set(jobs), {"kakao", "naver", "tmap:0", "tmap:2"})
            self.assertEqual(wire.calls, [])
            for job, body in response_bodies(trip).items():
                with self.subTest(trip=trip.key, job=job):
                    wire.response = (200, body)
                    wire.calls.clear()
                    result = await jobs[job]()
                    self.assertEqual(len(wire.calls), 1)
                    request, timeout = wire.calls[0]
                    self.assertGreater(timeout, 0)
                    self.assert_request(job, request, trip)
                    self.assertIsInstance(result, ProviderResult)
                    self.assertEqual((result.provider, result.status), (job.split(":")[0], "ok"))
                    self.assertEqual(result.received_at, wire.now())
                    self.assertTrue(result.routes)
                    for member in result.routes:
                        self.assertEqual((member.provider, member.received_at), (result.provider, wire.now()))
                    if job.startswith("tmap:"):
                        option = job.split(":")[1]
                        self.assertEqual([(o.option, o.status) for o in result.options], [(option, "ok")])
                        member, = result.routes
                        self.assertEqual((member.option, member.role), (option, "recommended" if option == "0" else "alternative"))
                        summary = json.loads(body)["features"][0]["properties"]
                        self.assertEqual((member.route.duration_s, member.route.distance_m, member.route.toll_krw),
                                         (summary["totalTime"], summary["totalDistance"], summary["totalFare"]))
                    elif trip.key == "suwon_pangyo":
                        expected = ([("RECOMMEND", 2880), ("alternative", 2340)] if job == "kakao" else
                                    [("traoptimal", 2640), ("trafast", 2280)])
                        self.assertEqual([(m.option, m.route.duration_s) for m in result.routes], expected)

    async def test_unconfigured_jobs_make_no_request_but_configured_jobs_still_run(self):
        trip = TRIPS[0]
        bodies = response_bodies(trip)
        for omitted, unavailable in (
            (set(KEYS), set(bodies)),
            ({"KAKAO_REST_API_KEY"}, {"kakao"}),
            ({"NAVER_MAPS_CLIENT_ID"}, {"naver"}),
            ({"NAVER_MAPS_CLIENT_SECRET"}, {"naver"}),
            ({"TMAP_APP_KEY"}, {"tmap:0", "tmap:2"}),
        ):
            environ = {k: v for k, v in KEYS.items() if k not in omitted}
            wire = FakeTransport()
            jobs = make_live_jobs(trip, environ=environ, transport=wire, now=wire.now)
            for job, body in bodies.items():
                with self.subTest(omitted=omitted, job=job):
                    wire.response = (200, body)
                    wire.calls.clear()
                    result = await jobs[job]()
                    if job in unavailable:
                        self.assertEqual(result.status, "not_configured")
                        self.assertFalse(result.routes)
                        self.assertEqual(wire.calls, [])
                        if job.startswith("tmap:"):
                            self.assertEqual([(o.option, o.status) for o in result.options],
                                             [(job.split(":")[1], "not_configured")])
                    else:
                        self.assertEqual(result.status, "ok")
                        self.assertEqual(len(wire.calls), 1)

    async def test_http_transport_and_payload_failures_remain_distinct(self):
        wire = FakeTransport()
        jobs = make_live_jobs(TRIPS[0], environ=KEYS, transport=wire, now=wire.now)
        for job, response, status in (
            ("kakao", (401, b""), "auth_failed"),
            ("naver", (403, b"permission denied"), "auth_failed"),
            ("tmap:2", (429, b""), "rate_limited"),
            ("naver", (503, b"{}"), "failed"),
            ("tmap:0", (504, b""), "timeout"),
            ("kakao", TimeoutError(), "timeout"),
            ("naver", URLError(TimeoutError()), "timeout"),
            ("naver", ConnectionResetError(), "failed"),
            ("kakao", (200, b"not JSON"), "invalid_response"),
            ("naver", (200, b"{}"), "invalid_response"),
            ("tmap:2", (200, b"[]"), "invalid_response"),
            ("tmap:0", (200, b""), "invalid_response"),
            ("kakao", (200, b'{"routes":[]}'), "no_route"),
            ("naver", (200, b'{"code":0,"route":{"traoptimal":[],"trafast":[]}}'), "no_route"),
            ("naver", (400, b'{"code":3}'), "no_route"),
            ("tmap:0", (204, b""), "no_route"),
            ("tmap:2", (200, b'{"type":"FeatureCollection","features":[]}'), "no_route"),
        ):
            with self.subTest(job=job, response=response):
                wire.response = response
                wire.calls.clear()
                result = await jobs[job]()
                self.assertEqual(len(wire.calls), 1)
                self.assertEqual((result.provider, result.status), (job.split(":")[0], status))
                self.assertFalse(result.routes)
                if job.startswith("tmap:"):
                    self.assertEqual([(o.option, o.status) for o in result.options], [(job.split(":")[1], status)])

    async def test_default_transport_does_not_forward_credentials_on_redirect(self):
        with patch("live_routes.HTTPSConnection") as connect:
            connection = connect.return_value
            response = connection.getresponse.return_value.__enter__.return_value
            response.status = 302
            response.getheader.return_value = "https://unexpected.example/"
            result = await make_live_jobs(TRIPS[0], environ=KEYS)["naver"]()
        self.assertNotEqual(result.status, "ok")
        connect.assert_called_once()
        self.assertEqual(connect.call_args.args[0], ENDPOINTS["naver"][0])
        connection.request.assert_called_once()
        method, path, data, headers = connection.request.call_args.args
        self.assertEqual((method, urlsplit(path).path, data), ("GET", ENDPOINTS["naver"][1], None))
        self.assertEqual({k.lower(): v for k, v in headers.items()}["x-ncp-apigw-api-key"], KEYS["NAVER_MAPS_CLIENT_SECRET"])
        connection.close.assert_called_once()

    async def test_tmap_minimum_time_remains_an_alternative_when_recommendation_fails(self):
        trip = TRIPS[0]
        wire = FakeTransport()
        jobs = make_live_jobs(trip, environ=KEYS, transport=wire, now=wire.now)
        wire.response = (200, response_bodies(trip)["tmap:2"])
        fastest = await jobs["tmap:2"]()
        first_arrival = wire.now()
        wire.response = (429, b"")
        recommended = await jobs["tmap:0"]()
        self.assertEqual(len(wire.calls), 2)
        self.assertEqual(recommended.status, "rate_limited")
        self.assertEqual([(o.option, o.status) for o in recommended.options], [("0", "rate_limited")])
        self.assertFalse(recommended.routes)
        self.assertEqual(fastest.status, "ok")
        member, = fastest.routes
        self.assertEqual((member.option, member.role), ("2", "alternative"))
        self.assertEqual((fastest.received_at, member.received_at), (first_arrival, first_arrival))
        self.assertLess(member.received_at, recommended.received_at)


if __name__ == "__main__":
    unittest.main()
