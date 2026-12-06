"""Offline tests. All API, HLS, decoded bytes and clocks here are synthetic."""

import io
import json
import subprocess
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

import camera_probe as probe


BASE = "https://cctvsec.ktict.co.kr:10443"
FEED = BASE + "/hls/master.m3u8?signed=test-token"
SEGMENT = b"fake-segment-DO-NOT-PRINT"
VERSION = b"curl 8.12.1 (Windows) libcurl/8.12.1\n"
MASTER = b"#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1000\nvariant.m3u8\n"
STAMP = b"#EXT-X-PROGRAM-DATE-TIME:2026-12-01T12:10:00Z\n"
MEDIA = b"#EXTM3U\n" + STAMP + b"#EXTINF:2.0,\nsegment.ts?token=test-token\n"


def catalog(*names):
    return json.dumps({"response": {"data": [{"cctvname": name, "cctvurl": FEED} for name in names]}}).encode()


def reply(body=b"", code=b"200", redirect=b""):
    return body + b"\n" + redirect + b"\n" + code


class CameraProbeTests(unittest.TestCase):
    def test_zero_count_can_omit_array_but_errors_are_not_empty_catalogs(self):
        self.assertEqual(probe._catalog_rows(b'{"response":{"coordtype":1,"datacount":0}}'), [])
        for body in (b'{"response":{}}', b'{"response":{"datacount":1}}',
                     b'{"response":{"datacount":false}}', b'{"response":{"resultCode":4001,"datacount":0}}'):
            with self.subTest(body=body), self.assertRaises(probe.CameraProbeError):
                probe._catalog_rows(body)

    def setUp(self):
        # Never open a real secret file or spawn a process, even on failure paths.
        self.keys = self.enter_patch(patch.object(probe, "PROJECT_KEYS"))
        self.keys.open.side_effect = lambda *_: io.BytesIO(b'{"ITS_API_KEY":"test-secret"}')
        self.run = self.enter_patch(patch.object(probe.subprocess, "run"))

    def enter_patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def responses(self, *items):
        self.run.side_effect = [subprocess.CompletedProcess([], 0, out) for out in items]

    def invoke(self, args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = probe.main(args)
        return status, out.getvalue(), err.getvalue()

    def test_offline_and_invalid_cli_do_not_read_keys_or_start_processes(self):
        self.assertEqual(self.invoke([])[0], 0)
        status, out, err = self.invoke(["https://secret.example/token"])
        self.assertEqual(status, 2)
        self.assertNotIn("secret", out + err)
        self.keys.open.assert_not_called()
        self.run.assert_not_called()

    def test_live_receipt_one_lookup_redirect_bases_and_no_disclosure(self):
        self.responses(VERSION, reply(catalog("다른 CCTV", probe.CAMERA_NAME)),
                       reply(code=b"302", redirect=(BASE + "/fresh/index.m3u8").encode()),
                       reply(MASTER), reply(MEDIA), reply(SEGMENT), bytes(2 * 32 * 18))
        status, receipt, err = self.invoke(["--live"])
        self.assertEqual((status, err), (0, ""))
        self.assertEqual(len(receipt.splitlines()), 1)
        for text in (probe.CAMERA_NAME, probe.SOURCE, "2프레임 디코딩", "HLS 전송 구간 시작",
                     "2026-12-01T21:10:00+09:00", "촬영 시각·방향·차로·통과·정체 미확인"):
            self.assertIn(text, receipt)
        for text in ("https:", "test-secret", "test-token", SEGMENT.decode(), "차량 통과 관측", "원활"):
            self.assertNotIn(text, receipt)

        calls = self.run.call_args_list
        self.assertEqual(len(calls), 7)
        for call in calls:  # Version check, catalog, HLS and decoder alike in pythonw.
            self.assertEqual(call.kwargs["creationflags"], getattr(subprocess, "CREATE_NO_WINDOW", 0))
        urls = []
        for call in calls[1:-1]:
            args = call.args[0]
            self.assertEqual(args[:2], ["curl.exe", "-q"])
            self.assertEqual(args[-2:], ["--config", "-"])
            self.assertNotIn("--location", args)
            self.assertNotIn("-L", args)
            self.assertIn("--globoff", args)
            self.assertIn("--max-filesize", args)
            self.assertIn("=https", args)
            self.assertIn("--noproxy", args)
            self.assertEqual(call.kwargs["stderr"], subprocess.DEVNULL)
            self.assertTrue(set(call.kwargs["env"]) <= {"SystemRoot"})
            self.assertNotIn("https", " ".join(arg for arg in args if arg != "=https"))
            self.assertNotIn("test-secret", str(args))
            self.assertNotIn("test-token", str(args))
            config = call.kwargs["input"].decode()
            self.assertRegex(config, r'^url = "[^"\n]+"\n\Z')
            urls.append(config[7:-2])
        api = urlsplit(urls[0])
        self.assertEqual((api.scheme, api.netloc, api.path), ("https", "openapi.its.go.kr:9443", "/cctvInfo"))
        self.assertEqual(parse_qs(api.query), {"apiKey": ["test-secret"], "type": ["ex"], "cctvType": ["4"],
                                               "getType": ["json"], "minX": ["127.0"], "maxX": ["127.12"],
                                               "minY": ["37.3"], "maxY": ["37.44"]})
        self.assertEqual(urls[1:], [FEED, BASE + "/fresh/index.m3u8", BASE + "/fresh/variant.m3u8",
                                     BASE + "/fresh/segment.ts?token=test-token"])
        decoder = calls[-1]
        args = decoder.args[0]
        self.assertEqual(args[args.index("-protocol_whitelist") + 1], "pipe")
        self.assertEqual(args[args.index("-i") + 1], "pipe:0")
        self.assertEqual(args[-1], "pipe:1")
        self.assertEqual(decoder.kwargs["input"], SEGMENT)
        self.assertNotIn("test-token", str(args))
        self.assertNotIn("FFREPORT", decoder.kwargs["env"])

    def test_no_extrapolation_from_earlier_hls_time_or_receipt(self):
        media = MEDIA + b"#EXTINF:2,\nnew.ts\n"
        self.responses(VERSION, reply(catalog(probe.CAMERA_NAME.replace("] ", "]"))), reply(media), reply(SEGMENT))
        sample = probe.fetch_camera_sample()
        self.assertEqual(sample.segment, SEGMENT)
        self.assertIsNone(sample.program_date_time)
        self.assertIsNotNone(sample.received_at.utcoffset())
        self.assertNotIn(SEGMENT.decode(), repr(sample))
        self.assertIn(b"/hls/new.ts", self.run.call_args.kwargs["input"])
        with patch.object(probe, "_fetch", return_value=sample), patch.object(probe, "_decode"):
            receipt = probe.probe_camera()
        self.assertIn("HLS 전송 구간 시작 미제공", receipt)
        self.assertIn("촬영 시각·방향·차로·통과·정체 미확인", receipt)

    def test_rejects_lookalike_and_duplicate_camera_names(self):
        for names in ((), ("청계운중교",), (probe.CAMERA_NAME + " 진입로",), (probe.CAMERA_NAME,) * 2):
            with self.subTest(names=names), self.assertRaisesRegex(probe.CameraProbeError, "없음 또는 중복"):
                probe._camera_url(catalog(*names))
        for data in (b"<html>test-secret", b'{"response":{"data":{}}}', b'{"response":{"data":[null]}}'):
            with self.assertRaisesRegex(probe.CameraProbeError, "응답 형식 오류"):
                probe._camera_url(data)

    def test_exact_host_port_and_url_spelling_before_every_join(self):
        for ref in ("//cctvsec.ktict.co.kr:65535/path", "https://cctvsec.ktict.co.kr/path", "next.ts?token=123"):
            with self.subTest(ref=ref):
                self.assertEqual(urlsplit(probe._media_url(FEED, ref)).hostname, "cctvsec.ktict.co.kr")
        for ref in ("http://cctvsec.ktict.co.kr/x", "//cctvsec.ktict.co.kr.bad.test/x", "//bad.test/x",
                    "//cctvsec.ktict.co.kr@bad.test/", "//bad@cctvsec.ktict.co.kr/", "//cctvsec.ktict.co.kr./x",
                    "//cctvsec.ktict.co.kr:0/x", "//cctvsec.ktict.co.kr:65536/x", "//cctvsec.ktict.co.kr:/x",
                    "//cctvsec.ktict.co.kr:no/x", "//cctvsec.ktict.co.kr%40example.org/", "//[broken/",
                    "\\\\bad.test\\x", "x\"\nurl = bad.test", "\t//bad.test", "file:///tmp/x", "///bad.test/x",
                    "//", "//?no-authority", "https:bad.test", "x#token", "x" * 8193, "x\x7f",
                    "//openapi.its.go.kr:9443/x"):
            with self.subTest(ref=ref[:100]), self.assertRaises(probe.CameraProbeError):
                probe._media_url(FEED, ref)
        for bad_api in (FEED, "https://openapi.its.go.kr/cctvInfo", "https://openapi.its.go.kr:9443/other"):
            with self.assertRaises(probe.CameraProbeError):
                probe._check_url(bad_api, True)

    def test_redirects_do_not_change_authority_role_or_leak_keys(self):
        for api, target, expected in ((True, probe._API, "리디렉션 거부"),
                                      (True, FEED, "리디렉션 거부"), (False, "https://foreign.test/key", "주소")):
            self.run.reset_mock()
            self.responses(reply(code=b"301", redirect=target.encode()))
            with self.subTest(api=api, target=target), self.assertRaisesRegex(probe.CameraProbeError, expected):
                probe._get(probe._API if api else FEED, 1000, float("inf"), api=api)
            self.assertEqual(self.run.call_count, 1)
        self.run.reset_mock()
        self.responses(*[reply(code=b"307", redirect=FEED.encode())] * 4)
        with self.assertRaisesRegex(probe.CameraProbeError, "한도 초과"):
            probe._get(FEED, 1000, float("inf"))
        self.assertEqual(self.run.call_count, 4)

    def test_plain_hls_subset_and_limits(self):
        for invalid in (b"", b"garbage", b"#EXTM3U\n#EXTINF:2,\n\xff", b"#EXTM3U\nunpaired.ts",
                        MEDIA + b"#EXTINF:1,", MEDIA + b"#EXT-X-PROGRAM-DATE-TIME:bad",
                        MEDIA.replace(b"00Z", b"00"), MEDIA.replace(b"00Z", b"00+09:99"),
                        MEDIA + b"#EXT-X-STREAM-INF:BANDWIDTH=1\nx.m3u8", MASTER + b"#EXTINF:2,\nx.ts",
                        MEDIA + b"#EXT-X-ENDLIST\n#EXTINF:1,\nx.ts", b"#EXTM3U\n" + b"#comment\n" * 2049,
                        MEDIA + b"#" * 8193, MEDIA + b"#" * 128_001, MEDIA.replace(b"segment.ts", b"//other.test/x"),
                        MEDIA.replace(b"#EXTINF:2.0,", b"#EXTINF:-1,")):
            with self.subTest(invalid=invalid[:100]), self.assertRaises(probe.CameraProbeError):
                probe._playlist(invalid, FEED)
        for tag in (b"#EXT-X-KEY:METHOD=AES-128,URI=x", b"#EXT-X-SESSION-KEY:METHOD=AES-128,URI=x",
                    b"#EXT-X-MAP:URI=x", b"#EXT-X-BYTERANGE:999@0", b"#EXT-X-GAP", b"#EXT-X-PART:URI=x"):
            with self.subTest(tag=tag), self.assertRaises(probe.CameraProbeError):
                probe._playlist(MEDIA.replace(b"#EXTINF:", tag + b"\n#EXTINF:"), FEED)
        first = probe._playlist(MASTER + b"#EXT-X-STREAM-INF:BANDWIDTH=2000\nsecond.m3u8", FEED)
        self.assertEqual(first.url, BASE + "/hls/variant.m3u8")
        self.assertNotIn(BASE, repr(first))
        self.responses(VERSION, reply(catalog(probe.CAMERA_NAME)), *[reply(MASTER)] * 3)
        with self.assertRaisesRegex(probe.CameraProbeError, "깊이 한도 초과"):
            probe.fetch_camera_sample()
        self.assertEqual(self.run.call_count, 5)

    def test_key_failures_do_not_start_curl(self):
        for bad in (b"", b"test-secret", b"{}", b"[]", b'{"ITS_API_KEY":123}',
                    b'{"ITS_API_KEY":""}', b'{"ITS_API_KEY":"bad\\nkey"}', b"x" * 16385):
            self.keys.open.side_effect = lambda *_: io.BytesIO(bad)
            status, out, err = self.invoke(["--live"])
            self.assertEqual(status, 1)
            self.assertEqual(out, "")
            self.assertIn("ITS 로컬 키", err)
            self.assertNotIn("test-secret", err)
        self.keys.open.side_effect = FileNotFoundError("test-secret")
        self.assertNotIn("test-secret", self.invoke(["--live"])[2])
        self.run.assert_not_called()

    def test_distinct_safe_failures_and_missing_decoder(self):
        for side_effect, reason in (([b"curl 8.3.9"], "curl.exe 8.4"), ([VERSION, reply(code=b"403")], "인증 실패"),
                                    ([VERSION, reply(b"test-secret", b"500")], "전송 실패"),
                                    ([VERSION, reply(catalog(probe.CAMERA_NAME)), reply(MEDIA), reply()], "빈 영상")):
            self.responses(*side_effect)
            status, out, err = self.invoke(["--live"])
            self.assertEqual((status, out), (1, ""))
            self.assertIn(reason, err)
            self.assertNotIn("test-secret", err)
        for problem in (FileNotFoundError("test-token"), subprocess.CompletedProcess([], 1, b"test-token"),
                        subprocess.CompletedProcess([], 0, bytes(32 * 18))):
            items = [VERSION, reply(catalog(probe.CAMERA_NAME)), reply(MEDIA), reply(SEGMENT)]
            self.run.side_effect = [subprocess.CompletedProcess([], 0, out) for out in items] + [problem]
            status, out, err = self.invoke(["--live"])
            self.assertEqual((status, out), (1, ""))
            self.assertIn("프레임 디코딩 실패", err)
            for secret in ("test-token", "test-secret", SEGMENT.decode(), FEED):
                self.assertNotIn(secret, err)
        self.responses(reply(b"x" * 65))
        with self.assertRaisesRegex(probe.CameraProbeError, "크기 한도 초과"):
            probe._get(FEED, 64, float("inf"))

    def test_deadline_shared_through_decoder_and_late_output_rejected(self):
        clock = Mock(return_value=100.0)
        replies = iter([VERSION, reply(catalog(probe.CAMERA_NAME)), reply(MEDIA), reply(SEGMENT), bytes(2 * 32 * 18)])
        timeouts = []

        def slow_transport(args, **kwargs):
            timeouts.append(kwargs["timeout"])
            clock.return_value += 1 if "--version" in args else 7
            return subprocess.CompletedProcess(args, 0, next(replies))

        self.run.side_effect = slow_transport
        with patch.object(probe.time, "monotonic", clock):
            status, out, err = self.invoke(["--live"])
        self.assertEqual((status, out), (1, ""))
        self.assertIn("시간 초과", err)
        self.assertEqual(len(timeouts), 5)
        self.assertGreater(timeouts[-1], 0)
        self.assertLessEqual(timeouts[-1], 2)
        self.run.side_effect = subprocess.TimeoutExpired(["sensitive"], 1, b"test-secret")
        with self.assertRaisesRegex(probe.CameraProbeError, "^CCTV 확인 시간 초과$"):
            probe._get(FEED, 10, float("inf"))


if __name__ == "__main__":
    unittest.main()
