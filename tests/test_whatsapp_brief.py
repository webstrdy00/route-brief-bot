import hmac
import http.client
import json
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import Thread
from unittest.mock import ANY, AsyncMock, patch

import whatsapp_brief as wa
import whatsapp_webhook as hook
from brief_demo import load_route
from offline_trip import parse_trip


class WhatsAppBriefTests(unittest.IsolatedAsyncioTestCase):
    config = dict(access_token='not-a-token', phone_number_id='123', graph_version='v23.0',
                  allowed_recipient='15555550100')

    async def test_fixture_routes_quote_the_correct_messages(self):
        for query, count, has_video in (('수원역 → 판교역', 6, True), ('서울시청 → 여의도공원', 4, False)):
            with self.subTest(query=query), patch.object(wa, 'WhatsAppTransport') as transport:
                send = transport.return_value.send_text = AsyncMock(side_effect=['wamid.first', 'wamid.final'])
                await wa.handle_text(self.config, 'wamid.inbound', query, live_route=False, verify_cctv=False)
                first, final = send.await_args_list
                self.assertEqual([first.kwargs['reply_to'], final.kwargs['reply_to']], ['wamid.inbound', 'wamid.first'])
                self.assertTrue(all(c.args[0] == self.config['allowed_recipient'] for c in (first, final)))
                initial = first.args[1].splitlines()[0]
                body = final.args[1]
                headline = body.splitlines()[0]
                self.assertTrue(initial.startswith('[오프라인 합성 예시 · 첫 답변] '))
                self.assertIn('확인 중' if has_video else '추천 보류', initial)
                self.assertNotRegex(initial, r'(?:추천|제안|대안 후보): [A-Z]+ 경로')
                self.assertTrue(headline.startswith('[오프라인 합성 예시 · 최종 답변] '))
                if has_video:
                    self.assertIn('영상 근거 제안: A 경로', headline)
                    self.assertIn('\nD 경로 ·', body)  # Map alternative remains available for comparison.
                    self.assertNotRegex(body, r'(?:추천|제안|대안 후보): D 경로')
                else:
                    self.assertIn('추천 보류', headline)
                    self.assertNotRegex(headline, r'(?:추천|제안|대안 후보): [A-Z]+ 경로')
                self.assertIn(f'전체 {count}개 검토 · 3개 표시', body)
                self.assertIn('카카오 추천', body)

    async def test_failed_initial_ack_never_starts_final_send(self):
        with patch.object(wa, 'WhatsAppTransport') as cls:
            send = cls.return_value.send_text = AsyncMock(side_effect=RuntimeError('unavailable'))
            await wa.handle_text(self.config, 'wamid.test', '수원역 → 판교역', live_route=False, verify_cctv=False)
            send.assert_awaited_once()

    async def test_live_route_without_camera_flag_sends_only_route_result(self):
        trip = parse_trip('수원역 → 판교역')
        jobs = {p: partial(load_route, p, trip) for p in ('kakao', 'naver', 'tmap')}
        with (patch.object(wa, 'WhatsAppTransport') as cls, patch.object(wa, 'resolve_live_trip', return_value=trip),
              patch('route_camera.plan_decision_camera') as planner, patch('route_camera.check_decision_camera') as probe,
              patch('route_camera.check_route_cameras') as diagnostic,
              patch('route_incidents.plan_incidents', return_value=None) as incidents,
              patch('route_incidents.fetch_incidents') as fetch, patch('brief_demo.make_live_jobs', return_value=jobs)):
            send = cls.return_value.send_text = AsyncMock(return_value='wamid.first')
            await wa.handle_text(self.config, 'wamid.in', '수원역 → 판교역', live_route=True, verify_cctv=False)
            send.assert_awaited_once()
            body = send.await_args.args[1]
            self.assertRegex(body.splitlines()[0], r'^\[실시간 지도 경로 · 첫 답변\] 추천 보류')
            self.assertNotRegex(body.splitlines()[0], r'(?:추천|제안|대안 후보): [A-Z]+ 경로')
            self.assertIn('전체 6개 검토 · 3개 표시', body)
            self.assertIn('CCTV · 미조회 / 공식 통제 · 미조회', body)
            planner.assert_not_called()
            probe.assert_not_called()
            diagnostic.assert_not_called()
            incidents.assert_called_once()
            fetch.assert_not_called()

    async def test_plain_trip_forwards_operator_screen_mode_to_one_demo(self):
        query = '수원역 → 판교역'
        trip = parse_trip(query)
        for verify in (False, True):
            with (self.subTest(verify=verify), patch.object(wa, 'resolve_live_trip', return_value=trip) as resolve,
                  patch.object(wa, 'WhatsAppTransport'), patch.object(wa, 'demo', new_callable=AsyncMock) as demo):
                await wa.handle_text(self.config, 'wamid.in', query, live_route=True, verify_cctv=verify,
                                     inspect_screen=True)
                resolve.assert_called_once_with(query)
                demo.assert_awaited_once_with(trip, live_route=True, verify_cctv=verify, inspect_screen=True, reply=ANY)

    async def test_inspect_screen_without_live_route_rejected_before_transport(self):
        with patch.object(wa, 'WhatsAppTransport') as transport:
            with self.assertRaises(ValueError):
                await wa.handle_text(self.config, 'wamid.in', '수원역 → 판교역', live_route=False, verify_cctv=False,
                                     inspect_screen=True)
            transport.assert_not_called()

    async def test_unknown_place_never_echoes_input_and_invalid_id_does_not_send(self):
        with patch.object(wa, 'WhatsAppTransport') as cls:
            send = cls.return_value.send_text = AsyncMock(return_value='wamid.error')
            await wa.handle_text(self.config, 'wamid.in', 'private query', live_route=False, verify_cctv=False)
            send.assert_awaited_once()
            self.assertNotIn('private', send.await_args.args[1])
            with self.assertRaises(ValueError):
                await wa.handle_text(self.config, '', '수원역 → 판교역', live_route=False, verify_cctv=False)
            self.assertEqual(send.await_count, 1)


class WhatsAppLoopbackTests(unittest.TestCase):
    def test_signed_http_request_to_fixture_answers_and_retry(self):
        config = dict(WhatsAppBriefTests.config, app_secret='synthetic-test-secret', verify_token='test-only')
        payload = {'object': 'whatsapp_business_account', 'entry': [{'changes': [{'field': 'messages', 'value': {
            'messaging_product': 'whatsapp', 'metadata': {'phone_number_id': config['phone_number_id']},
            'messages': [{'from': config['allowed_recipient'], 'timestamp': str(int(time.time())),
                          'id': 'wamid.request', 'type': 'text', 'text': {'body': '수원역 → 판교역'}}]}}]}]}
        raw = json.dumps(payload).encode()
        signature = 'sha256=' + hmac.digest(config['app_secret'].encode(), raw, 'sha256').hex()
        calls = []

        async def fake_send(_transport, recipient, body, *, reply_to):
            calls.append((recipient, body, reply_to))
            return f'wamid.out{len(calls)}'

        with (patch.object(wa.WhatsAppTransport, 'send_text', fake_send),
              hook.CallbackServer(('127.0.0.1', 0), hook.CallbackHandler) as server,
              ThreadPoolExecutor(max_workers=1) as pool):
            server.inbox = hook.Inbox(config, pool, wa.handle_text, live_route=False, verify_cctv=False)
            listener = Thread(target=server.serve_forever, daemon=True)
            listener.start()
            try:
                for sig, expected in [('invalid', 403), (signature, 200), (signature, 200)]:
                    conn = http.client.HTTPConnection(*server.server_address, timeout=4)
                    try:
                        conn.request('POST', '/webhook', raw, {'X-Hub-Signature-256': sig})
                        self.assertEqual(conn.getresponse().status, expected)
                    finally:
                        conn.close()
                server.inbox.active.result(timeout=8)
            finally:
                server.shutdown()
                listener.join()
        self.assertEqual([r[2] for r in calls], ['wamid.request', 'wamid.out1'])
        self.assertRegex(calls[0][1].splitlines()[0], r'^\[오프라인 합성 예시 · 첫 답변\] .*확인 중')
        self.assertNotRegex(calls[0][1].splitlines()[0], r'(?:추천|제안|대안 후보): [A-Z]+ 경로')
        self.assertRegex(calls[1][1].splitlines()[0], r'^\[오프라인 합성 예시 · 최종 답변\] 영상 근거 제안: A 경로')
        self.assertIn('차량 통과 관측', calls[1][1])
