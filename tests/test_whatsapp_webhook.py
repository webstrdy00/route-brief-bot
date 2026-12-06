"""In-memory HTTP requests and a fake reply coroutine. No socket or project secret is used."""

import copy
import hmac
import io
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import whatsapp_webhook as wh


NOW = 1800000000
CONFIG = {'phone_number_id': '100000001', 'allowed_recipient': '15550001234', 'graph_version': 'v24.0',
          'access_token': 'test-bearer', 'verify_token': 'local-verification', 'app_secret': 'test-signing-key'}


def message(key='A', ts=NOW, **overrides):
    return {'from': CONFIG['allowed_recipient'], 'id': 'wamid.' + key, 'timestamp': str(ts),
            'type': 'text', 'text': {'body': '수원역 → 판교역'}, **overrides}


def envelope(*messages):
    value = {'messaging_product': 'whatsapp', 'metadata': {'phone_number_id': CONFIG['phone_number_id']},
             'contacts': [{'wa_id': CONFIG['allowed_recipient']}], 'messages': list(messages)}
    return {'object': 'whatsapp_business_account', 'entry': [{'changes': [{'field': 'messages', 'value': value}]}]}


def signature(raw):
    return 'sha256=' + hmac.digest(CONFIG['app_secret'].encode(), raw, 'sha256').hex()


class WebhookTests(unittest.TestCase):
    def setUp(self):
        self.clock = NOW
        clock = patch.object(wh, 'time', side_effect=lambda: self.clock)
        clock.start()
        self.addCleanup(clock.stop)
        self.calls = []
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(self.pool.shutdown)

        async def fake(config, wamid, body, **flags):
            self.calls.append((config, wamid, body, flags))

        self.inbox = wh.Inbox(CONFIG, self.pool, fake, live_route=True, verify_cctv=False, inspect_screen=True)

    def request(self, method, path='/webhook', headers=(), body=b''):
        handler = object.__new__(wh.CallbackHandler)
        handler.server = SimpleNamespace(inbox=self.inbox)
        head = [f'{method} {path} HTTP/1.1', *[f'{k}: {v}' for k, v in headers], '', '']
        handler.rfile = io.BytesIO('\r\n'.join(head).encode('ascii') + body)
        handler.wfile = io.BytesIO()
        handler.handle_one_request()
        response, data = handler.wfile.getvalue().split(b'\r\n\r\n', 1)
        return int(response.split(b' ', 2)[1]), data

    def post(self, payload, sig=None, path='/webhook'):
        raw = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode()
        return self.request('POST', path, [('Content-Length', len(raw)),
                                          ('X-Hub-Signature-256', signature(raw) if sig is None else sig)], raw)

    def finish(self):
        self.inbox.active.result(timeout=3)

    def test_subscription_challenge_and_private_failures(self):
        path = '/webhook?hub.mode=subscribe&hub.verify_token=local-verification&hub.challenge=123456'
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            self.assertEqual(self.request('GET', path), (200, b'123456'))
            for target, status in [(path.replace('=subscribe', '=unsubscribe'), 403),
                                   (path.replace('=local-verification', '=private-wrong-token'), 403),
                                   (path.replace('/webhook?', '/elsewhere?'), 404),
                                   (path + '&hub.verify_token=x', 400), (path.replace('123456', ''), 400)]:
                self.assertEqual(self.request('GET', target), (status, b''))
            self.assertEqual(self.request('PATCH', path), (501, b''))
        self.assertEqual(stderr.getvalue(), '')
        self.assertFalse(self.calls)

    def test_signature_before_decode_on_original_bytes(self):
        payload = envelope(message())
        raw = json.dumps(payload, ensure_ascii=False, indent=2).encode()
        sig = signature(raw)
        self.assertEqual(self.post(raw + b' ', sig)[0], 403)
        self.assertEqual(self.post(raw, sig.replace('sha256=', 'sha1='))[0], 403)
        self.assertEqual(self.post(b'not JSON', sig)[0], 403)
        self.assertEqual(self.post(b'not JSON')[0], 400)
        self.assertEqual(self.post(b'{"object":1,"object":2}')[0], 400)
        self.assertEqual(self.post(raw, sig, '/webhook?private=1')[0], 404)
        self.assertIsNone(self.inbox.active)
        self.assertEqual(self.post(raw, sig), (200, b''))
        self.finish()
        self.assertEqual(self.calls, [(CONFIG, 'wamid.A', '수원역 → 판교역',
                                       {'live_route': True, 'verify_cctv': False, 'inspect_screen': True})])

    def test_reject_unbounded_or_ambiguous_framing(self):
        sig = ('X-Hub-Signature-256', signature(b'{}'))
        length = ('Content-Length', '2')
        for headers, status in [([sig], 411), ([length], 403), ([length, sig, sig], 403),
                                ([sig, length, length], 400), ([sig, ('Content-Length', '-1')], 400),
                                ([sig, ('Content-Length', str(wh.MAX_BODY + 1))], 413),
                                ([sig, length, ('Transfer-Encoding', 'chunked')], 400),
                                ([sig, length, ('Content-Encoding', 'gzip')], 400), ([sig, length], 400)]:
            with self.subTest(status=status, count=len(headers)):
                self.assertEqual(self.request('POST', headers=headers), (status, b''))
        self.assertEqual(self.post(b'{}' + b' ' * (wh.MAX_BODY - 2)), (200, b''))
        self.assertIsNone(self.inbox.active)

    def test_signed_but_untrusted_context_is_not_an_invitation_to_reply(self):
        base = envelope(message())
        changes = [(['object'], 'page'), (['entry', 0, 'changes', 0, 'field'], 'group_participants_update')]
        value = ['entry', 0, 'changes', 0, 'value']
        changes += [(value + path, val) for path, val in [(['messaging_product'], 'other'),
                    (['metadata', 'phone_number_id'], '100000002'), (['contacts'], [{'wa_id': '10000000000'}]),
                    (['groups'], [{}]), (['messages', 0, 'from'], '15550001235'),
                    (['messages', 0, 'type'], 'image'), (['messages', 0, 'group_id'], 'some-group'),
                    (['messages', 0, 'recipient_type'], 'group'), (['messages', 0, 'context'], {'group_id': 'g'}),
                    (['messages', 0, 'context'], {'forwarded': True}), (['messages', 0, 'id'], 'invalid-id'),
                    (['messages', 0, 'text', 'body'], '  '), (['messages', 0, 'timestamp'], True)]]
        for path, val in changes:
            with self.subTest(field=path[-1]):
                payload = copy.deepcopy(base)
                obj = payload
                for key in path[:-1]:
                    obj = obj[key]
                obj[path[-1]] = val
                self.assertEqual(self.post(payload)[0], 200)
                self.assertIsNone(self.inbox.active)
        status = envelope()
        val = status['entry'][0]['changes'][0]['value']
        val.pop('messages')
        val['statuses'] = [{'id': 'wamid.A', 'status': 'read', 'recipient_id': CONFIG['allowed_recipient']}]
        self.assertEqual(self.post(status)[0], 200)
        bsuid = message(from_user_id='US.12345')
        del bsuid['from']
        self.assertEqual(self.post(envelope(bsuid))[0], 200)
        self.assertIsNone(self.inbox.active)
        # A quote is not an alternate sender or reply target. Use this message's ID.
        quote = message('B', context={'from': '100000002', 'id': 'wamid.original'}, from_user_id='US.12345')
        self.assertEqual(self.post(envelope(quote))[0], 200)
        self.finish()
        self.assertEqual([call[1] for call in self.calls], ['wamid.B'])

    def test_batch_supersession_dedupe_and_freshness(self):
        batch = envelope(message('old', NOW - wh.MAX_AGE - 1), message('future', NOW + wh.FUTURE_SKEW + 1))
        self.assertEqual(self.post(batch)[0], 200)
        self.assertIsNone(self.inbox.active)
        batch = envelope(message('older', NOW - 1), message('tied'), message('last'), message('stillolder', NOW - 2))
        self.assertEqual(self.post(batch)[0], 200)
        self.finish()
        for replay in [batch, envelope(message('tied')), envelope(message('late', NOW - 1))]:
            self.assertEqual(self.post(replay)[0], 200)
        self.assertEqual([call[1] for call in self.calls], ['wamid.last'])

    def test_busy_retries_after_ack_and_does_not_repeat_ambiguous_send(self):
        entered, release = Event(), Event()
        self.addCleanup(release.set)

        async def slow(config, wamid, text, **flags):
            self.calls.append(wamid)
            entered.set()
            release.wait(3)
            raise RuntimeError('private error, body, endpoint or phone')

        self.inbox.handle_text = slow
        first = envelope(message('one'))
        second = envelope(message('two', NOW + 1))
        with redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()) as out:
            self.assertEqual(self.post(first), (200, b''))
            self.assertTrue(entered.wait(2))
            self.assertEqual(self.post(first), (200, b''))
            self.assertEqual(self.post(second), (503, b''))
            self.assertEqual(self.calls, ['wamid.one'])
            release.set()
            self.finish()
            self.assertEqual(self.post(first), (200, b''))
            self.assertEqual(self.post(second), (200, b''))
            self.finish()
        self.assertEqual(self.calls, ['wamid.one', 'wamid.two'])
        self.assertEqual(err.getvalue() + out.getvalue(), '')

    def test_route_work_waits_for_http_flush(self):
        raw = json.dumps(envelope(message())).encode()
        entered = Event()

        async def signal(*args, **kwargs):
            entered.set()

        self.inbox.handle_text = signal
        with patch.object(wh.CallbackHandler, '_respond', autospec=True) as respond:
            def check_ack(handler, status):
                self.assertEqual(status, 200)
                self.assertIsNotNone(self.inbox.active)
                self.assertFalse(entered.is_set())
                raise BrokenPipeError  # Client lost the ACK; a replay must still dedupe.
            respond.side_effect = check_ack
            with self.assertRaises(BrokenPipeError):
                self.post(raw)
        self.finish()
        self.assertTrue(entered.is_set())
        self.assertEqual(self.post(raw), (200, b''))
        self.assertEqual(self.inbox.latest, NOW)

    def test_full_cache_does_not_evict_still_replayable_ids(self):
        with patch.object(wh, 'MAX_SEEN', 1):
            self.assertEqual(self.post(envelope(message('one', NOW - wh.MAX_AGE)))[0], 200)
            self.finish()
            self.assertEqual(self.post(envelope(message('two')))[0], 503)
            self.assertEqual(self.post(envelope(message('one', NOW - wh.MAX_AGE)))[0], 200)
            self.clock += 1
            self.assertEqual(self.post(envelope(message('two')))[0], 200)
            self.finish()
            self.assertEqual(len(self.inbox.seen), 1)
        self.assertEqual([call[1] for call in self.calls], ['wamid.one', 'wamid.two'])


class CommandTests(unittest.TestCase):
    def test_no_opt_in_or_invalid_flags_never_access_config_or_serve(self):
        with (patch.object(wh, 'load_config') as load, patch.object(wh, 'serve') as serve,
              redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err):
            self.assertEqual(wh.main([]), 0)
            for args in [['--live-route'], ['--verify-cctv'], ['--serve', '--verify-cctv'],
                         ['--inspect-screen'], ['--serve', '--inspect-screen'], ['--live-route', '--inspect-screen'],
                         ['--serve=https://private.local/'], ['--token', 'private-value']]:
                with self.assertRaises(SystemExit):
                    wh.main(args)
            self.assertNotIn('private', err.getvalue())
            load.assert_not_called()
            serve.assert_not_called()

    def test_explicit_serve_forwards_modes_binds_only_loopback_and_labels_fixture(self):
        for options, live, cctv, screen in [([], False, False, False), (['--live-route'], True, False, False),
                                            (['--live-route', '--verify-cctv'], True, True, False),
                                            (['--live-route', '--inspect-screen'], True, False, True),
                                            (['--live-route', '--verify-cctv', '--inspect-screen'], True, True, True)]:
            with (self.subTest(options=options), patch.object(wh, 'load_config', return_value=CONFIG),
                  patch.object(wh, 'CallbackServer') as server, redirect_stdout(io.StringIO()) as out):
                self.assertEqual(wh.main(['--serve', *options]), 0)
                server.assert_called_once_with(('127.0.0.1', 8765), wh.CallbackHandler)
                listener = server.return_value.__enter__.return_value
                self.assertEqual((listener.inbox.live_route, listener.inbox.verify_cctv, listener.inbox.inspect_screen),
                                 (live, cctv, screen))
                self.assertIn('실시간' if live else '합성', out.getvalue())
                listener.serve_forever.assert_called_once_with()

    def test_config_is_fixed_local_json_and_failures_do_not_disclose_values(self):
        self.assertEqual(wh.CONFIG_PATH.parts[-2:], ('secrets', 'whatsapp.local.json'))
        path = Mock()
        with patch.object(wh, 'CONFIG_PATH', path), patch.object(wh, 'serve') as serve, redirect_stderr(io.StringIO()) as err:
            path.open.return_value = io.BytesIO(json.dumps(CONFIG).encode())
            self.assertEqual(wh.load_config(), CONFIG)
            path.open.assert_called_once_with('rb')
            for update in [{'extra': 'private'}, {'app_secret': ''}, {'graph_version': 'https://private'},
                           {'allowed_recipient': '+15550001234'}, {'access_token': 'private\nvalue'}]:
                path.open.return_value = io.BytesIO(json.dumps({**CONFIG, **update}).encode())
                self.assertEqual(wh.main(['--serve']), 2)
            serve.assert_not_called()
            for private in [*CONFIG.values(), 'https://private', 'private']:
                self.assertNotIn(private, err.getvalue())


if __name__ == '__main__':
    unittest.main()
