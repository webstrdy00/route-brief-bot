"""Single-user WhatsApp callback. Run only behind a trusted HTTPS terminator.

The terminator must preserve the raw body and signature, limit request sizes and
read time, and disable logging of request targets, headers and bodies. No tunnel,
TLS termination, deployment, or durable delivery queue is provided here.
"""

import argparse
import asyncio
import hmac
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Event
from time import time
from urllib.parse import parse_qs

from whatsapp_transport import WhatsAppTransport, WhatsAppTransportError, valid_wamid


CONFIG_PATH = Path(__file__).resolve().parent / 'secrets' / 'whatsapp.local.json'
BIND = ('127.0.0.1', 8765)
CALLBACK = '/webhook'
MAX_BODY = 64 * 1024
MAX_AGE = 300
FUTURE_SKEW = 30
MAX_SEEN = 2048


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('Duplicate JSON field')
    return obj


def load_config():
    with CONFIG_PATH.open('rb') as source:
        raw = source.read(16 * 1024 + 1)
    if len(raw) > 16 * 1024:
        raise ValueError('Invalid configuration')
    config = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique_object)
    keys = {'phone_number_id', 'allowed_recipient', 'graph_version', 'access_token', 'verify_token', 'app_secret'}
    if not isinstance(config, dict) or config.keys() != keys:
        raise ValueError('Invalid configuration')
    for key in ('verify_token', 'app_secret'):
        if not isinstance(config[key], str) or not re.fullmatch(r'[!-~]{1,512}', config[key]):
            raise ValueError('Invalid configuration')
    WhatsAppTransport(access_token=config['access_token'], phone_number_id=config['phone_number_id'],
                      graph_version=config['graph_version'], authorized_recipient=config['allowed_recipient'])
    return config


def _objects(value):
    if isinstance(value, list):
        yield from (item for item in value if isinstance(item, dict))


def _messages(payload, config):
    if not isinstance(payload, dict) or payload.get('object') != 'whatsapp_business_account':
        return
    for entry in _objects(payload.get('entry')):
        for change in _objects(entry.get('changes')):
            value = change.get('value')
            if change.get('field') != 'messages' or not isinstance(value, dict):
                continue
            # Only the supported direct-message envelope. New/unknown contexts
            # (notably groups) must not silently turn into private replies.
            if (value.get('messaging_product') != 'whatsapp'
                    or value.keys() - {'messaging_product', 'metadata', 'contacts', 'messages', 'statuses'}):
                continue
            metadata = value.get('metadata')
            if (not isinstance(metadata, dict) or metadata.get('phone_number_id') != config['phone_number_id']
                    or metadata.keys() - {'phone_number_id', 'display_phone_number'}):
                continue
            if 'contacts' in value and not any(c.get('wa_id') == config['allowed_recipient']
                                                for c in _objects(value['contacts'])):
                continue
            for msg in _objects(value.get('messages')):
                if (msg.get('from') != config['allowed_recipient'] or msg.get('type') != 'text'
                        or msg.keys() - {'from', 'from_user_id', 'from_parent_user_id', 'id', 'timestamp',
                                         'type', 'text', 'context', 'recipient_type'}
                        or msg.get('recipient_type', 'individual') != 'individual'):
                    continue
                context = msg.get('context', {})
                if not isinstance(context, dict) or context.keys() - {'from', 'id', 'from_user_id', 'from_parent_user_id'}:
                    continue
                text = msg.get('text')
                if not isinstance(text, dict) or text.keys() != {'body'}:
                    continue
                body, stamp, wamid = text['body'], msg.get('timestamp'), msg.get('id')
                if (valid_wamid(wamid) and isinstance(stamp, str) and re.fullmatch(r'[0-9]{1,12}', stamp)
                        and isinstance(body, str) and 1 <= len(body) <= 4096 and body.strip()
                        and not re.search(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff]', body)):
                    yield wamid, int(stamp), body


class Inbox:
    """Admission runs on the single HTTPServer thread. Only reply work is offloaded."""

    def __init__(self, config, pool, handle_text, *, live_route, verify_cctv, inspect_screen=False):
        self.config = config
        self.pool = pool
        self.handle_text = handle_text
        self.live_route = live_route
        self.verify_cctv = verify_cctv
        self.inspect_screen = inspect_screen
        self.seen = {}
        self.latest = 0
        self.active = None

    def _reply(self, ack, wamid, stamp, text):
        ack.wait()
        if not -FUTURE_SKEW <= time() - stamp <= MAX_AGE:
            return
        try:
            asyncio.run(self.handle_text(self.config, wamid, text, live_route=self.live_route,
                                         verify_cctv=self.verify_cctv, inspect_screen=self.inspect_screen))
        except (Exception, asyncio.CancelledError):
            # The send may already have reached Meta. Do not retry or print private errors.
            pass

    def receive(self, raw, signature):
        if not isinstance(signature, str) or not re.fullmatch(r'sha256=[0-9a-f]{64}', signature):
            return 403, None
        expected = hmac.digest(self.config['app_secret'].encode('ascii'), raw, 'sha256').hex()
        if not hmac.compare_digest(signature[7:], expected):
            return 403, None
        try:
            payload = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique_object)
        except (ValueError, RecursionError):
            return 400, None
        now = time()
        self.seen = {key: ts for key, ts in self.seen.items() if ts >= now - MAX_AGE}
        fresh = {key: (ts, body) for key, ts, body in _messages(payload, self.config)
                 if max(now - MAX_AGE, self.latest) <= ts <= now + FUTURE_SKEW and key not in self.seen}
        if not fresh:
            return 200, None
        if (self.active is not None and not self.active.done()) or len(self.seen) + len(fresh) > MAX_SEEN:
            # No admission and no dedupe entry: Meta can retry a still-relevant query.
            return 503, None
        # One conversation: in a batch only the newest route request is relevant.
        # On a timestamp tie choose the last one in the signed envelope.
        wamid = max(reversed(fresh), key=lambda key: fresh[key][0])
        stamp, body = fresh[wamid]
        ack = Event()
        self.active = self.pool.submit(self._reply, ack, wamid, stamp, body)
        self.latest = stamp
        self.seen.update((key, ts) for key, (ts, _) in fresh.items())
        return 200, ack


class CallbackHandler(BaseHTTPRequestHandler):
    timeout = 5  # The trusted terminator must also enforce a total request deadline.

    def log_message(self, *args):
        # Default access/error logging includes the GET verification secret and request target.
        pass

    def _respond(self, status, body=b''):
        self.close_connection = True
        self.send_response_only(status)
        self.send_header('Connection', 'close')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Type', 'text/plain; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        if status == 503:
            self.send_header('Retry-After', '1')
        self.end_headers()
        if body:
            self.wfile.write(body)
        self.wfile.flush()

    def send_error(self, code, message=None, explain=None):
        self._respond(code)  # Never reflect a request line or exception.

    def do_GET(self):
        path, _, query = self.path.partition('?')
        if path != CALLBACK:
            return self._respond(404)
        try:
            fields = parse_qs(query, keep_blank_values=True, strict_parsing=True, max_num_fields=3, errors='strict')
        except ValueError:
            return self._respond(400)
        if fields.keys() != {'hub.mode', 'hub.verify_token', 'hub.challenge'}:
            return self._respond(400)
        mode, token, challenge = (fields[key][0] for key in ('hub.mode', 'hub.verify_token', 'hub.challenge'))
        if mode != 'subscribe' or not hmac.compare_digest(token.encode(), self.server.inbox.config['verify_token'].encode()):
            return self._respond(403)
        if not re.fullmatch(r'[A-Za-z0-9._~-]{1,256}', challenge):
            return self._respond(400)
        self._respond(200, challenge.encode('ascii'))

    def do_POST(self):
        if self.path != CALLBACK:
            return self._respond(404)
        if 'Transfer-Encoding' in self.headers or 'Content-Encoding' in self.headers:
            return self._respond(400)
        lengths = self.headers.get_all('Content-Length', [])
        if not lengths:
            return self._respond(411)
        if len(lengths) != 1 or not re.fullmatch(r'[0-9]{1,9}', lengths[0]):
            return self._respond(400)
        length = int(lengths[0])
        if length > MAX_BODY:
            return self._respond(413)
        signatures = self.headers.get_all('X-Hub-Signature-256', [])
        if len(signatures) != 1:
            return self._respond(403)
        raw = self.rfile.read(length)
        if len(raw) != length:
            return self._respond(400)
        status, ack = self.server.inbox.receive(raw, signatures[0])
        try:
            self._respond(status)
        finally:
            # Also release on a disconnected client: a retry sees the reserved ID.
            if ack is not None:
                ack.set()


class CallbackServer(HTTPServer):
    # Both address reuse (Windows) and port reuse can defeat a single listener.
    allow_reuse_address = False
    allow_reuse_port = False

    def handle_error(self, request, client_address):
        # socketserver's default traceback includes the peer address and exception.
        pass


def serve(config, *, live_route, verify_cctv, inspect_screen=False):
    from whatsapp_brief import handle_text

    with CallbackServer(BIND, CallbackHandler) as server, ThreadPoolExecutor(max_workers=1) as pool:
        server.inbox = Inbox(config, pool, handle_text, live_route=live_route, verify_cctv=verify_cctv,
                             inspect_screen=inspect_screen)
        print('실시간 경로 조회 · 승인된 1:1 텍스트에만 답장' if live_route else
              '오프라인 합성 경로 예시 · 승인된 1:1 텍스트에만 답장', flush=True)
        server.serve_forever()


def main(argv=None):
    parser = argparse.ArgumentParser(description='WhatsApp 1:1 콜백 (신뢰하는 외부 HTTPS 종단 필요)',
                                     allow_abbrev=False, exit_on_error=False)
    parser.add_argument('--serve', action='store_true', help='로컬 콜백 및 승인된 요청에 대한 실제 답장 활성화')
    parser.add_argument('--live-route', action='store_true', help='합성 예시 대신 실제 경로 조회')
    parser.add_argument('--verify-cctv', action='store_true', help='실제 경로의 CCTV 확인 (--live-route 필요)')
    parser.add_argument('--inspect-screen', action='store_true',
                        help='경로 주변 CCTV 한 곳의 화면 판독 (--live-route 필요, --verify-cctv와 함께 쓰면 검수 차로 우선)')
    try:
        args, unknown = parser.parse_known_args(argv)
    except argparse.ArgumentError:
        parser.error('허용된 옵션만 값 없이 지정하세요.')
    if unknown:
        parser.error('허용된 옵션만 지정하세요. 입력값이나 인증 정보는 받지 않습니다.')
    if not args.serve:
        if args.live_route or args.verify_cctv or args.inspect_screen:
            parser.error('조회 옵션은 --serve와 함께 지정하세요.')
        parser.print_help()
        return 0
    if args.verify_cctv and not args.live_route:
        parser.error('--verify-cctv에는 --live-route가 필요합니다.')
    if args.inspect_screen and not args.live_route:
        parser.error('--inspect-screen에는 --live-route가 필요합니다.')
    try:
        config = load_config()
    except (OSError, ValueError, RecursionError, WhatsAppTransportError):
        print('로컬 WhatsApp 설정을 읽거나 검증할 수 없습니다.', file=sys.stderr)
        return 2
    try:
        serve(config, live_route=args.live_route, verify_cctv=args.verify_cctv, inspect_screen=args.inspect_screen)
    except KeyboardInterrupt:
        pass
    except OSError:
        print('로컬 WhatsApp 콜백을 시작할 수 없습니다.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
