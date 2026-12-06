import asyncio
import http.client
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import whatsapp_transport as wa


RECIPIENT = "1" + "0" * 10
SENDER = "9" * 16
TOKEN = "synthetic-token-for-offline-tests"
INBOUND = "wamid.inbound_test="
FIRST = "wamid.first_test=="
FINAL = "wamid.final_test"
CONFIG = dict(authorized_recipient=RECIPIENT, phone_number_id=SENDER, access_token=TOKEN, graph_version="v24.0")
TEXT = '모의 경로\n"합성" 자료'


def ack(wamid=FIRST):
    return {"messaging_product": "whatsapp", "contacts": [{"input": RECIPIENT, "wa_id": RECIPIENT}],
            "messages": [{"id": wamid}]}


def response(raw, status=200, headers=b""):
    sock = Mock()
    sock.makefile.return_value = io.BytesIO(f"HTTP/1.1 {status} Synthetic\r\n".encode() + headers + b"\r\n" + raw)
    reply = http.client.HTTPResponse(sock)
    reply.begin()
    return reply


class OfflineProcess:
    """Run only the private stdin/stdout protocol; HTTPSConnection is mocked by the test."""

    returncode = None

    async def communicate(self, packet):
        out = io.BytesIO()
        with (patch.object(wa.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(packet))),
              patch.object(wa.sys, "stdout", SimpleNamespace(buffer=out))):
            self.returncode = wa._worker_main()
        return out.getvalue(), None


class TransportTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.transport = wa.WhatsAppTransport(**CONFIG)
        connection = patch.object(wa.http.client, "HTTPSConnection")
        self.https = connection.start()
        self.addCleanup(connection.stop)
        self.conn = self.https.return_value
        create = patch.object(wa.asyncio, "create_subprocess_exec", new_callable=AsyncMock)
        self.spawn = create.start()
        self.addCleanup(create.stop)
        self.spawn.side_effect = lambda *args, **kwargs: OfflineProcess()
        tls = patch.object(wa.ssl, "SSLContext")
        self.tls = tls.start()
        self.addCleanup(tls.stop)

    async def send(self, reply_to=INBOUND, text=TEXT, recipient=RECIPIENT):
        return await self.transport.send_text(recipient, text, reply_to=reply_to)

    async def test_initial_and_final_are_separate_threaded_posts(self):
        def accepted(wamid):
            raw = json.dumps(ack(wamid)).encode()
            return response(raw, headers=f"Content-Length: {len(raw)}\r\n".encode())

        self.conn.getresponse.side_effect = [accepted(FIRST), accepted(FINAL)]
        initial_id = await self.send()
        final_id = await self.send(initial_id, "모의 갱신")
        self.assertEqual((initial_id, final_id), (FIRST, FINAL))
        self.assertEqual(self.conn.request.call_count, 2)
        for call, parent, text in zip(self.conn.request.call_args_list, (INBOUND, FIRST), (TEXT, "모의 갱신")):
            method, path, raw, headers = call.args
            self.assertEqual((method, path), ("POST", f"/v24.0/{SENDER}/messages"))
            self.assertEqual(headers, {"Authorization": "Bearer " + TOKEN, "Content-Type": "application/json"})
            self.assertEqual(json.loads(raw), {"messaging_product": "whatsapp", "recipient_type": "individual",
                             "to": RECIPIENT, "type": "text", "context": {"message_id": parent},
                             "text": {"preview_url": False, "body": text}})
        self.assertEqual(self.https.call_count, 2)
        for call in self.https.call_args_list:
            self.assertEqual(call.args, ("graph.facebook.com",))
            self.assertTrue(0 < call.kwargs["timeout"] <= wa._TIMEOUT)
            self.assertIs(call.kwargs["context"], self.tls.return_value)
        self.tls.assert_called_with(wa.ssl.PROTOCOL_TLS_CLIENT)
        for call in self.spawn.call_args_list:
            for private in (TOKEN, RECIPIENT, SENDER, TEXT, INBOUND, FIRST):
                self.assertNotIn(private, " ".join(call.args))
                self.assertNotIn(private, repr(call.kwargs.get("env")))
            self.assertEqual(call.kwargs["stdin"], asyncio.subprocess.PIPE)
            self.assertEqual(call.kwargs["stderr"], asyncio.subprocess.DEVNULL)

    def test_bad_configuration_fails_before_io_without_echo(self):
        for key, values in {
            "phone_number_id": ("", "001", "１２", SENDER + "/messages", "1" * 21, None),
            "graph_version": ("", "latest", "v01.0", "v1.00", "v24.0/", "v24.0\n", None),
            "authorized_recipient": ("", "+" + RECIPIENT, "0" + RECIPIENT, "１" * 10, "1" * 16, None),
            "access_token": ("", "a b", "a\r\nX: injected", "x" * 4097, None),
        }.items():
            for value in values:
                with self.subTest(key=key), self.assertRaises(wa.WhatsAppTransportError) as error:
                    wa.WhatsAppTransport(**(CONFIG | {key: value}))
                self.assertEqual(str(error.exception), "Invalid WhatsApp configuration")
        self.assertNotIn(TOKEN, repr(self.transport))
        self.assertNotIn(RECIPIENT, repr(self.transport))
        self.spawn.assert_not_awaited()
        self.https.assert_not_called()

    async def test_requires_authorized_recipient_text_and_wamid_before_worker(self):
        for wrong in (None, "", "+" + RECIPIENT, RECIPIENT + "1", "group@example.test"):
            with self.assertRaisesRegex(wa.WhatsAppTransportError, "Unauthorized"):
                await self.send(recipient=wrong)
        for bad_id in (None, "", "wamid.", "wamid.a b", "wamid.=a", "wamid.한글", "text", INBOUND + "\n", "wamid." + "x" * 507):
            with self.assertRaisesRegex(wa.WhatsAppTransportError, "reply ID"):
                await self.send(bad_id)
        for body in (None, "", " \t\n", "a" * 4097, "a\x00", chr(0xd800)):
            with self.assertRaisesRegex(wa.WhatsAppTransportError, "text"):
                await self.send(text=body)
        self.spawn.assert_not_awaited()
        self.https.assert_not_called()

    async def test_redirect_auth_rate_limit_server_error_never_retry_or_expose_body(self):
        for status in (301, 307, 401, 429, 503):
            reply = Mock(status=status)
            self.conn.getresponse.return_value = reply
            with self.subTest(status=status), self.assertRaises(wa.WhatsAppTransportError) as error:
                await self.send()
            self.assertEqual(str(error.exception), f"WhatsApp HTTP {status}")
            reply.read.assert_not_called()
            self.conn.request.assert_called_once()
            self.conn.request.reset_mock()

    async def test_invalid_acknowledgements_do_not_supply_a_final_reply_id(self):
        base = ack()
        bad = [None, {}, {"messages": base["messages"]}, base | {"messaging_product": "other"},
               base | {"error": {"message": TEXT}}, base | {"contacts": []}, base | {"contacts": [None]},
               base | {"contacts": [{"wa_id": SENDER}]}, base | {"contacts": base["contacts"] * 2},
               base | {"contacts": [{"input": SENDER, "wa_id": RECIPIENT}]}, base | {"messages": []},
               base | {"messages": [None]}, base | {"messages": [{"id": FIRST, "message_status": "rejected"}]},
               base | {"messages": base["messages"] * 2}, ack(""), ack("not-a-wamid"), ack(INBOUND)]
        rows = [json.dumps(value).encode() for value in bad]
        serialized = json.dumps(base).encode()
        rows.extend((b"", b"not json", b"\xff", serialized.replace(b'"id":', b'"id": "ignored", "id":'),
                     serialized[:-1] + b',"extra":NaN}'))
        for raw in rows:
            self.conn.getresponse.return_value = response(raw)
            with self.assertRaises(wa.WhatsAppTransportError) as error:
                await self.send()
            self.assertEqual(str(error.exception), "Invalid WhatsApp acknowledgement")

    async def test_limit_response_even_without_content_length_and_reject_truncation(self):
        raw = json.dumps(ack()).encode()
        for reply in (response(raw + b" " * wa._MAX_ACK), response(raw, headers=b"Content-Length: 999999\r\n"),
                      response(raw, headers=f"Content-Length: {len(raw) + 1}\r\n".encode())):
            self.conn.getresponse.return_value = reply
            with self.assertRaisesRegex(wa.WhatsAppTransportError, "Invalid WhatsApp acknowledgement"):
                await self.send()

    async def test_expired_deadline_after_connect_never_posts(self):
        with patch.object(wa, "monotonic", side_effect=(1, 1, 1 + wa._TIMEOUT)):
            with self.assertRaises(wa.WhatsAppTransportError):
                await self.send()
        self.conn.connect.assert_called_once()
        self.conn.request.assert_not_called()
        self.conn.close.assert_called_once()

    async def test_operating_system_errors_do_not_leak(self):
        self.conn.connect.side_effect = OSError(TOKEN)
        with self.assertRaises(wa.WhatsAppTransportError) as error:
            await self.send()
        self.assertEqual(str(error.exception), "WhatsApp transport failed")
        self.spawn.side_effect = OSError(RECIPIENT)
        with self.assertRaises(wa.WhatsAppTransportError) as error:
            await self.send()
        self.assertEqual(str(error.exception), "WhatsApp transport unavailable")

    async def test_timeout_and_cancellation_kill_and_reap_the_only_worker(self):
        for cancel in (True, False):
            with self.subTest(cancel=cancel):
                started = asyncio.Event()

                async def pending(_packet):
                    started.set()
                    await asyncio.Future()

                proc = Mock(returncode=None, communicate=AsyncMock(side_effect=pending), wait=AsyncMock())
                self.spawn.side_effect = None
                self.spawn.return_value = proc
                self.spawn.reset_mock()
                with patch.object(wa, "_TIMEOUT", 5 if cancel else .05):
                    task = asyncio.create_task(self.send())
                    await asyncio.wait_for(started.wait(), 1)
                    if cancel:
                        task.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await task
                    else:
                        with self.assertRaisesRegex(wa.WhatsAppTransportError, "timed out"):
                            await task
                proc.kill.assert_called_once()
                proc.wait.assert_awaited_once()
                self.spawn.assert_awaited_once()
                self.conn.request.assert_not_called()
