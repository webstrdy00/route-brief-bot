"""One authorized WhatsApp conversation. No network I/O until send_text is awaited."""

import asyncio
import http.client
import json
import re
import ssl
import sys
from contextlib import closing, suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic


_TIMEOUT = 5.0
_MAX_ACK = 16 * 1024
_MAX_INPUT = 64 * 1024
_HOST = "graph.facebook.com"


class WhatsAppTransportError(Exception):
    """Safe to display; never contains the token, payload, or remote error body."""


def _matches(pattern: str, value: object, limit: int) -> bool:
    return isinstance(value, str) and len(value) <= limit and re.fullmatch(pattern, value) is not None


def valid_wamid(value: object) -> bool:
    return _matches(r"wamid\.[A-Za-z0-9+/_-]+={0,2}", value, 512)


def _validate_reply(text: str, reply_to: str) -> None:
    if not valid_wamid(reply_to):
        raise WhatsAppTransportError("Invalid WhatsApp reply ID")
    if (not isinstance(text, str) or not 1 <= len(text) <= 4096 or not text.strip()
            or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff]", text)):
        raise WhatsAppTransportError("Invalid WhatsApp text")


@dataclass(frozen=True, repr=False, kw_only=True)
class WhatsAppTransport:
    access_token: str
    phone_number_id: str
    graph_version: str
    authorized_recipient: str

    def __post_init__(self) -> None:
        if not (_matches(r"[A-Za-z0-9._~+/-]+={0,2}", self.access_token, 4096)
                and _matches(r"[1-9][0-9]{0,19}", self.phone_number_id, 20)
                and _matches(r"v[1-9][0-9]?\.[0-9]", self.graph_version, 5)
                and _matches(r"[1-9][0-9]{6,14}", self.authorized_recipient, 15)):
            raise WhatsAppTransportError("Invalid WhatsApp configuration")

    async def send_text(self, recipient: str, text: str, *, reply_to: str) -> str:
        """Pass the inbound WAMID first, then this call's returned WAMID for the final reply.

        An acknowledgement is acceptance, not delivery. Never retry an ambiguous send:
        killing the worker stops further local work but cannot recall bytes already sent.
        """
        if not isinstance(recipient, str) or recipient != self.authorized_recipient:
            raise WhatsAppTransportError("Unauthorized WhatsApp recipient")
        _validate_reply(text, reply_to)
        deadline = monotonic() + _TIMEOUT
        packet = json.dumps([asdict(self), text, reply_to, deadline]).encode("ascii")
        worker = asyncio.create_task(_run_worker(packet))
        try:
            done, _ = await asyncio.wait({worker}, timeout=_TIMEOUT)
            if not done:
                raise WhatsAppTransportError("WhatsApp send timed out")
            result = worker.result()
        except OSError:
            raise WhatsAppTransportError("WhatsApp transport unavailable") from None
        finally:
            if not worker.done():
                worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
        if re.fullmatch(rb"HTTP [1-5][0-9]{2}", result):
            raise WhatsAppTransportError("WhatsApp " + result.decode("ascii"))
        ack = result.decode("ascii") if result.isascii() else None
        if not valid_wamid(ack) or ack == reply_to:
            raise WhatsAppTransportError("Invalid WhatsApp acknowledgement")
        return ack


async def _run_worker(packet: bytes) -> bytes:
    # A blocked DNS lookup, TLS handshake, or read must not leave a sending thread
    # alive after cancellation. While spawning, the child has no data and cannot send.
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve()), "--post-once",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        output, _ = await proc.communicate(packet)
        if proc.returncode != 0:
            raise WhatsAppTransportError("WhatsApp transport failed")
        return output
    finally:
        if proc.returncode is None:
            with suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()


def _unique_keys(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate field")
        result[key] = value
    return result


def _invalid_constant(_: str):
    raise ValueError("Invalid JSON constant")


def _ack_id(raw: bytes, recipient: str, reply_to: str) -> str:
    # Only the verified ID crosses back over stdout. Never relay raw Graph output.
    try:
        ack = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys, parse_constant=_invalid_constant)
    except (ValueError, RecursionError):
        return ""
    if not isinstance(ack, dict) or "error" in ack or ack.get("messaging_product") != "whatsapp":
        return ""
    contacts, messages = ack.get("contacts"), ack.get("messages")
    if not (isinstance(contacts, list) and len(contacts) == 1 and isinstance(contacts[0], dict)
            and contacts[0].get("wa_id") == recipient and contacts[0].get("input", recipient) == recipient
            and isinstance(messages, list) and len(messages) == 1 and isinstance(messages[0], dict)
            and messages[0].get("message_status", "accepted") == "accepted"):
        return ""
    wamid = messages[0].get("id")
    return wamid if valid_wamid(wamid) and wamid != reply_to else ""


def _post_once(cfg: WhatsAppTransport, text: str, reply_to: str, deadline: float) -> str:
    _validate_reply(text, reply_to)
    remaining = min(deadline - monotonic(), _TIMEOUT)
    if not remaining > 0:
        raise TimeoutError
    body = json.dumps({
        "messaging_product": "whatsapp", "recipient_type": "individual", "to": cfg.authorized_recipient,
        "type": "text", "context": {"message_id": reply_to}, "text": {"preview_url": False, "body": text},
    }, ensure_ascii=False).encode("utf-8")
    # Use the system CA store and hostname verification, without ambient TLS key logging.
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    tls.load_default_certs()
    with closing(http.client.HTTPSConnection(_HOST, timeout=remaining, context=tls)) as conn:
        conn.connect()
        if monotonic() >= deadline:
            raise TimeoutError
        # http.client makes one request, with no redirects, retries, or environment proxies.
        conn.request("POST", f"/{cfg.graph_version}/{cfg.phone_number_id}/messages", body, {
            "Authorization": "Bearer " + cfg.access_token, "Content-Type": "application/json",
        })
        with closing(conn.getresponse()) as response:
            if not 200 <= response.status < 300:
                return f"HTTP {response.status:d}"
            if response.length is not None and response.length > _MAX_ACK:
                return ""
            raw = response.read(_MAX_ACK + 1)
            if len(raw) > _MAX_ACK or response.length not in (None, 0):
                return ""
            return _ack_id(raw, cfg.authorized_recipient, reply_to)


def _worker_main() -> int:
    try:
        packet = sys.stdin.buffer.read(_MAX_INPUT + 1)
        if len(packet) > _MAX_INPUT:
            return 1
        config, text, reply_to, deadline = json.loads(packet)
        result = _post_once(WhatsAppTransport(**config), text, reply_to, deadline)
        sys.stdout.buffer.write(result.encode("ascii"))
        return 0
    except (OSError, http.client.HTTPException, TypeError, ValueError, RecursionError, WhatsAppTransportError):
        return 1


if __name__ == "__main__":
    raise SystemExit(_worker_main() if sys.argv[1:] == ["--post-once"] else 1)
