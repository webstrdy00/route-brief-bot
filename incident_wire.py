"""Single fixed-host ITS event GET. The child can be killed even inside DNS or a partial HTTP header."""

import json
import ssl
import subprocess
import sys
import time
from contextlib import closing
from dataclasses import dataclass
from http.client import HTTPSConnection
from pathlib import Path

TIMEOUT = 4.0
MAX_BYTES = 1024 * 1024


@dataclass(frozen=True, repr=False)
class Reply:
    status: int
    body: bytes
    date: str | None
    age: str | None = None


def _request_once(query: str, deadline: float) -> Reply:
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    tls.load_default_certs()
    with closing(HTTPSConnection('openapi.its.go.kr', 9443, timeout=TIMEOUT, context=tls)) as connection:
        connection.connect()
        if time.monotonic() >= deadline:
            raise TimeoutError
        connection.request('GET', '/eventInfo?' + query, headers={'Accept': 'application/xml', 'Cache-Control': 'no-cache'})
        with connection.getresponse() as response:
            # Do not read bodies on redirects/auth failures. No redirects, retries or proxy discovery.
            body = response.read(MAX_BYTES + 1) if response.status in (200, 400) else b''
            if response.status in (200, 400) and response.length not in (0, None):
                raise ValueError('incomplete or oversized response')
            return Reply(response.status, body, response.getheader('Date'), response.getheader('Age'))


def _worker() -> int:
    try:
        packet = sys.stdin.buffer.read(16385)
        if len(packet) > 16384:
            return 1
        query, deadline = json.loads(packet)
        if not time.monotonic() < deadline <= time.monotonic() + TIMEOUT:
            return 2
        reply = _request_once(query, deadline)
        if any(v is not None and len(v) > 128 for v in (reply.date, reply.age)):
            return 1
        meta = json.dumps([reply.status, reply.date, reply.age]).encode('ascii')
        sys.stdout.buffer.write(meta + b'\n' + reply.body)
        return 0
    except TimeoutError:
        return 2
    except Exception:
        return 1  # Never print the query, headers, exception or credential.


def send(query: str) -> Reply:
    # Only stdin carries the key. A socket timeout alone cannot bound getaddrinfo or slow headers.
    deadline = time.monotonic() + TIMEOUT
    try:
        result = subprocess.run(
            [sys.executable, '-I', '-S', '-B', str(Path(__file__).resolve()), '--event-once'],
            input=json.dumps([query, deadline]).encode('ascii'), timeout=TIMEOUT,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        raise TimeoutError from None  # run() kills and waits for the child before raising.
    if result.returncode == 2 or time.monotonic() >= deadline:
        raise TimeoutError
    if result.returncode != 0:
        raise OSError('ITS event worker unavailable')
    header, _, body = result.stdout.partition(b'\n')
    status, date, age = json.loads(header)
    return Reply(status, body, date, age)


if __name__ == '__main__':
    raise SystemExit(_worker() if sys.argv[1:] == ['--event-once'] else 1)
