"""Webhook dispatch queue, against a local HTTP server (no internet)."""

import hashlib
import hmac
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recognizer import Detection  # noqa: E402
from webhooks import WebhookDispatcher  # noqa: E402


class Receiver:
    """Records POSTs; answers with the next status in `statuses` (then 200)."""

    def __init__(self, statuses=(), delay_s=0.0):
        self.requests = []
        self.statuses = list(statuses)
        self.delay_s = delay_s
        receiver = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                time.sleep(receiver.delay_s)
                receiver.requests.append((dict(self.headers), body))
                status = receiver.statuses.pop(0) if receiver.statuses else 200
                self.send_response(status)
                self.end_headers()

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/hook"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def bodies(self):
        return [json.loads(b) for _, b in self.requests]

    def stop(self):
        self.server.shutdown()


@pytest.fixture
def receiver():
    r = Receiver()
    yield r
    r.stop()


def dispatcher(urls, **kw):
    kw.setdefault("backoff_s", 0.01)
    kw.setdefault("log", lambda msg: None)
    return WebhookDispatcher(urls, **kw)


DET = Detection("PULL UP", 0.8731, 12.34)


def test_posts_detection_as_json(receiver):
    with dispatcher([receiver.url]) as d:
        d.dispatch(DET)
    [(headers, _)] = receiver.requests
    [body] = receiver.bodies()
    assert headers["Content-Type"] == "application/json"
    assert headers["X-Event-Id"] == body["id"]
    assert body["event"] == "sound.recognized"
    assert body["label"] == "PULL UP"
    assert body["score"] == 0.8731
    assert body["stream_time_s"] == 12.34
    assert body["detected_at"].endswith("+00:00")
    assert d.stats["delivered"] == 1


def test_events_keep_their_order(receiver):
    labels = ["PULL UP", "TERRAIN", "SINK RATE", "WIND SHEAR"]
    with dispatcher([receiver.url]) as d:
        for i, label in enumerate(labels):
            d.dispatch(Detection(label, 0.9, i))
    assert [b["label"] for b in receiver.bodies()] == labels


def test_every_url_receives_the_event():
    a, b = Receiver(), Receiver()
    with dispatcher([a.url, b.url]) as d:
        d.dispatch(DET)
    assert a.bodies()[0]["id"] == b.bodies()[0]["id"]
    a.stop(), b.stop()


def test_dispatch_does_not_block_on_slow_endpoint():
    slow = Receiver(delay_s=0.5)
    d = dispatcher([slow.url])
    start = time.monotonic()
    d.dispatch(DET)
    d.dispatch(DET)
    assert time.monotonic() - start < 0.1
    d.close()
    assert len(slow.requests) == 2
    slow.stop()


@pytest.mark.parametrize("status", [500, 503, 429])
def test_retries_server_errors(status):
    r = Receiver(statuses=[status, status])
    with dispatcher([r.url], attempts=4) as d:
        d.dispatch(DET)
    assert len(r.requests) == 3
    assert len({json.loads(b)["id"] for _, b in r.requests}) == 1
    assert d.stats["delivered"] == 1
    r.stop()


def test_client_errors_are_not_retried():
    r = Receiver(statuses=[400])
    logs = []
    with dispatcher([r.url], log=logs.append) as d:
        d.dispatch(DET)
    assert len(r.requests) == 1
    assert d.stats["failed"] == 1
    assert "HTTP 400" in logs[0]
    r.stop()


def test_gives_up_after_max_attempts():
    r = Receiver(statuses=[500] * 10)
    with dispatcher([r.url], attempts=3) as d:
        d.dispatch(DET)
    assert len(r.requests) == 3
    assert d.stats["failed"] == 1
    r.stop()


def test_unreachable_url_fails_without_raising():
    logs = []
    with dispatcher(["http://127.0.0.1:9/nothing"], attempts=2,
                    log=logs.append) as d:
        d.dispatch(DET)
    assert d.stats["failed"] == 1
    assert "PULL UP" in logs[0]


def test_signs_body_with_secret(receiver):
    with dispatcher([receiver.url], secret="s3cret") as d:
        d.dispatch(DET)
    [(headers, body)] = receiver.requests
    expected = hmac.new(b"s3cret", body, hashlib.sha256).hexdigest()
    assert headers["X-Signature"] == "sha256=" + expected


def test_no_signature_without_secret(receiver):
    with dispatcher([receiver.url]) as d:
        d.dispatch(DET)
    assert "X-Signature" not in receiver.requests[0][0]


def test_full_queue_drops_new_events():
    slow = Receiver(delay_s=0.3)
    with dispatcher([slow.url], max_queue=2) as d:
        for _ in range(6):
            d.dispatch(DET)
        assert d.stats["dropped"] >= 1
    assert len(slow.requests) == 6 - d.stats["dropped"]
    slow.stop()


def test_close_stops_retrying_a_dead_endpoint_quickly():
    r = Receiver(statuses=[500] * 100)
    d = dispatcher([r.url], attempts=100, backoff_s=1.0)
    d.dispatch(DET)
    start = time.monotonic()
    d.close(timeout_s=0.3)
    assert time.monotonic() - start < 1.5
    r.stop()


# ------------------------------------------------------------- cli wiring

from recognizer import parse_args, send_test_event  # noqa: E402


def test_cli_accepts_several_webhooks():
    args = parse_args(["--webhook", "http://a", "--webhook", "http://b",
                       "--webhook-secret", "k"])
    assert args.webhook == ["http://a", "http://b"]
    assert args.webhook_secret == "k"


def test_cli_without_webhooks():
    args = parse_args([])
    assert args.webhook == []
    assert args.webhook_secret is None


def test_cli_reads_secret_from_env(monkeypatch):
    monkeypatch.setenv("WEBHOOK_SECRET", "from-env")
    assert parse_args([]).webhook_secret == "from-env"


def test_send_test_event_delivers_and_reports(receiver):
    assert send_test_event([receiver.url], secret=None) is True
    [body] = receiver.bodies()
    assert body["label"] == "TEST"


def test_send_test_event_reports_failure():
    assert send_test_event(["http://127.0.0.1:9/x"], secret=None,
                           attempts=1) is False
