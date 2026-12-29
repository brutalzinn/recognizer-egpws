"""Deliver recognized sounds to webhook URLs without blocking the audio loop.

Each URL gets its own bounded queue and worker thread, so a slow or dead
endpoint never delays the others or the matcher. Events are POSTed as JSON:

    {"id": "...", "event": "sound.recognized", "label": "PULL UP",
     "score": 0.87, "detected_at": "2026-12-29T15:38:02.123+00:00",
     "stream_time_s": 12.3}

Network errors, 429 and 5xx are retried with exponential backoff; other 4xx
responses are dropped (retrying will not fix them). With a secret, the body
is signed: X-Signature: sha256=<hex HMAC-SHA256 of the body>.

Endpoints live in webhooks.toml (see CONFIG_HEADER), managed with:

    python webhooks.py add https://example.com/hook --sound pull-up
    python webhooks.py list
"""

import argparse
import hashlib
import hmac
import json
import os
import queue
import sys
import threading
import time
import tomllib
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_MAX_QUEUE = 100
DEFAULT_ATTEMPTS = 4
DEFAULT_BACKOFF_S = 0.5  # doubles after each failed attempt
DEFAULT_TIMEOUT_S = 5.0
_STOP = object()

DEFAULT_CONFIG = Path(__file__).resolve().parent / "webhooks.toml"
CONFIG_HEADER = """\
# Webhooks that receive recognized sounds (payload: see webhooks.py).
# Add one with `make webhook-add URL=https://...` or by hand:
#
# [[webhook]]
# url = "https://example.com/hook"   # required
# secret_env = "HOOK_SECRET"         # optional: sign with this env var's value
# secret = "..."                     # optional: or with this literal secret
# sounds = ["PULL UP", "TERRAIN"]    # optional: only these sounds (default all)
# min_score = 0.6                    # optional: only detections scoring >= this
# enabled = false                    # optional: keep the entry, send nothing
"""
_KEYS = {"url", "secret", "secret_env", "sounds", "min_score", "enabled"}


class ConfigError(ValueError):
    pass


def sound_label(name):
    """Same naming as recognizer.label_for: pull-up -> PULL UP."""
    return name.replace("-", " ").replace("_", " ").upper()


@dataclass(frozen=True)
class Endpoint:
    url: str
    secret: str | None = None
    sounds: frozenset | None = None  # labels to send; None = all
    min_score: float = 0.0

    def wants(self, det):
        return ((self.sounds is None or det.label in self.sounds)
                and det.score >= self.min_score)


def _check_url(url, where):
    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        raise ConfigError(f"{where}: url must start with http:// or https://")


def _read_toml(path):
    try:
        return tomllib.loads(Path(path).read_text())
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{Path(path).name}: {e}") from None


def load_config(path=DEFAULT_CONFIG, env=None):
    """Enabled endpoints from a webhooks.toml; [] if the file is missing."""
    path = Path(path)
    if not path.exists():
        return []
    env = os.environ if env is None else env
    data = _read_toml(path)
    if extra := set(data) - {"webhook"}:
        raise ConfigError(f"{path.name}: unknown section(s) {sorted(extra)}")
    endpoints = []
    for i, entry in enumerate(data.get("webhook", []), 1):
        where = f"{path.name} webhook #{i}"
        if extra := set(entry) - _KEYS:
            raise ConfigError(f"{where}: unknown key(s) {sorted(extra)}, "
                              f"expected some of {sorted(_KEYS)}")
        if "url" not in entry:
            raise ConfigError(f"{where}: missing url")
        _check_url(entry["url"], where)
        if not entry.get("enabled", True):
            continue
        secret = entry.get("secret")
        if name := entry.get("secret_env"):
            if name not in env:
                raise ConfigError(f"{where}: environment variable {name} "
                                  "(secret_env) is not set")
            secret = env[name]
        sounds = entry.get("sounds")
        if sounds is not None:
            sounds = frozenset(sound_label(x) for x in sounds)
        min_score = entry.get("min_score", 0.0)
        if not isinstance(min_score, (int, float)) or not -1 <= min_score <= 1:
            raise ConfigError(f"{where}: min_score must be between -1 and 1")
        endpoints.append(Endpoint(entry["url"], secret, sounds,
                                  float(min_score)))
    return endpoints


def add_endpoint(path=DEFAULT_CONFIG, url="", secret=None, secret_env=None,
                 sounds=None, min_score=None):
    """Append a [[webhook]] entry, creating the file if needed."""
    path = Path(path)
    _check_url(url, "webhook")
    existing = _read_toml(path).get("webhook", []) if path.exists() else []
    if any(e.get("url") == url for e in existing):
        raise ConfigError(f"{url} is already in {path.name}")
    q = json.dumps  # JSON strings are valid TOML basic strings
    lines = ["[[webhook]]", f"url = {q(url)}"]
    if secret_env:
        lines.append(f"secret_env = {q(secret_env)}")
    if secret:
        lines.append(f"secret = {q(secret)}")
    if sounds:
        lines.append(f"sounds = [{', '.join(q(sound_label(x)) for x in sounds)}]")
    if min_score is not None:
        lines.append(f"min_score = {float(min_score)}")
    text = path.read_text() if path.exists() else CONFIG_HEADER
    if text and not text.endswith("\n"):
        text += "\n"
    path.write_text(text + "\n" + "\n".join(lines) + "\n")


def detection_event(det):
    """JSON-ready payload for a recognizer.Detection."""
    return {
        "id": str(uuid.uuid4()),
        "event": "sound.recognized",
        "label": det.label,
        "score": round(det.score, 4),
        "detected_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "stream_time_s": round(det.time_s, 3),
    }


def sign(secret, body):
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


class _Worker:
    def __init__(self, endpoint, dispatcher):
        self.endpoint = endpoint
        self.url = endpoint.url
        self.secret = endpoint.secret or dispatcher.secret
        self.d = dispatcher
        self.q = queue.Queue(maxsize=dispatcher.max_queue)
        self.thread = threading.Thread(target=self._run, daemon=True,
                                       name=f"webhook {self.url}")
        self.thread.start()

    def _run(self):
        while True:
            event = self.q.get()
            try:
                if event is _STOP:
                    return
                self._deliver(event)
            finally:
                self.q.task_done()

    def _deliver(self, event):
        body = json.dumps(event).encode()
        headers = {"Content-Type": "application/json",
                   "User-Agent": "egpws-recognizer",
                   "X-Event-Id": event["id"]}
        if self.secret:
            headers["X-Signature"] = sign(self.secret, body)
        delay = self.d.backoff_s
        for attempt in range(1, self.d.attempts + 1):
            req = urllib.request.Request(self.url, body, headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.d.timeout_s):
                    self.d._count("delivered")
                    return
            except urllib.error.HTTPError as e:
                retry = e.code == 429 or e.code >= 500
                reason = f"HTTP {e.code}"
            except (urllib.error.URLError, OSError) as e:
                retry = True
                reason = str(getattr(e, "reason", e))
            if not retry or attempt == self.d.attempts:
                break
            if self.d.closing.wait(delay):  # shutting down: stop waiting
                break
            delay *= 2
        self.d._count("failed")
        self.d.log(f"webhook {self.url}: dropped {event['label']} "
                   f"after {attempt} attempt(s): {reason}")


class WebhookDispatcher:
    """Queue detections and POST them to every endpoint in the background.

    endpoints are Endpoint objects or plain URL strings (signed with secret).
    """

    def __init__(self, endpoints, secret=None, max_queue=DEFAULT_MAX_QUEUE,
                 attempts=DEFAULT_ATTEMPTS, backoff_s=DEFAULT_BACKOFF_S,
                 timeout_s=DEFAULT_TIMEOUT_S, log=None):
        self.secret = secret
        self.max_queue = max_queue
        self.attempts = max(1, attempts)
        self.backoff_s = backoff_s
        self.timeout_s = timeout_s
        self.log = log or (lambda msg: print(msg, file=sys.stderr, flush=True))
        self.closing = threading.Event()
        self.stats = {"queued": 0, "delivered": 0, "failed": 0, "dropped": 0}
        self._lock = threading.Lock()
        self.workers = [_Worker(e if isinstance(e, Endpoint) else Endpoint(e),
                                self) for e in endpoints]

    def _count(self, key):
        with self._lock:
            self.stats[key] += 1

    def dispatch(self, det):
        """Queue a detection for every endpoint that wants it. Never blocks."""
        event = detection_event(det)
        for w in self.workers:
            if not w.endpoint.wants(det):
                continue
            try:
                w.q.put_nowait(event)
                self._count("queued")
            except queue.Full:
                self._count("dropped")
                self.log(f"webhook {w.url}: queue full, dropped {det.label}")

    def close(self, timeout_s=10.0):
        """Deliver what is queued (up to timeout_s), then stop the workers."""
        deadline = time.monotonic() + timeout_s
        for w in self.workers:
            while True:  # the queue may be full; wait for room for _STOP
                try:
                    w.q.put(_STOP, timeout=0.1)
                    break
                except queue.Full:
                    if time.monotonic() >= deadline:
                        break
        for w in self.workers:
            w.thread.join(max(0.0, deadline - time.monotonic()))
        self.closing.set()  # cut any remaining retry waits short
        for w in self.workers:
            w.thread.join(1.0)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# --------------------------------------------------------------------- cli

def main(argv=None):
    ap = argparse.ArgumentParser(description="Manage webhooks.toml.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    sub = ap.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add", help="add a webhook")
    add.add_argument("url")
    add.add_argument("--secret-env", help="sign with this env var's value")
    add.add_argument("--secret", help="sign with this secret (stored in file)")
    add.add_argument("--sound", action="append", dest="sounds",
                     help="only send this sound (repeatable; default all)")
    add.add_argument("--min-score", type=float)
    sub.add_parser("list", help="show the configured webhooks")
    args = ap.parse_args(argv)

    try:
        if args.cmd == "add":
            add_endpoint(args.config, args.url, args.secret, args.secret_env,
                         args.sounds, args.min_score)
            print(f"added {args.url} to {args.config}")
        endpoints = load_config(args.config)
    except ConfigError as e:
        sys.exit(f"error: {e}")
    if args.cmd == "list":
        if not endpoints:
            print(f"no webhooks in {args.config}")
        for e in endpoints:
            sounds = ", ".join(sorted(e.sounds)) if e.sounds else "all sounds"
            extra = f", score >= {e.min_score}" if e.min_score else ""
            signed = ", signed" if e.secret else ""
            print(f"{e.url}  ({sounds}{extra}{signed})")


if __name__ == "__main__":
    main()
