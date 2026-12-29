"""webhooks.toml: loading, adding entries, and per-endpoint filters."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recognizer import Detection, parse_args  # noqa: E402
from test_webhooks import Receiver  # noqa: E402
from webhooks import (ConfigError, Endpoint, WebhookDispatcher,  # noqa: E402
                      add_endpoint, load_config)


def write(tmp_path, text):
    path = tmp_path / "webhooks.toml"
    path.write_text(text)
    return path


# ----------------------------------------------------------------- loading

def test_missing_file_means_no_webhooks(tmp_path):
    assert load_config(tmp_path / "nope.toml") == []


def test_loads_minimal_entry(tmp_path):
    path = write(tmp_path, '[[webhook]]\nurl = "https://a.example/hook"\n')
    assert load_config(path) == [Endpoint("https://a.example/hook")]


def test_loads_all_options(tmp_path):
    path = write(tmp_path, """
[[webhook]]
url = "https://a.example/hook"
secret = "k"
sounds = ["pull-up", "Sink Rate"]
min_score = 0.7
""")
    [e] = load_config(path)
    assert e.secret == "k"
    assert e.sounds == frozenset({"PULL UP", "SINK RATE"})
    assert e.min_score == 0.7


def test_secret_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("HOOK_KEY", "from-env")
    path = write(tmp_path, '[[webhook]]\nurl = "https://a.example"\n'
                           'secret_env = "HOOK_KEY"\n')
    assert load_config(path)[0].secret == "from-env"


def test_missing_secret_env_is_an_error(tmp_path, monkeypatch):
    monkeypatch.delenv("NOT_SET_ANYWHERE", raising=False)
    path = write(tmp_path, '[[webhook]]\nurl = "https://a.example"\n'
                           'secret_env = "NOT_SET_ANYWHERE"\n')
    with pytest.raises(ConfigError, match="NOT_SET_ANYWHERE"):
        load_config(path)


def test_disabled_entries_are_skipped(tmp_path):
    path = write(tmp_path, '[[webhook]]\nurl = "https://a.example"\n'
                           'enabled = false\n'
                           '[[webhook]]\nurl = "https://b.example"\n')
    assert [e.url for e in load_config(path)] == ["https://b.example"]


@pytest.mark.parametrize("text, message", [
    ('[[webhook]]\nsecret = "k"\n', "url"),
    ('[[webhook]]\nurl = "ftp://a.example"\n', "http"),
    ('[[webhook]]\nurl = "https://a.example"\nsound = ["X"]\n', "sound"),
    ('[[webhook]]\nurl = "https://a.example"\nmin_score = 2\n', "min_score"),
    ('[[webhook]\nurl = "https://a.example"\n', "webhooks.toml"),
])
def test_invalid_config_is_reported(tmp_path, text, message):
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, text))


# ------------------------------------------------------------------ adding

def test_add_creates_file_that_loads_back(tmp_path):
    path = tmp_path / "webhooks.toml"
    add_endpoint(path, "https://a.example/hook", secret_env="KEY",
                 sounds=["pull-up"], min_score=0.6)
    add_endpoint(path, "https://b.example/hook")
    text = path.read_text()
    assert text.startswith("#")  # explains the format to whoever opens it
    assert text.count("\n[[webhook]]") == 2  # the header has a commented one
    entries = load_config(path, env={"KEY": "s"})
    assert entries == [
        Endpoint("https://a.example/hook", "s", frozenset({"PULL UP"}), 0.6),
        Endpoint("https://b.example/hook"),
    ]


def test_add_keeps_hand_written_comments(tmp_path):
    path = write(tmp_path, "# my notes\n")
    add_endpoint(path, "https://a.example")
    assert "# my notes" in path.read_text()


def test_add_rejects_duplicates_and_bad_urls(tmp_path):
    path = tmp_path / "webhooks.toml"
    add_endpoint(path, "https://a.example")
    with pytest.raises(ConfigError, match="already"):
        add_endpoint(path, "https://a.example")
    with pytest.raises(ConfigError, match="http"):
        add_endpoint(path, "not-a-url")


def test_add_escapes_quotes(tmp_path):
    path = tmp_path / "webhooks.toml"
    add_endpoint(path, 'https://a.example/?q="x"', secret='a"b\\c')
    [e] = load_config(path)
    assert e.url == 'https://a.example/?q="x"'
    assert e.secret == 'a"b\\c'


# ----------------------------------------------------------------- filters

def deliver(endpoints, *dets):
    d = WebhookDispatcher(endpoints, backoff_s=0.01, log=lambda m: None)
    for det in dets:
        d.dispatch(det)
    d.close()


def test_endpoint_only_gets_its_sounds():
    r = Receiver()
    deliver([Endpoint(r.url, sounds=frozenset({"PULL UP"}))],
            Detection("TERRAIN", 0.9, 1), Detection("PULL UP", 0.9, 2))
    assert [b["label"] for b in r.bodies()] == ["PULL UP"]
    r.stop()


def test_endpoint_min_score():
    r = Receiver()
    deliver([Endpoint(r.url, min_score=0.8)],
            Detection("TERRAIN", 0.6, 1), Detection("TERRAIN", 0.85, 2))
    assert [b["score"] for b in r.bodies()] == [0.85]
    r.stop()


def test_each_endpoint_uses_its_own_secret():
    a, b = Receiver(), Receiver()
    deliver([Endpoint(a.url, secret="ka"), Endpoint(b.url)],
            Detection("TERRAIN", 0.9, 1))
    assert "X-Signature" in a.requests[0][0]
    assert "X-Signature" not in b.requests[0][0]
    a.stop(), b.stop()


# --------------------------------------------------------------------- cli

def test_cli_config_path_default_and_override(tmp_path):
    assert parse_args([]).webhooks_config.name == "webhooks.toml"
    other = tmp_path / "x.toml"
    assert parse_args(["--webhooks-config", str(other)]).webhooks_config == other


def test_endpoints_merge_config_and_cli(tmp_path):
    from recognizer import webhook_endpoints
    path = write(tmp_path, '[[webhook]]\nurl = "https://a.example"\n'
                           'secret = "ka"\n')
    args = parse_args(["--webhooks-config", str(path),
                       "--webhook", "https://b.example",
                       "--webhook-secret", "kb"])
    assert webhook_endpoints(args) == [
        Endpoint("https://a.example", "ka"),
        Endpoint("https://b.example", "kb"),
    ]


def test_test_event_ignores_filters():
    from recognizer import send_test_event
    r = Receiver()
    assert send_test_event([Endpoint(r.url, sounds=frozenset({"PULL UP"}),
                                     min_score=0.99)], secret=None)
    assert r.bodies()[0]["label"] == "TEST"
    r.stop()
