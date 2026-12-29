"""Behavior of the streaming matcher, fed synthetic audio (no microphone)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recognizer import (DEFAULT_ASSETS, SR, TemplateMatcher, load_audio,  # noqa: E402
                        load_templates)


def label_of(path):
    return path.stem.replace("-", " ").replace("_", " ").upper()


ASSET_PATHS = sorted(p for p in DEFAULT_ASSETS.iterdir() if p.suffix == ".mp3")


@pytest.fixture(scope="module")
def templates():
    return load_templates(DEFAULT_ASSETS)


@pytest.fixture(scope="module")
def clips():
    return {label_of(p): load_audio(p) for p in ASSET_PATHS}


def silence(seconds):
    return np.zeros(int(seconds * SR), np.float32)


def add_noise(signal, level, seed=0):
    rng = np.random.default_rng(seed)
    return signal + (rng.standard_normal(len(signal)) * level).astype(np.float32)


def detect(templates, signal):
    matcher = TemplateMatcher(templates)
    dets = []
    for i in range(0, len(signal), 1000):  # chunk size unrelated to BLOCK
        dets += matcher.process(signal[i:i + 1000])
    return dets + matcher.flush()


def test_every_asset_becomes_a_template(templates):
    assert [t.label for t in templates] == [label_of(p) for p in ASSET_PATHS]


def test_long_templates_are_capped(templates):
    assert all(t.n_samples <= 1.5 * SR for t in templates)


CONDITIONS = {
    "clean": (1.0, None),
    "quiet": (0.3, None),
    "snr20": (1.0, 20),
    "snr10": (1.0, 10),
    "quiet_snr10": (0.3, 10),
}


@pytest.mark.parametrize("condition", CONDITIONS)
@pytest.mark.parametrize("path", ASSET_PATHS, ids=lambda p: p.stem)
def test_clip_detected_exactly_once(templates, clips, path, condition):
    gain, snr = CONDITIONS[condition]
    clip = clips[label_of(path)] * gain
    signal = np.concatenate([silence(0.7), clip, silence(1.0)])
    if snr:
        rms = np.sqrt((clip ** 2).mean())
        signal = add_noise(signal, rms / 10 ** (snr / 20))
    assert [d.label for d in detect(templates, signal)] == [label_of(path)]


def test_back_to_back_sequence(templates, clips):
    parts = []
    for clip in clips.values():
        parts += [silence(0.5), clip]
    signal = add_noise(np.concatenate(parts + [silence(1.0)]), 0.003)
    assert [d.label for d in detect(templates, signal)] == list(clips)


def test_detection_reports_peak_score(templates, clips):
    label = label_of(ASSET_PATHS[0])
    signal = np.concatenate([silence(0.7), clips[label], silence(1.0)])
    [det] = detect(templates, signal)
    assert det.score > 0.95


@pytest.mark.parametrize("name", ["silence", "white_noise", "loud_noise", "tone"])
def test_no_false_positives(templates, name):
    t = np.arange(5 * SR) / SR
    signal = {
        "silence": silence(5),
        "white_noise": add_noise(silence(5), 0.05),
        "loud_noise": add_noise(silence(5), 0.3),
        "tone": (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32),
    }[name]
    assert detect(templates, signal) == []


def test_noise_starting_after_silence_is_not_detected(templates):
    signal = np.concatenate([silence(1.0), add_noise(silence(3.0), 0.05)])
    assert detect(templates, signal) == []


# ---------------------------------------------------------------- training

from recognizer import best_window, label_for, mix_noise  # noqa: E402
from train import save_wav  # noqa: E402


def test_mix_noise_hits_requested_snr():
    rng = np.random.default_rng(1)
    clip = np.sin(np.arange(SR) / 5).astype(np.float32)
    noise = add_noise(silence(2), 0.1, seed=2)
    mixed = mix_noise(clip, noise, 6, rng)
    added = mixed - clip
    snr = 20 * np.log10(np.sqrt((clip ** 2).mean()) / np.sqrt((added ** 2).mean()))
    assert abs(snr - 6) < 0.1


def test_best_window_finds_the_clip(templates, clips):
    t = templates[0]
    clip = clips[t.label]
    signal = add_noise(np.concatenate([silence(1.0), clip, silence(1.0)]), 0.003)
    score, start = best_window(signal, t)
    assert score > 0.8
    # the template is the trimmed clip, so it sits inside the full clip
    assert SR <= start <= SR + len(clip) - t.n_samples


@pytest.fixture(scope="module")
def trained_dir(tmp_path_factory, clips):
    """A train/ dir with a quieter, noisier take per sound plus room noise."""
    root = tmp_path_factory.mktemp("train")
    for path in ASSET_PATHS:
        take = add_noise(clips[label_of(path)][:SR] * 0.2, 0.01, seed=3)
        save_wav(root / path.stem / "take.wav", take)
    save_wav(root / "_noise" / "room.wav", add_noise(silence(3), 0.02, seed=4))
    return root


def test_training_adds_templates_under_the_same_labels(trained_dir):
    trained = load_templates(DEFAULT_ASSETS, train_dir=trained_dir)
    labels = [label_of(p) for p in ASSET_PATHS]
    # per sound: clean + 1 take, each also mixed with 1 noise file at 3 SNRs
    assert len(trained) == len(labels) * 8
    assert {t.label for t in trained} == set(labels)
    assert all(label_for(p.stem) in labels for p in ASSET_PATHS)


def test_trained_matcher_detects_each_clip_once(trained_dir, clips):
    trained = load_templates(DEFAULT_ASSETS, train_dir=trained_dir)
    for path in ASSET_PATHS:
        signal = add_noise(np.concatenate(
            [silence(0.7), clips[label_of(path)] * 0.3, silence(1.0)]), 0.003)
        assert [d.label for d in detect(trained, signal)] == [label_of(path)]


def test_margin_blocks_ambiguous_winner(templates, clips):
    label = label_of(ASSET_PATHS[0])
    signal = np.concatenate([silence(0.7), clips[label], silence(1.0)])
    matcher = TemplateMatcher(templates, threshold=0.5, margin=1.5)
    dets = matcher.process(signal) + matcher.flush()
    assert dets == []
