#!/usr/bin/env python3
"""Listen to the microphone and recognize the sounds stored in assets/.

Each file in assets/ (mp3/wav/...) is a template; its label is the file name.
Matching is done by correlating normalized log-mel spectrograms of the live
audio against every template.

Training (see train.py) adds more templates per sound: takes recorded through
the real speaker/room/microphone in train/<sound>/, and copies of each clean
clip mixed with the room noise recorded in train/_noise/. A label scores the
best match among all of its templates.
"""

import argparse
import os
import queue
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SR = 16000
WIN = 400  # 25 ms
HOP = 160  # 10 ms
NFFT = 512
N_MELS = 40
FMIN, FMAX = 100.0, 7000.0
BLOCK = 1600  # 100 ms of audio per processing step
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".aiff"}

DEFAULT_ASSETS = Path(__file__).resolve().parent / "assets"
DEFAULT_TRAIN = Path(__file__).resolve().parent / "train"
DEFAULT_WEBHOOKS = Path(__file__).resolve().parent / "webhooks.toml"
NOISE_DIR = "_noise"
NOISE_SNRS_DB = (0, 6, 12)  # clean clips are mixed with room noise at these
DEFAULT_THRESHOLD = 0.5  # tuned on held-out speaker->room->mic plays
DEFAULT_MIN_RMS = 0.003
DEFAULT_MARGIN = 0.15  # the winner must beat the runner-up label by this much
DYNAMIC_RANGE = 8.0  # natural-log power units, about 35 dB
MAX_TEMPLATE_S = 1.5  # long clips are matched on their start only


# ---------------------------------------------------------------- features

def _mel_filterbank():
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(FMIN), hz_to_mel(FMAX), N_MELS + 2)
    bins = np.floor((NFFT + 1) * mel_to_hz(mels) / SR).astype(int)
    fb = np.zeros((N_MELS, NFFT // 2 + 1), dtype=np.float32)
    for i in range(N_MELS):
        lo, mid, hi = bins[i], bins[i + 1], bins[i + 2]
        if mid > lo:
            fb[i, lo:mid] = (np.arange(lo, mid) - lo) / (mid - lo)
        if hi > mid:
            fb[i, mid:hi] = (hi - np.arange(mid, hi)) / (hi - mid)
    return fb


MEL_FB = _mel_filterbank()
WINDOW = np.hanning(WIN).astype(np.float32)


def frame_signal(x):
    if len(x) < WIN:
        return np.zeros((0, WIN), dtype=np.float32)
    n = 1 + (len(x) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    return x[idx]


def logmel(x):
    """Log-mel spectrogram, shape (frames, N_MELS)."""
    frames = frame_signal(x) * WINDOW
    power = np.abs(np.fft.rfft(frames, NFFT)) ** 2
    return np.log(power @ MEL_FB.T + 1e-8).astype(np.float32)


def normalize(feats):
    """Floor the dynamic range, remove per-band means, z-score, flatten.

    The floor makes digital silence and quiet background noise look alike.
    The dot product of two normalized vectors divided by their length is
    their Pearson correlation.
    """
    f = np.maximum(feats, feats.max() - DYNAMIC_RANGE)
    f = f - f.mean(axis=0, keepdims=True)
    v = f.ravel()
    return (v - v.mean()) / (v.std() + 1e-8)


def frame_rms(x):
    frames = frame_signal(x)
    return np.sqrt((frames ** 2).mean(axis=1) + 1e-12)


# --------------------------------------------------------------- templates

def load_audio(path):
    """Decode any audio file to 16 kHz mono float32 using ffmpeg."""
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR),
         "-f", "f32le", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def trim(x, max_s=None, rel_db=-20.0):
    """Trim leading/trailing silence; optionally cap the clip at max_s."""
    rms = frame_rms(x)
    if len(rms) == 0:
        return x
    idx = np.flatnonzero(rms > rms.max() * 10 ** (rel_db / 20))
    x = x[idx[0] * HOP: idx[-1] * HOP + WIN]
    if max_s:
        x = x[:int(max_s * SR)]
    return x


@dataclass
class Template:
    label: str
    vec: np.ndarray  # normalized features
    n_frames: int
    n_samples: int
    refractory_s: float  # duration of the original clip


def label_for(stem):
    return stem.replace("-", " ").replace("_", " ").upper()


def make_template(label, clip, refractory_s):
    feats = logmel(clip)
    return Template(label, normalize(feats), len(feats), len(clip),
                    refractory_s)


def audio_files(directory):
    directory = Path(directory)
    if not directory.is_dir():
        return []
    return [p for p in sorted(directory.iterdir())
            if p.suffix.lower() in AUDIO_EXTS]


def mix_noise(clip, noise, snr_db, rng):
    """Add a random stretch of noise to clip at the given signal/noise ratio."""
    if len(noise) < len(clip):
        noise = np.tile(noise, len(clip) // len(noise) + 1)
    start = rng.integers(0, len(noise) - len(clip) + 1)
    seg = noise[start:start + len(clip)]
    gain = (np.sqrt((clip ** 2).mean()) / (np.sqrt((seg ** 2).mean()) + 1e-12)
            / 10 ** (snr_db / 20))
    return (clip + gain * seg).astype(np.float32)


def load_clean_clips(assets_dir, max_s=MAX_TEMPLATE_S):
    """{stem: (trimmed clip, duration of the whole file in seconds)}"""
    clips = {}
    for path in audio_files(assets_dir):
        audio = load_audio(path)
        clips[path.stem] = (trim(audio, max_s), len(audio) / SR)
    if not clips:
        sys.exit(f"No audio files found in {assets_dir}")
    return clips


def load_templates(assets_dir, max_s=MAX_TEMPLATE_S, train_dir=None,
                   snrs_db=NOISE_SNRS_DB):
    clips = load_clean_clips(assets_dir, max_s)
    templates = [make_template(label_for(stem), clip, dur)
                 for stem, (clip, dur) in clips.items()]
    if train_dir is None:
        return templates

    rng = np.random.default_rng(0)
    noises = [load_audio(p) for p in audio_files(Path(train_dir) / NOISE_DIR)]
    for stem, (clip, dur) in clips.items():
        label = label_for(stem)
        # the clean clip plus every take recorded through the real channel,
        # each also mixed with room noise to cover quieter, less clear plays
        takes = [load_audio(p) for p in audio_files(Path(train_dir) / stem)]
        for i, take in enumerate([clip] + takes):
            if i:
                templates.append(make_template(label, take, dur))
            for noise in noises:
                for snr in snrs_db:
                    templates.append(make_template(
                        label, mix_noise(take, noise, snr, rng), dur))
    return templates


def best_window(audio, template):
    """(score, start sample) of the stretch of audio most like template."""
    feats = logmel(audio)
    best = (-1.0, 0)
    for start in range(len(feats) - template.n_frames + 1):
        win = feats[start:start + template.n_frames]
        s = float(normalize(win) @ template.vec) / len(template.vec)
        best = max(best, (s, start * HOP))
    return best


# ----------------------------------------------------------------- matcher

@dataclass
class Detection:
    label: str
    score: float
    time_s: float  # stream time at which the sound ended


class TemplateMatcher:
    """Streaming matcher: feed audio blocks, get detections back."""

    def __init__(self, templates, threshold=DEFAULT_THRESHOLD,
                 min_rms=DEFAULT_MIN_RMS, margin=DEFAULT_MARGIN):
        self.templates = templates
        self.margin = margin
        self.refractory = {t.label: t.refractory_s for t in templates}
        self.threshold = threshold
        self.min_rms = min_rms
        longest = max(t.n_samples for t in templates)
        # enough history for the longest template plus one block of offsets
        self.buf_len = longest + BLOCK + WIN
        self.buf = np.zeros(self.buf_len, dtype=np.float32)
        self.pending = np.zeros(0, dtype=np.float32)
        self.total = 0  # samples processed
        self.blocked_until = {t.label: -1.0 for t in templates}
        self.last_scores = {}
        self.candidate = None  # best detection still rising

    def process(self, samples):
        samples = np.asarray(samples, dtype=np.float32).ravel()
        self.pending = np.concatenate([self.pending, samples])
        detections = []
        while len(self.pending) >= BLOCK:
            block, self.pending = self.pending[:BLOCK], self.pending[BLOCK:]
            detections += self._step(block)
        return detections

    def flush(self):
        """Push trailing silence so sounds at the very end are evaluated."""
        return self.process(np.zeros(self.buf_len, dtype=np.float32))

    def _step(self, block):
        self.buf = np.concatenate([self.buf[BLOCK:], block])
        self.total += BLOCK
        now = self.total / SR
        feats = logmel(self.buf)
        rms = frame_rms(self.buf)
        n = len(feats)
        offsets = BLOCK // HOP  # candidate end frames inside the new block

        scores = dict.fromkeys(self.refractory, -1.0)
        for t in self.templates:
            best = scores[t.label]
            for end in range(n - offsets + 1, n + 1):
                start = end - t.n_frames
                if start < 0:
                    continue
                if rms[start:end].mean() < self.min_rms:
                    continue
                s = float(normalize(feats[start:end]) @ t.vec) / len(t.vec)
                best = max(best, s)
            scores[t.label] = best
        self.last_scores = scores

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        label, score = ranked[0]
        runner_up = ranked[1][1] if len(ranked) > 1 else -1.0
        if (score >= self.threshold and score - runner_up >= self.margin
                and now >= self.blocked_until[label]
                and (self.candidate is None or score > self.candidate.score)):
            self.candidate = Detection(label, score, now)
            return []
        # Score stopped rising: the previous candidate was the peak.
        if self.candidate is None:
            return []
        det, self.candidate = self.candidate, None
        self.blocked_until[det.label] = det.time_s + self.refractory[det.label]
        return [det]


# --------------------------------------------------------------------- cli

def webhook_endpoints(args):
    """Endpoints from the config file plus any --webhook URLs."""
    from webhooks import Endpoint, load_config

    return (load_config(args.webhooks_config)
            + [Endpoint(u, args.webhook_secret) for u in args.webhook])


def send_test_event(endpoints, secret, attempts=None):
    """POST one sample detection to every endpoint, ignoring their sound and
    score filters; True if all delivered."""
    from webhooks import DEFAULT_ATTEMPTS, Endpoint, WebhookDispatcher

    endpoints = [Endpoint(e.url, e.secret) if isinstance(e, Endpoint) else e
                 for e in endpoints]
    d = WebhookDispatcher(endpoints, secret,
                          attempts=attempts or DEFAULT_ATTEMPTS)
    d.dispatch(Detection("TEST", 1.0, 0.0))
    d.close()
    return d.stats["delivered"] == len(endpoints)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assets", default=DEFAULT_ASSETS, type=Path)
    ap.add_argument("--train-dir", default=DEFAULT_TRAIN, type=Path,
                    help="recorded takes and room noise from train.py")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--margin", type=float, default=DEFAULT_MARGIN,
                    help="how far the best sound must beat the next one")
    ap.add_argument("--min-rms", type=float, default=DEFAULT_MIN_RMS,
                    help="ignore audio quieter than this (0..1 full scale)")
    ap.add_argument("--device", default=None,
                    help="input device index or name (see --list-devices)")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--max-template-sec", type=float, default=MAX_TEMPLATE_S,
                    help="match only the first N seconds of long clips "
                         "(0 = whole clip)")
    ap.add_argument("--verbose", action="store_true",
                    help="print every label's score continuously")
    ap.add_argument("--webhooks-config", type=Path, default=DEFAULT_WEBHOOKS,
                    help="webhook endpoints file (default: webhooks.toml)")
    ap.add_argument("--webhook", action="append", default=[], metavar="URL",
                    help="also POST each detection here as JSON (repeatable)")
    ap.add_argument("--webhook-secret", default=os.environ.get("WEBHOOK_SECRET"),
                    help="sign webhook bodies with HMAC-SHA256 "
                         "(default: $WEBHOOK_SECRET)")
    ap.add_argument("--webhook-test", action="store_true",
                    help="send one TEST event to the webhooks and exit")
    return ap.parse_args(argv)


def main():
    args = parse_args()

    import sounddevice as sd

    if args.list_devices:
        print(sd.query_devices())
        return
    from webhooks import ConfigError
    try:
        endpoints = webhook_endpoints(args)
    except ConfigError as e:
        sys.exit(f"error: {e}")
    if args.webhook_test:
        if not endpoints:
            sys.exit(f"no webhooks: add one to {args.webhooks_config.name} "
                     "(make webhook-add URL=...) or pass --webhook URL")
        ok = send_test_event(endpoints, args.webhook_secret)
        print("delivered to " + ", ".join(e.url for e in endpoints) if ok
              else "failed (see errors above)")
        sys.exit(0 if ok else 1)

    device = int(args.device) if args.device and args.device.isdigit() else args.device
    templates = load_templates(args.assets, args.max_template_sec or None,
                               args.train_dir)
    matcher = TemplateMatcher(templates, args.threshold, args.min_rms,
                              args.margin)
    print("Listening for: " + ", ".join(matcher.refractory)
          + f" ({len(templates)} templates)")
    dispatcher = None
    if endpoints:
        from webhooks import WebhookDispatcher
        dispatcher = WebhookDispatcher(endpoints)
        print("Webhooks: " + ", ".join(e.url for e in endpoints))
    print("Press Ctrl+C to stop.\n")

    q = queue.Queue()

    def callback(indata, frames, time_info, status):
        if status:
            print(status, file=sys.stderr)
        q.put(indata[:, 0].copy())

    try:
        with sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                            blocksize=BLOCK, device=device, callback=callback):
            while True:
                try:
                    block = q.get(timeout=1.0)
                except queue.Empty:
                    print("warning: no audio from input device", file=sys.stderr)
                    continue
                for d in matcher.process(block):
                    stamp = time.strftime("%H:%M:%S")
                    print(f"{stamp}  {d.label}  (score {d.score:.2f})", flush=True)
                    if dispatcher:
                        dispatcher.dispatch(d)
                if args.verbose:
                    line = "  ".join(f"{k[:12]:>12} {v:5.2f}"
                                     for k, v in matcher.last_scores.items())
                    print("\r" + line, end="", flush=True)
    except KeyboardInterrupt:
        print()
    finally:
        if dispatcher:
            dispatcher.close()


if __name__ == "__main__":
    main()
