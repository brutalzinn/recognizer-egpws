#!/usr/bin/env python3
"""Train the recognizer on the real speaker, room and microphone.

    python train.py                      # room noise + auto takes of every sound
    python train.py --noise-only         # just (re)record the room noise
    python train.py --manual pull-up     # you play the sound from your source

Auto takes play each assets/ clip through --output and record it with the
microphone. Manual takes record --seconds of audio while you play the sound
yourself (e.g. from the simulator), which captures the exact source you want
recognized. Either way the stretch that best matches the clean clip is cut
out and saved as train/<sound>/<timestamp>.wav. Room noise goes to
train/_noise/ and is mixed into the clean clips as extra templates.
"""

import argparse
import sys
import time
import wave
from pathlib import Path

import numpy as np

from recognizer import (DEFAULT_ASSETS, DEFAULT_TRAIN, NOISE_DIR, SR,
                        audio_files, best_window, frame_rms, label_for,
                        load_audio, load_clean_clips, make_template)

MIN_TAKE_SCORE = 0.3  # below this the take probably missed the sound


def save_wav(path, audio):
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def record(sd, seconds, device, play=None, output=None):
    """Record from device; optionally play a clip on output meanwhile."""
    chunks = []
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                        device=device,
                        callback=lambda d, f, t, s: chunks.append(d[:, 0].copy())):
        if play is None:
            time.sleep(seconds)
        else:
            time.sleep(0.5)
            sd.play(play, SR, device=output)
            sd.wait()
            time.sleep(0.8)
    return np.concatenate(chunks)


def stamp():
    return time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 10**6:06d}"


def save_take(train_dir, stem, clip, dur, audio):
    """Cut the best-matching stretch out of audio and save it."""
    score, start = best_window(audio, make_template(label_for(stem), clip, dur))
    take = audio[start:start + len(clip)]
    level = frame_rms(take).max()
    if score < MIN_TAKE_SCORE:
        print(f"  {label_for(stem)}: skipped, best match only {score:.2f}")
        return
    save_wav(train_dir / stem / f"{stamp()}.wav", take)
    print(f"  {label_for(stem)}: saved (match {score:.2f}, level {level:.3f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", default=DEFAULT_ASSETS, type=Path)
    ap.add_argument("--train-dir", default=DEFAULT_TRAIN, type=Path)
    ap.add_argument("--device", default="HyperX", help="input device")
    ap.add_argument("--output", default=None,
                    help="output device for auto takes (default: system output)")
    ap.add_argument("--takes", type=int, default=5, help="auto takes per sound")
    ap.add_argument("--noise-seconds", type=float, default=10)
    ap.add_argument("--noise-only", action="store_true")
    ap.add_argument("--manual", metavar="SOUND",
                    help="record one take of SOUND (asset file name) "
                         "while you play it")
    ap.add_argument("--seconds", type=float, default=6,
                    help="length of a manual recording")
    args = ap.parse_args()

    import sounddevice as sd

    device = int(args.device) if args.device.isdigit() else args.device
    output = (int(args.output) if args.output and args.output.isdigit()
              else args.output)
    clips = load_clean_clips(args.assets)

    if args.manual:
        stem = Path(args.manual).stem
        if stem not in clips:
            sys.exit(f"unknown sound {stem!r}; choose from: {', '.join(clips)}")
        print(f"Recording {args.seconds:.0f} s: play {label_for(stem)} now...")
        audio = record(sd, args.seconds, device)
        save_take(args.train_dir, stem, *clips[stem], audio)
        return

    print(f"Recording {args.noise_seconds:.0f} s of room noise: "
          "keep the room as it normally is, don't play the sounds...")
    noise = record(sd, args.noise_seconds, device)
    save_wav(args.train_dir / NOISE_DIR / f"{stamp()}.wav", noise)
    print(f"  noise level {np.sqrt((noise ** 2).mean()):.4f} RMS, "
          f"{len(audio_files(args.train_dir / NOISE_DIR))} noise file(s) total")
    if args.noise_only:
        return

    for stem, (clip, dur) in clips.items():
        full = load_audio(
            next(p for p in audio_files(args.assets) if p.stem == stem))
        for _ in range(args.takes):
            audio = record(sd, None, device, play=full, output=output)
            save_take(args.train_dir, stem, clip, dur, audio)


if __name__ == "__main__":
    main()
