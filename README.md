# EGPWS recognizer

Listens to a microphone and recognizes EGPWS (Enhanced Ground Proximity
Warning System) aural alerts such as **PULL UP**, **TERRAIN**, **SINK RATE** and
**WIND SHEAR**, for example as they come out of a flight simulator's speakers.
Each recognized alert is printed with its score and can be POSTed to one or
more webhooks.

```
Listening for: PULL UP, SINK RATE, TERRAIN, WIND SHEAR WIND SHEAR WIND SHEAR (… templates)
15:38:02  PULL UP  (score 0.87)
```

## How it works

1. **Templates.** Every audio file in `assets/` is a sound to recognize; its
   label comes from the file name (`pull-up.mp3` → `PULL UP`). Files are
   decoded to 16 kHz mono, silence is trimmed, and long clips are matched on
   their first 1.5 s only.
2. **Features.** Audio is turned into a log-mel spectrogram (25 ms windows,
   10 ms hop, 40 mel bands from 100 Hz to 7 kHz). Each window is normalized:
   the dynamic range is floored (~35 dB), per-band means are removed and the
   result is z-scored, so the score is a Pearson correlation between −1 and 1
   that ignores volume and a steady background.
3. **Streaming match.** Every 100 ms the newest audio is compared against
   every template at every possible end position. A label scores the best of
   its templates. A detection fires when the top label
   - scores at least the **threshold** (default 0.5),
   - beats the runner-up label by the **margin** (default 0.15),
   - is louder than **min RMS** (default 0.003), and
   - has reached its peak score (the detection is held while the score is
     still rising).

   After a detection the same label is ignored for the length of its clip, so
   one alert is reported once.
4. **Training.** Clean recordings alone score poorly once they pass through a
   real speaker, room and microphone. `train.py` records takes of each sound
   through that real chain (`train/<sound>/*.wav`) and the room's noise
   (`train/_noise/*.wav`). Every clean clip and take becomes a template, and
   each is also mixed with the room noise at 0, 6 and 12 dB SNR, so quiet or
   unclear plays still match.
5. **Webhooks.** Detections are queued per endpoint and delivered by
   background threads, so a slow endpoint never stalls the audio loop.

## Requirements

- Python 3.11+ (uses `tomllib` from the standard library)
- [ffmpeg](https://ffmpeg.org/) on the `PATH` (decodes the assets)
- A microphone; the Makefile defaults to `DEVICE=HyperX`

## Quick start

```sh
make setup          # create .venv and install requirements
make devices        # list input/output devices
make train          # record room noise + 5 takes of each sound
make run            # listen in the foreground (Ctrl+C to stop)
```

Run `make` (or `make help`) to see every target.

### Running

| Command | What it does |
| --- | --- |
| `make run` | Listen in the foreground, also logging to `logs/recognizer.log` |
| `make verbose` | Listen showing live scores for every sound (useful for tuning) |
| `make start` / `make stop` / `make status` | Run in the background |
| `make logs` | Follow the log |

Overrides: `make run DEVICE="EDIFIER" THRESHOLD=0.6 MARGIN=0.2 MIN_RMS=0.002`.

### Training

| Command | What it does |
| --- | --- |
| `make train OUTPUT="Mac mini Speakers" TAKES=5` | Record room noise, then play each asset on `OUTPUT` and record `TAKES` takes |
| `make train-manual SOUND=pull-up SECONDS=8` | Record while you play the sound from the real source (e.g. the simulator) |
| `make train-noise` | Re-record only the room noise, when the room changes |
| `make untrain` | Delete all takes and noise, back to the clean assets |

Takes whose best match with the clean clip is below 0.3 are skipped, since
they probably missed the sound. If detection gets worse, retrain before
changing thresholds.

### Webhooks

Endpoints live in `webhooks.toml` and are loaded by `run` and `start`:

```toml
[[webhook]]
url = "https://example.com/hook"   # required
secret_env = "HOOK_SECRET"         # optional: sign with this env var's value
sounds = ["PULL UP", "TERRAIN"]    # optional: only these sounds (default all)
min_score = 0.6                    # optional: only detections scoring >= this
enabled = false                    # optional: keep the entry, send nothing
```

```sh
make webhook-add URL=https://example.com/hook SOUNDS="pull-up terrain"
make webhooks       # list configured webhooks
make webhook-test   # send one TEST event to every webhook
make start WEBHOOK="https://..."   # one-off extra URL without editing the file
```

Each detection is POSTed as JSON:

```json
{"id": "…", "event": "sound.recognized", "label": "PULL UP",
 "score": 0.87, "detected_at": "2026-12-29T15:38:02.123+00:00",
 "stream_time_s": 12.3}
```

With a secret, the request carries `X-Signature: sha256=<hex HMAC-SHA256 of the
body>`. Network errors, 429 and 5xx are retried with exponential backoff (4
attempts); other 4xx are dropped. Each endpoint has a queue of 100 events.

## Project layout

```
recognizer.py   features, template loading, streaming matcher, CLI
train.py        records takes and room noise into train/
webhooks.py     webhooks.toml config + background delivery
webhooks.toml   configured endpoints
assets/         clean clips, one per sound to recognize
train/          recorded takes (train/<sound>/) and room noise (train/_noise/)
tests/          pytest suite (no microphone or internet needed)
logs/           log and pid file of the background listener
```

To add a new alert, drop its audio file into `assets/` and run `make train`.

## Libraries and why

The project keeps dependencies to a minimum: two runtime packages plus the
standard library.

| Library | Used for | Why this one |
| --- | --- | --- |
| **numpy** | Framing, FFT, mel filterbank, normalization, correlation | Everything the recognizer needs is a few array operations. Writing the log-mel pipeline by hand (about 50 lines) avoids heavy packages like librosa, scipy or torch, keeps install fast and makes each step easy to inspect and tune. |
| **sounddevice** | Microphone capture and playback during training | Thin wrapper over PortAudio with a callback API and NumPy arrays in/out; selects devices by name (`HyperX`) or index and installs as a wheel on macOS without building anything. |
| **ffmpeg** (external binary) | Decoding `assets/` (mp3, m4a, …) to 16 kHz mono | Reads every common format and resamples in one call, so no Python audio decoding/resampling library is needed. |
| **pytest** | Test suite | Fixtures and `tmp_path` keep the tests short; the matcher is tested with synthetic audio and the webhooks against a local `http.server`. |
| Standard library: `urllib`, `threading`, `queue`, `hmac`, `tomllib`, `wave` | Webhook delivery, signing, config, WAV files | A handful of POSTs per minute don't need `requests` or an async stack; a thread and bounded queue per endpoint keep delivery off the audio thread. `tomllib` reads the config without a dependency. |

### Why template matching instead of a speech or ML model

- The sounds are fixed recordings of a known voice, so correlating against
  examples of the exact sound is accurate enough and needs no model training
  or downloaded weights.
- It runs in real time on a CPU with no GPU and no network.
- Adding a sound is just adding a file; adapting to a new room or speaker is
  recording a few takes (`make train`).
- The threshold and margin are easy to reason about: `make verbose` shows the
  live score for every label.

## Tests

```sh
make test
```
