# granola-et

granola-et is an unofficial macOS companion for people who record Estonian meetings in [Granola](https://granola.ai). It transcribes locally with TalTech's Estonian Whisper model and sends text in batches to a separate private Granola note while the meeting is still running. Granola's original note stays unchanged.

In a five-minute simulation, the first part was readable from Granola before the audio finished. All 11 parts landed in one note. On 40 Estonian test clips, TalTech had a lower word error rate than multilingual Whisper on the same audio. See [the benchmark and its limits](#accuracy).

[Install on your Mac](#install)

> **Early preview.** Tested on one Apple Silicon Mac in December 2026. Live import was verified with simulated audio, not a real meeting.

## Install

You need:

- An Apple Silicon Mac with macOS 14.4 or later (for the system-audio capture API)
- The Granola desktop app and account
- Xcode Command Line Tools (`xcode-select --install`), [Homebrew](https://brew.sh) and [uv](https://docs.astral.sh/uv/)
- About 3.2 GB of disk for the models

```bash
brew install whisper.cpp ffmpeg
git clone https://github.com/Jonksar/granola-et.git ~/granola-et
cd ~/granola-et && ./install.sh
processor/.venv/bin/granola-et login
```

`./install.sh` downloads the models, builds the small capture app, and starts two background agents. `granola-et login` opens Granola's sign-in page in your browser; it uses Granola's official MCP connection and stores its token in your macOS Keychain.

macOS may ask whether "Granola Estonian Transcripts" may use the microphone and record system audio. Allow both if you want it to capture both channels. A rebuild can trigger the prompts again.

**Recording and privacy.** Get participants' consent where required before recording. The companion uses Granola's microphone activity as a signal, not an official recording-state API. Its system audio tap can pick up other apps playing sound during capture, and it captures before it knows the meeting's language. Audio stays on the Mac; Estonian transcript text is sent to Granola. Local queue data is deleted on successful processing or when a job is skipped; failed jobs may be kept for up to seven days. [Stop or uninstall the companion](#commands).

To check it works without a meeting, `processor/.venv/bin/granola-et selftest` imports a note titled "granola-et TEST - safe to delete" into your Granola.

## What you get, and what you don't

- **A separate note, not a replacement.** Granola's API can add notes but not edit its own transcripts, so its original note and summary stay as they were. Granola writes a summary for the new note too.
- **Two speaker labels.** Lines are labelled "Microphone" (you and anyone in the room) and "System audio" (everyone on the call). It does not guess names.
- **Live in batches.** Updates start once the language check has enough speech. After Granola stops, the watcher normally waits two minutes in case recording resumes, then sends the final part.
- **Numbers as words.** The Estonian model writes "kaksteist tuhat viissada eurot" rather than "12 500 eurot".
- **Estonian only.** If the meeting is in another language, or under a minute of speech, nothing is created.

## Accuracy

Word error rate (WER) is the share of words transcribed wrongly; lower is better. Measured December 2026 on an M-series Mac with whisper.cpp 1.9.6.

| Test | Estonian model (used here) | Multilingual Whisper large-v3-turbo |
|---|---|---|
| 40 distinct sentences, one recording per sentence, [FLEURS](https://huggingface.co/datasets/google/fleurs) Estonian test set | **12.4%** | 18.7% |
| Test script in a synthetic voice ([TartuNLP](https://neurokone.ee)), whole file | **4.3%** | 13.2% |
| Same script, live mode in pieces | **1.7%** | — |

These are not a same-audio comparison with Granola. The synthetic rows are from one script. In FLEURS, the Estonian model had a higher character error rate than multilingual Whisper (6.9% vs 3.6%). One reason is that the verbatim model spells out numbers while the reference often uses digits. To reproduce the FLEURS comparison, unpack the Estonian test audio and put `test.tsv` and `test/` in the same folder, then run `uv run --project processor python processor/benchmark.py /path/to/et_ee 40`.

## How it works

| Part | What it does |
|---|---|
| [`capture/main.m`](capture/main.m) | A small background app. Granola holding the microphone means it is recording, so the app polls CoreAudio once a second and records mic and call audio (16 kHz WAV) only while that is true. |
| [`processor/granola_et/live.py`](processor/granola_et/live.py) | Started when recording begins. Decides the language, transcribes the growing recording in 15–60 s pieces cut at pauses, and sends each piece as part of one Granola note. |
| [`processor/granola_et/jobs.py`](processor/granola_et/jobs.py) | The after-the-meeting pass: finishes anything the live processor could not, retries failed imports, and deletes audio and jobs once done. |
| [`install.sh`](install.sh) | Downloads models, builds and signs the app, loads the LaunchAgents. |

Models: [TalTechNLP/whisper-large-v3-turbo-et-verbatim-2604](https://huggingface.co/TalTechNLP/whisper-large-v3-turbo-et-verbatim-2604) for Estonian, [Whisper large-v3-turbo](https://huggingface.co/ggerganov/whisper.cpp) for language detection, and Silero VAD. All run locally through [whisper.cpp](https://github.com/ggml-org/whisper.cpp).

Data lives in `~/Library/Application Support/granola-et` (`queue/`, `logs/`, `models/`).

## Commands

```bash
./install.sh disable    # stop the background agents, keep everything
./install.sh uninstall  # remove the app, agents, queue, logs and Keychain token (models kept)
processor/.venv/bin/granola-et status   # anything waiting to import
```

Tests: `cd processor && uv run pytest`. To try live mode without a meeting, `uv run python simulate_live.py mic.wav system.wav out.json` plays two WAV files as a recording and records what would be sent; add `--real-import "TEST title"` to send it to Granola.
