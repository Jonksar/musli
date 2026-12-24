# müsli

müsli is an unofficial macOS companion for people who record Estonian meetings in [Granola](https://granola.ai). While Granola records, müsli transcribes the same audio on your Mac with TalTech's Estonian Whisper model and streams the text into a separate private Granola note. Granola's own note stays as it was.

This is the start of the note it wrote from a simulated five-minute meeting (a synthetic Estonian voice on the microphone, recorded Estonian speakers on the call audio). The first lines appeared in Granola while the recording was still running, and all 11 parts landed in the same note:

```text
granola-et TEST live streaming - safe to delete

Microphone: Tere kõigile ja aitäh, et leidsite aega.
Microphone: Täna on meil kolm teemat: eelarve, uue kodulehe ajakava ja järgmise kvartali värbamine.
Microphone: Alustame eelarvest.
Microphone: Eelmisel kuul kulutasime turundusele kaksteist tuhat viissada eurot, mis on umbes viisteist protsenti rohkem kui plaanisime.
Microphone: Suurem osa sellest läks Facebooki ja Cogglei reklaamidele.
```

The one miss in those lines is "Cogglei", which should be "Google'i". Across the whole script, live mode got 1.7% of words wrong; see [Accuracy](#accuracy) for real-speaker numbers.

[Install on your Mac](#install)

> **Early preview.** Tested on one Apple Silicon Mac in December 2026. Every part has run against Granola, but live streaming has only been verified with simulated audio, not a real meeting.

## Install

You need:

- An Apple Silicon Mac with macOS 14.4 or later (for the system-audio capture API)
- The Granola desktop app and account
- Xcode Command Line Tools (`xcode-select --install`), [Homebrew](https://brew.sh) and [uv](https://docs.astral.sh/uv/)
- About 3.2 GB of disk for the models

```bash
brew install whisper.cpp ffmpeg
git clone https://github.com/Jonksar/musli.git ~/musli
cd ~/musli && ./install.sh
processor/.venv/bin/granola-et login
```

`./install.sh` downloads the models, builds the small capture app, and starts three background agents that run from the folder you cloned into, so keep it there. One of them [installs updates](#updates) by itself. `granola-et login` opens Granola's sign-in page in your browser. It uses Granola's official MCP connection and keeps its token in your macOS Keychain. Inside the install, müsli still goes by its working name, granola-et: that is the command, the data folder and the agent names.

The first time Granola records, macOS asks whether "Granola Estonian Transcripts" may use the microphone and record system audio. Allow both. The app is signed locally rather than by a registered developer, so macOS may ask again after an update that changes the app.

To check the Granola connection without a meeting, `processor/.venv/bin/granola-et selftest` imports a note titled "granola-et TEST - safe to delete".

**Recording and privacy.** Get participants' consent where required before recording. müsli treats Granola using the microphone as the sign that Granola is recording; Granola has no official API for that. The call-audio capture also picks up other apps playing sound, and recording starts before the language is known. Audio stays on your Mac and is deleted once it is transcribed or found not to be Estonian. Only Estonian transcript text goes to Granola. A job that keeps failing to import is kept for up to seven days, then deleted. To stop it, see [Commands](#commands).

## Updates

müsli updates itself. Every 15 minutes it checks this repository, and when `main` has moved it installs the new version. **That means your Mac runs whatever is merged to `main` here, without asking you.** If you would rather read changes first, turn it off:

```bash
./install.sh updates off   # and `updates on` to turn it back on
./install.sh update        # update now, also when automatic updates are off
./install.sh status        # installed version, last update, last check, on or off
```

- **Never during a meeting.** An update waits until nothing is being recorded or transcribed.
- **A broken version is not installed.** Each version is first built and started in a scratch folder. If that or the download fails, the version you have keeps running and müsli tries again at the next check.
- **Your own changes are safe.** It only fast-forwards a clone that is on `main` with no local commits or edited files; otherwise it skips the update. Files git doesn't track are left alone.
- **Microphone permission.** macOS ties the permission to the exact capture app, so the app is replaced only when its code changed. When that happens you get a notification, and the update log says so: allow the microphone and system audio if macOS asks again, or meetings are not recorded.

The updater is [`update.sh`](update.sh), and it logs to `logs/com.granola-et.update.log`. If you installed müsli before it had automatic updates, run `git pull && ./install.sh` once to get them.

## What you get, and what you don't

- **A separate note, not a replacement.** Granola's API can add notes but not edit its own transcripts, so its original note and summary stay as they were. Granola writes a summary for the new note too.
- **Two speaker labels.** Lines are labelled "Microphone" (you and anyone in the room) and "System audio" (everyone on the call). It does not guess names.
- **Live, a little behind.** Text starts arriving once there is about a minute of speech to identify the language from, then every 10–30 seconds. After Granola stops, müsli waits two minutes in case recording resumes, then closes the note.
- **Numbers as words.** The Estonian model writes "kaksteist tuhat viissada eurot" rather than "12 500 eurot".
- **Estonian only.** If the meeting is in another language, or has under a minute of speech, no note is created.

## Accuracy

Word error rate (WER) is the share of words transcribed wrongly; lower is better. Measured December 2026 on an Apple Silicon Mac with whisper.cpp 1.9.6.

| Test | Estonian model (used here) | Multilingual Whisper large-v3-turbo |
|---|---|---|
| 40 sentences by real speakers, [FLEURS](https://huggingface.co/datasets/google/fleurs) Estonian test set | **12.4%** | 18.7% |
| One meeting script in a synthetic voice ([TartuNLP](https://neurokone.ee)), whole file | **4.3%** | 13.2% |
| Same script, live mode in pieces | **1.7%** | not measured |

None of these compares with Granola's built-in transcription on the same audio. On FLEURS, the Estonian model's character error rate was higher than multilingual Whisper's (6.9% vs 3.6%), largely because it spells out numbers where the reference uses digits. To repeat the FLEURS run, download `data/et_ee/test.tsv` and `data/et_ee/audio/test.tar.gz` from FLEURS, unpack the audio next to the TSV, and run `uv run --project processor python processor/tools/benchmark.py /path/to/et_ee 40`.

## How it works

| Part | What it does |
|---|---|
| [`capture/main.m`](capture/main.m) | A small background app. It polls CoreAudio once a second and records microphone and call audio (16 kHz WAV) only while Granola holds the microphone. |
| [`processor/granola_et/live.py`](processor/granola_et/live.py) | Started when recording begins. Identifies the language, transcribes the growing recording in 15–60 s pieces cut at pauses, and sends each piece as the next part of one Granola note. |
| [`processor/granola_et/jobs.py`](processor/granola_et/jobs.py) | The after-the-meeting pass: finishes anything the live step could not, retries failed imports, and deletes audio and jobs when done. |
| [`install.sh`](install.sh) | Downloads the models, builds and signs the app, loads the LaunchAgents. |
| [`update.sh`](update.sh) | Installs new versions from `main`. See [Updates](#updates). |

Models: [TalTechNLP/whisper-large-v3-turbo-et-verbatim-2604](https://huggingface.co/TalTechNLP/whisper-large-v3-turbo-et-verbatim-2604) for Estonian, [Whisper large-v3-turbo](https://huggingface.co/ggerganov/whisper.cpp) to identify the language, and Silero VAD to skip silence. All run locally through [whisper.cpp](https://github.com/ggml-org/whisper.cpp).

## Commands

```bash
./install.sh disable    # stop the background agents, keep everything
./install.sh            # start them again, rebuilding if the source changed
./install.sh uninstall  # remove the app, agents, queue, logs and Keychain token (models kept)
processor/.venv/bin/granola-et status   # anything waiting to import
```

Everything müsli stores is in `~/Library/Application Support/granola-et`: `models/`, `queue/` (audio and state while a meeting is processed), `state/` (which version is installed) and `logs/`. If a note doesn't appear, `logs/com.granola-et.capture.log` shows whether the recording was noticed and `logs/processor.log` shows the language check and the import.

## Development

```bash
cd processor && uv run pytest
```

Scripts in [`processor/tools/`](processor/tools):

- `simulate_live.py mic.wav system.wav out.json` plays two WAV files as a growing recording, runs live mode against them and records what would be sent. Add `--real-import "TEST title"` to send it to Granola.
- `e2e_dry_run.py <folder with mic.wav and system.wav> out.json` runs the after-the-meeting pass on a folder without importing.
- `benchmark.py` and `score.py` produce the accuracy numbers above.

Set `GRANOLA_ET_HOME=/some/folder` to build, download models and keep data somewhere other than the default, for example to test a branch without touching a running install. With it set, use only `./install.sh models`, `build` and `status`: the other commands change the background agents, which are shared with the running install.

## License

[MIT](LICENSE). The models are licensed separately by their authors; the TalTech Estonian model is MIT.
