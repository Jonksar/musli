# müsli

müsli gives your Estonian meetings in [Granola](https://granola.ai) a second transcript. It is an unofficial macOS companion. While Granola records, müsli transcribes the same audio on your Mac with TalTech's Estonian Whisper model and writes the text into a separate private Granola note. Granola's own note stays as it was.

Here is one line of a test script, "Third, hiring. We need two new developers and one customer support specialist", as each of them wrote it down:

| | |
|---|---|
| The script | Kolmandaks värbamine. Meil on vaja kahte uut arendajat ja ühte klienditoe spetsialisti. |
| Granola's own transcript | Kolmandaks väärpõimumine meillä on vaja kahta uutta arendajat, yhtä klientitoe spetsialisti |
| müsli's Estonian model, whole recording at once | Kolmandaks värbamine. Meil on vaja kaht uut arendajat, meil on vaja kahte uut arendajat ja ühte klienditoe spetsialisti. |

Granola slid into Finnish. The Estonian model stayed in Estonian but wrote the part about developers twice. The two heard different recordings, a person for Granola and a synthetic voice for müsli, and a synthetic voice is easier to transcribe. Read this as an example of the problem and not as a score. The scores are under [Accuracy](#accuracy).

> **Early preview.** Tested with simulated meetings in December 2026. It has not been verified on a real Estonian meeting, so don't count on it for one you need written down.

[Install on your Mac](#install)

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

**Recording and privacy.** Get participants' consent where required before recording. müsli treats Granola using the microphone as the sign that Granola is recording; Granola has no official API for that. The call-audio capture also picks up other apps playing sound, and recording starts before the language is known. Audio stays on your Mac and is deleted once the meeting is fully processed or found not to be Estonian. When müsli detects Estonian, it sends Granola the transcript, note title, start and end times, and source metadata. If transcription or the import keeps failing, müsli retries for up to seven days, then deletes everything it still holds for that meeting, both audio and text. You then have no müsli note, or a partial one if some text had already reached Granola. To stop it, see [Commands](#commands).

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

This is the start of a note müsli streamed into Granola from a simulated five-minute meeting, with a synthetic voice on the microphone and recorded Estonian speakers on the call. The first lines arrived while the audio was still playing, and all 11 parts landed in the same note:

```text
Microphone: Tere kõigile ja aitäh, et leidsite aega.
Microphone: Täna on meil kolm teemat: eelarve, uue kodulehe ajakava ja järgmise kvartali värbamine.
Microphone: Alustame eelarvest.
Microphone: Eelmisel kuul kulutasime turundusele kaksteist tuhat viissada eurot, mis on umbes viisteist protsenti rohkem kui plaanisime.
Microphone: Suurem osa sellest läks Facebooki ja Cogglei reklaamidele.
```

In English: thanks for coming, three topics today, starting with the budget. Marketing cost 12,500 euros last month, about 15% over plan, and most of it went on Facebook and Google ads. The one miss in those lines is "Cogglei", which should be "Google'i".

- **A separate note, not a replacement.** Granola's API can add notes but not edit its own transcripts, so its original note and summary stay as they were. Granola writes a summary for the new note too.
- **Named after the original.** The new note takes the title Granola's note has when the first text is sent, plus "(Estonian transcript)". If müsli can't tell which note is the original, it uses "Estonian meeting" and the start time.
- **Two speaker labels.** Lines are labelled "Microphone" (you and anyone in the room) and "System audio" (everyone on the call). It does not guess names.
- **System audio speed.** müsli reads the aggregate device’s nominal sample rate at startup, on rate notifications and once a second. Audio that arrives before a rate change is reported may briefly play at the old rate. After a failed read, müsli buffers up to 4 MiB for up to two seconds and applies the next successful reading to that audio. If the device switches while audio is buffered, the part before the switch may play at the new rate. Either timing error can shift system audio relative to the microphone. If the rate is still unknown at either limit or on stop, müsli uses the device’s last known rate or, if none was available, the tap’s starting rate.
- **Live, a little behind.** müsli needs about a minute of speech to identify the language. In the simulation, the first text reached Granola about two minutes into the meeting, and more followed roughly every half minute. After Granola stops, müsli waits two minutes in case recording resumes, then closes the note.
- **Numbers as words.** The Estonian model writes "kaksteist tuhat viissada eurot" rather than "12 500 eurot".
- **Estonian only.** If no Estonian is detected, or there is under a minute of speech, no note is created. müsli checks for Estonian as soon as it has enough speech. After a quiet start or another language, it checks overlapping five-minute windows every two and a half minutes. If processing falls behind, it checks the windows it missed. It can miss a short switch to Estonian if speech in another language dominates the samples. If it detects Estonian, the note covers the whole recording. Passages in other languages may come out as unreliable Estonian text.
- **An import can start over.** Granola closes an unfinished import after 24 hours. müsli then writes the transcript to a new note and leaves the unfinished one. Check that the new note starts at the beginning before you delete the old one: if the import began before you updated to this version, the new note holds only the rest.
- **An answer from Granola can get lost.** If müsli doesn't hear back about the first text of a meeting, it waits ten minutes and looks for the note in Granola. If the whole transcript isn't there, müsli sends it again, so you may find a short unfinished note beside the full one. If Granola gives no usable answer for 24 hours, müsli sends the transcript anyway, and you may find it twice.

## Accuracy

Word error rate (WER) is the share of words transcribed wrongly; lower is better. Measured December 2026 on an Apple Silicon Mac with whisper.cpp 1.9.6.

| Test | Estonian model (used here) | Multilingual Whisper large-v3-turbo |
|---|---|---|
| 40 sentences by real speakers, [FLEURS](https://huggingface.co/datasets/google/fleurs) Estonian test set | **12.4%** | 18.7% |
| One meeting script in a synthetic voice ([TartuNLP](https://neurokone.ee)), whole file | **4.3%** | 13.2% |
| Same script, live mode in pieces | **1.7%** | not measured |
| 16 other FLEURS sentences as the call audio in that live run | **19.7%** | not measured |

The FLEURS rows are the better guide to real voices, and even those are people reading aloud, not talking over each other. Nothing here compares müsli with Granola's built-in transcription on the same audio. The closest there is: one person read the meeting script aloud into Granola, and Granola's transcript had a WER of 32.9%, part of that from writing numbers as digits. On the 40 FLEURS sentences, the Estonian model's character error rate was higher than multilingual Whisper's (6.9% vs 3.6%), largely because it spells out numbers where the reference uses digits. To repeat the FLEURS run, download `data/et_ee/test.tsv` and `data/et_ee/audio/test.tar.gz` from FLEURS, unpack the audio next to the TSV, and run `uv run --project processor python processor/tools/benchmark.py /path/to/et_ee 40`.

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
