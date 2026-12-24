"""Automatic updates, end to end: a throwaway home, clone and git remote, real git, clang and codesign.

launchctl, uv and osascript are stubs. The launchctl stub keeps what is loaded as files, so a test can
ask which version of an agent launchd would be running.
"""

import fcntl
import plistlib
import shutil
import subprocess
import time
from pathlib import Path

import pytest

REPO = Path(__file__).parents[2]
CAPTURE, DRAIN, UPDATE = (f"com.granola-et.{name}" for name in ("capture", "drain", "update"))

STUBS = {
    "launchctl": """
label=${2##*/}
case $1 in
  print) [ -f "$HOME/launchd/$label" ]; exit ;;
  bootstrap)
    label=$(basename "$3" .plist)
    ! grep -q REJECT "$3" || exit 5
    cp "$3" "$HOME/launchd/$label" ;;
  bootout)
    rm "$HOME/launchd/$label" 2>/dev/null || exit 3
    # launchd kills what the agent is running (-a: also when that is what called this)
    [ "$label" != com.granola-et.update ] || pkill -a -f "$HOME/musli/update.sh" ;;
esac
echo "$1 $label" >> "$HOME/launchctl.log"
""",
    "uv": """
echo "$PWD $*" >> "$HOME/uv.log"
[ ! -f FAIL_SYNC ] || exit 1
[ "$PWD" != "$(cat "$HOME/uv-fails-in" 2>/dev/null)" ] || exit 1
[ ! -f "$HOME/during-sync" ] || . "$HOME/during-sync"
mkdir -p .venv/bin
printf '#!/bin/sh\\n[ ! -f "%s/BROKEN_LIVE" ]\\n' "$PWD" > .venv/bin/python
chmod +x .venv/bin/python
printf '#!/bin/sh\\n[ ! -f "%s/BROKEN" ]\\n' "$PWD" > .venv/bin/granola-et
chmod +x .venv/bin/granola-et
""",
    "osascript": 'echo "$*" >> "$HOME/notifications.log"\n',
    "security": "exit 1\n",
    "curl": "exit 1\n",  # offline
}

MODELS = ("ggml-et-turbo-2604", "ggml-large-v3-turbo", "ggml-silero-v5.1.2")
CHANGED_APP = "int main(int argc, char **argv) { return argc > 1 ? 0 : 3; }\n"  # 3: started without a command


class Mac:
    def __init__(self, tmp: Path):
        self.home = tmp / "home"
        self.data = self.home / "data"
        self.queue = self.data / "queue"
        self.clone = self.home / "musli"
        self.origin = tmp / "origin.git"
        self.dev = tmp / "dev"
        self.app = self.data / "GranolaET.app/Contents/MacOS/granola-et-capture"
        stubs = tmp / "bin"
        for folder in (stubs, self.home / "launchd", self.data / "models"):
            folder.mkdir(parents=True)
        for name, body in STUBS.items():
            (stubs / name).write_text("#!/bin/sh\n" + body)
            (stubs / name).chmod(0o755)
        for model in MODELS:
            (self.data / f"models/{model}.bin").write_text("already downloaded")
        self.env = {
            "HOME": str(self.home),
            "GRANOLA_ET_HOME": str(self.data),
            "PATH": f"{stubs}:/usr/bin:/bin:/usr/sbin:/sbin",
            "GIT_CONFIG_NOSYSTEM": "1",
            **{f"GIT_{who}_{what}": "test@example.com" for who in ("AUTHOR", "COMMITTER") for what in ("NAME", "EMAIL")},
        }
        self.dev.mkdir()
        for path in ("install.sh", "update.sh", "capture/build.sh", "capture/Info.plist", ".gitignore"):
            if (REPO / path).exists():
                (self.dev / path).parent.mkdir(exist_ok=True)
                shutil.copy(REPO / path, self.dev / path)
        (self.dev / "capture/main.m").write_text("int main(void) { return 0; }\n")
        (self.dev / "processor").mkdir()
        (self.dev / "processor/app.py").write_text("version = 1\n")
        self.git("init", "-q", "-b", "main", cwd=self.dev)
        self.git("init", "-q", "--bare", "-b", "main", str(self.origin), cwd=tmp)
        self.git("remote", "add", "origin", str(self.origin), cwd=self.dev)
        self.push()
        self.git("clone", "-q", str(self.origin), str(self.clone), cwd=tmp)

    def run(self, *cmd, cwd=None, check=True):
        done = subprocess.run(cmd, cwd=cwd or self.clone, env=self.env, capture_output=True, text=True, timeout=120)
        assert not check or done.returncode == 0, done.stdout + done.stderr
        return done

    def git(self, *args, cwd=None) -> str:
        return self.run("git", *args, cwd=cwd).stdout.strip()

    def install(self, *args, check=True):
        return self.run("/bin/zsh", "-f", str(self.clone / "install.sh"), *args, check=check)

    def release(self, path: str = "processor/app.py", text: str = "version = 2\n") -> str:
        """Commit a file to main on the remote; returns the commit."""
        (self.dev / path).write_text(text)
        return self.push()

    def replace(self, path: str, old: str, new: str) -> str:
        text = (self.dev / path).read_text()
        assert old in text
        (self.dev / path).write_text(text.replace(old, new))
        return self.push()

    def push(self) -> str:
        self.git("add", "-A", cwd=self.dev)
        self.git("commit", "-q", "--allow-empty", "-m", "a change", cwd=self.dev)
        self.git("push", "-q", "origin", "main", cwd=self.dev)
        return self.git("rev-parse", "HEAD", cwd=self.dev)

    def update(self) -> str:
        """Run the updater as its agent does; returns the result line that `install.sh status` shows."""
        self.run("/bin/zsh", "-f", str(self.clone / "update.sh"), cwd="/", check=False)
        return self.status()

    def status(self) -> str:
        return self.install("status").stdout

    @property
    def head(self) -> str:
        return self.git("rev-parse", "HEAD")

    def loaded(self, label: str) -> dict | None:
        path = self.home / "launchd" / label
        return plistlib.loads(path.read_bytes()) if path.exists() else None

    def read(self, name: str) -> str:
        path = self.home / name
        return path.read_text() if path.exists() else ""

    def forget(self) -> None:
        for name in ("launchctl.log", "uv.log", "notifications.log"):
            (self.home / name).unlink(missing_ok=True)


@pytest.fixture
def mac(tmp_path):
    mac = Mac(tmp_path)
    mac.install()
    mac.forget()
    return mac


def test_new_commit_on_main_is_installed(mac):
    new = mac.release()
    status = mac.update()
    assert mac.head == new
    assert f"{mac.clone}/processor sync -q --frozen" in mac.read("uv.log")
    assert new[:7] in status and "updated" in status


def test_python_change_does_not_restart_the_recorder(mac):
    mac.release()
    mac.update()
    assert mac.read("launchctl.log") == ""


def test_nothing_happens_when_up_to_date(mac):
    assert "up to date" in mac.update()
    assert mac.read("uv.log") == ""


def test_updater_can_replace_itself(mac):
    new = mac.release("update.sh", "#!/bin/zsh\nexit 9\n" * 200)
    assert "updated" in mac.update()
    assert mac.head == new


def test_waits_while_a_recording_is_open(mac):
    old, new = mac.head, mac.release()
    recording = mac.queue / "20261223-100000.recording"
    recording.mkdir()
    assert "recording" in mac.update()
    assert mac.head == old
    recording.rmdir()
    mac.update()
    assert mac.head == new


@pytest.mark.parametrize("lock", [".lock", "20261223-100000/.job.lock"], ids=["queue", "job"])
def test_waits_while_a_job_is_processed(mac, lock):
    old, new = mac.head, mac.release()
    path = mac.queue / lock
    path.parent.mkdir(exist_ok=True)
    with open(path, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        assert "being processed" in mac.update()
        assert mac.head == old
    mac.update()
    assert mac.head == new


def test_a_waiting_job_does_not_block_updates(mac):
    new = mac.release()
    (mac.queue / "20261223-100000").mkdir()
    (mac.queue / "20261223-100000/.job.lock").touch()
    mac.update()
    assert mac.head == new


def test_skips_another_branch(mac):
    mac.git("switch", "-q", "-c", "experiment")
    old = mac.head
    mac.release()
    assert "not on main" in mac.update()
    assert mac.head == old


def test_skips_tracked_modifications(mac):
    old = mac.head
    (mac.clone / "processor/app.py").write_text("my edit\n")
    mac.release()
    assert "local changes" in mac.update()
    assert mac.head == old
    assert (mac.clone / "processor/app.py").read_text() == "my edit\n"


def test_skips_local_commits(mac):
    mac.git("commit", "-q", "--allow-empty", "-m", "mine")
    old = mac.head
    mac.release()
    assert "local commits" in mac.update()
    assert mac.head == old


def test_untracked_files_are_left_alone(mac):
    (mac.clone / "call.swift").write_text("mine")
    new = mac.release()
    mac.update()
    assert mac.head == new
    assert (mac.clone / "call.swift").read_text() == "mine"


def test_untracked_file_in_the_way_is_not_overwritten(mac):
    old = mac.head
    (mac.clone / "call.swift").write_text("mine")
    mac.release("call.swift", "theirs")
    assert "failed" in mac.update()
    assert mac.head == old
    assert (mac.clone / "call.swift").read_text() == "mine"


def test_failed_fetch_is_retried(mac):
    old, new = mac.head, mac.release()
    away = mac.origin.rename(mac.origin.with_name("away"))
    assert "fetch failed" in mac.update()
    assert mac.head == old
    away.rename(mac.origin)
    mac.update()
    assert mac.head == new


@pytest.mark.parametrize(
    "path, broken, fixed",
    [
        ("processor/FAIL_SYNC", "yes", None),
        ("processor/BROKEN", "yes", None),
        ("processor/BROKEN_LIVE", "yes", None),
        ("capture/main.m", "int main(void) { return 1; }\n", "int main(void) { return 0; }\n"),
        ("capture/main.m", "not C", "int main(void) { return 0; }\n"),
        ("update.sh", "main() {\n", (REPO / "update.sh").read_text()),
    ],
    ids=[
        "sync fails", "command does not start", "live mode does not start", "app does not start",
        "app does not compile", "updater does not parse",
    ],
)
def test_broken_version_is_never_installed(mac, path, broken, fixed):
    old, app = mac.head, mac.app.read_bytes()
    mac.release(path, broken)
    assert "failed" in mac.update()
    assert (mac.head, mac.app.read_bytes(), mac.read("launchctl.log")) == (old, app, "")
    if fixed is None:
        (mac.dev / path).unlink()
        new = mac.push()
    else:
        new = mac.release(path, fixed)
    mac.update()
    assert mac.head == new


def test_clone_goes_back_when_its_own_sync_fails(mac):
    old, new = mac.head, mac.release()
    (mac.home / "uv-fails-in").write_text(f"{mac.clone}/processor")
    assert "failed" in mac.update()
    assert mac.head == old
    assert mac.read("uv.log").count(f"{mac.clone}/processor sync") == 2  # and once more for the old version
    assert "back on" not in mac.status()  # that failed too
    (mac.home / "uv-fails-in").unlink()
    mac.update()
    assert mac.head == new


def test_pulled_but_not_applied_is_applied(mac):
    new = mac.release()
    mac.git("pull", "-q")
    assert "updated" in mac.update()
    assert f"{mac.clone}/processor" in mac.read("uv.log")
    assert new[:7] in mac.status()


def test_comment_in_the_recorder_keeps_the_app_and_its_permission(mac):
    before = mac.app.stat().st_ino
    new = mac.release("capture/main.m", "// a comment\nint main(void) { return 0; }\n")
    mac.update()
    assert mac.head == new
    assert mac.app.stat().st_ino == before
    assert (mac.read("launchctl.log"), mac.read("notifications.log")) == ("", "")


def test_changed_recorder_is_reloaded_and_announced(mac):
    mac.release("capture/main.m", CHANGED_APP)
    status = mac.update()
    assert subprocess.run([mac.app]).returncode == 3
    assert mac.read("launchctl.log").split("\n")[:-1] == [f"bootout {CAPTURE}", f"bootstrap {CAPTURE}"]
    assert "microphone" in mac.read("notifications.log")
    assert "microphone" in mac.read(f"data/logs/{UPDATE}.log")
    assert "microphone" not in status  # it would stay there after the permission was given


def test_recorder_is_not_replaced_when_a_recording_starts_meanwhile(mac):
    before = mac.app.read_bytes()
    mac.release("capture/main.m", CHANGED_APP)
    mac.git("pull", "-q")
    recording = mac.queue / "20261223-100000.recording"
    recording.mkdir()
    assert mac.install("apply", check=False).returncode == 75
    assert (mac.app.read_bytes(), mac.read("launchctl.log")) == (before, "")
    recording.rmdir()
    mac.update()
    assert subprocess.run([mac.app]).returncode == 3


def test_only_a_changed_agent_is_reloaded(mac):
    mac.replace("install.sh", "<integer>1800</integer>", "<integer>1700</integer>")
    mac.update()
    assert mac.loaded(DRAIN)["StartInterval"] == 1700
    assert CAPTURE not in mac.read("launchctl.log")


def test_agent_left_unloaded_by_an_interrupted_update_is_loaded(mac):
    (mac.home / "launchd" / CAPTURE).unlink()
    mac.release()
    mac.update()
    assert mac.loaded(CAPTURE)


def test_update_agent_reloads_itself_after_it_has_finished(mac):
    mac.replace("install.sh", "<integer>900</integer>", "<integer>800</integer>")
    assert "updated" in mac.update()
    deadline = time.monotonic() + 20
    while (mac.loaded(UPDATE) or {}).get("StartInterval") != 800 and time.monotonic() < deadline:
        time.sleep(0.1)
    assert mac.loaded(UPDATE)["StartInterval"] == 800


def test_update_agent_survives_its_own_reload(mac):
    # Without this launchd kills the helper that loads the agent again.
    assert mac.loaded(UPDATE)["AbandonProcessGroup"] is True


def test_updates_can_be_turned_off_and_on(mac):
    mac.install("updates", "off")
    assert mac.loaded(UPDATE) is None
    assert "automatic updates: off" in mac.status()
    mac.install("enable")
    assert mac.loaded(UPDATE) is None and mac.loaded(CAPTURE)
    assert not (mac.home / f"Library/LaunchAgents/{UPDATE}.plist").exists()
    mac.install("updates", "on")
    assert mac.loaded(UPDATE)
    assert "automatic updates: on" in mac.status()


def test_update_now_works_with_automatic_updates_off(mac):
    mac.install("updates", "off")
    new = mac.release()
    assert "updated" in mac.install("update").stdout
    assert mac.head == new
    assert mac.loaded(UPDATE) is None


def test_disabled_agents_stay_off(mac):
    mac.install("disable")
    assert not any(mac.loaded(label) for label in (CAPTURE, DRAIN, UPDATE))
    assert list((mac.home / "Library/LaunchAgents").iterdir()) == []  # or they return at the next login
    new = mac.replace("install.sh", "<integer>1800</integer>", "<integer>1700</integer>")
    mac.install("update")
    assert mac.head == new
    assert not any(mac.loaded(label) for label in (CAPTURE, DRAIN, UPDATE))


def test_uninstall_removes_the_updater(mac):
    mac.install("uninstall")
    assert mac.loaded(UPDATE) is None
    assert list((mac.home / "Library/LaunchAgents").iterdir()) == []
    assert [p.name for p in mac.data.iterdir()] == ["models"]


def test_status_does_not_guess_the_installed_version(mac):
    (mac.data / "state/applied").unlink()
    assert "installed version: unknown" in mac.status()


def test_does_not_build_during_a_recording(mac):
    mac.release()
    (mac.queue / "20261223-100000.recording").mkdir()
    mac.update()
    assert mac.read("uv.log") == ""


@pytest.mark.parametrize("model", MODELS)
def test_version_whose_model_cannot_be_downloaded_is_not_installed(mac, model):
    old = mac.head
    mac.replace("install.sh", f"fetch {model}.bin", "fetch ggml-new.bin")
    assert "failed" in mac.update()
    assert mac.head == old


@pytest.mark.parametrize("model", MODELS)
def test_install_without_a_model_is_not_recorded_as_complete(mac, model):
    (mac.data / f"models/{model}.bin").unlink()
    (mac.data / "state/applied").unlink()
    assert mac.install(check=False).returncode != 0
    assert not (mac.data / "state/applied").exists()


def test_ignored_file_in_the_way_is_not_overwritten(mac):
    old = mac.head
    (mac.clone / "note.wav").write_text("mine")
    (mac.dev / "note.wav").write_text("theirs")
    mac.git("add", "-f", "note.wav", cwd=mac.dev)
    mac.push()
    assert "failed" in mac.update()
    assert mac.head == old
    assert (mac.clone / "note.wav").read_text() == "mine"


def test_agent_that_cannot_be_restarted_is_reported_and_retried(mac):
    mac.replace("install.sh", "<integer>1800</integer>", "<integer>1700</integer>")
    plist = mac.home / f"Library/LaunchAgents/{DRAIN}.plist"
    plist.unlink()
    plist.mkdir()  # cannot be written
    (plist / f"{DRAIN}.plist").mkdir()
    assert "failed" in mac.update()
    shutil.rmtree(plist)
    assert "updated" in mac.update()
    assert mac.loaded(DRAIN)["StartInterval"] == 1700


def test_permission_notice_survives_an_interrupted_replacement(mac):
    mac.release("capture/main.m", CHANGED_APP)
    shutil.rmtree(mac.data / "GranolaET.app")
    mac.update()
    assert "microphone" in mac.read("notifications.log")


def test_installer_and_updater_do_not_run_at_once(mac):
    old = mac.head
    mac.release()
    with open(mac.data / "state/lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        assert "already running" in mac.install("update").stderr
        assert mac.head == old
        with pytest.raises(subprocess.TimeoutExpired):
            subprocess.run(["/bin/zsh", "-f", mac.clone / "install.sh", "disable"], env=mac.env, timeout=3)
        assert mac.loaded(CAPTURE)


def test_agent_launchd_rejects_does_not_replace_the_running_one(mac):
    mac.replace("install.sh", "<integer>1800</integer>", "<integer>REJECT</integer>")
    assert "failed" in mac.update()
    assert mac.loaded(DRAIN)["StartInterval"] == 1800
    mac.replace("install.sh", "<integer>REJECT</integer>", "<integer>1700</integer>")
    mac.update()
    assert mac.loaded(DRAIN)["StartInterval"] == 1700


def test_failure_after_a_manual_pull_does_not_claim_to_have_gone_back(mac):
    mac.release()
    mac.git("pull", "-q")
    (mac.home / "uv-fails-in").write_text(f"{mac.clone}/processor")
    status = mac.update()
    assert "failed" in status and "back on" not in status


def test_updates_on_says_when_everything_is_disabled(mac):
    mac.install("disable")
    assert "disabled" in mac.install("updates", "on").stdout


def test_waits_for_a_recording_that_starts_during_the_build(mac):
    old = mac.head
    mac.release()
    (mac.home / "during-sync").write_text(f'mkdir -p "{mac.queue}/20261223-100000.recording"\n')
    assert "recording" in mac.update()
    assert mac.head == old


def test_no_processing_can_start_while_an_update_is_installed(mac):
    mac.release()
    (mac.home / "during-sync").write_text(
        f'[ "$PWD" != "{mac.clone}/processor" ] || '
        f'/usr/bin/lockf -kst 0 "{mac.queue}/.lock" touch "$HOME/processing-started" || touch "$HOME/processing-refused"\n'
    )
    assert "updated" in mac.update()
    assert (mac.home / "processing-refused").exists()
    assert not (mac.home / "processing-started").exists()


def test_goes_back_completely_when_only_the_new_version_fails(mac):
    old = mac.head
    mac.release()
    failed = f"{mac.home}/failed-once"
    (mac.home / "during-sync").write_text(
        f'[ "$PWD" != "{mac.clone}/processor" ] || [ -f "{failed}" ] || {{ touch "{failed}"; exit 1; }}\n'
    )
    assert f"back on {old[:7]}" in mac.update()
    assert mac.head == old


def test_going_back_keeps_a_commit_made_during_the_install(mac):
    mac.release()
    hook = mac.home / "during-sync"
    hook.write_text(
        f'[ "$PWD" != "{mac.clone}/processor" ] || {{ rm "{hook}"; echo mine > mine.txt; '
        f"git add mine.txt; git commit -q -m mine; exit 1; }}\n"
    )
    status = mac.update()
    assert "failed" in status and "back on" not in status
    assert mac.git("log", "-1", "--format=%s") == "mine"
    assert (mac.clone / "processor/mine.txt").read_text() == "mine\n"


@pytest.mark.parametrize(
    "meanwhile",
    ['git -C "{clone}" switch -q -c experiment', 'echo mine >> "{clone}/capture/Info.plist"', 'git -C "{clone}" commit -q --allow-empty -m mine'],
    ids=["another branch", "an edit", "a commit"],
)
def test_skips_when_the_clone_is_used_during_the_build(mac, meanwhile):
    mac.release()
    hook = mac.home / "during-sync"
    hook.write_text(f'rm "{hook}"; ' + meanwhile.format(clone=mac.clone) + "\n")
    applied = mac.read("data/state/applied")
    assert "skipped" in mac.update()
    assert (mac.clone / "processor/app.py").read_text() == "version = 1\n"
    assert mac.read("data/state/applied") == applied


def test_version_that_hangs_is_not_installed(mac):
    old = mac.replace("update.sh", "limit 300", "limit 3")
    mac.update()
    mac.release("capture/main.m", "#include <unistd.h>\nint main(void) { for (;;) sleep(1); }\n")
    assert "failed" in mac.update()
    assert mac.head == old
    new = mac.release("capture/main.m", "int main(void) { return 0; }\n")
    mac.update()
    assert mac.head == new


def test_turning_updates_on_does_not_restart_the_recorder(mac):
    mac.install("updates", "off")
    mac.replace("install.sh", "<integer>10</integer>", "<integer>11</integer>")
    mac.git("pull", "-q")
    recording = mac.queue / "20261223-100000.recording"
    recording.mkdir()
    mac.forget()
    mac.install("updates", "on")
    assert mac.loaded(UPDATE)
    assert CAPTURE not in mac.read("launchctl.log")
    recording.rmdir()
    mac.update()
    assert mac.loaded(CAPTURE)["ThrottleInterval"] == 11
