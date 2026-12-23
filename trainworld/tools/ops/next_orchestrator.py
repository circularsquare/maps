"""Start the next orchestrator (Anita 2026-11-16: orchestrators restart themselves at ~500k tokens), in the Claude
desktop app or in a Windows Terminal tab, as PLACE below says.

    venv\Scripts\python.exe trainworld/tools/ops/next_orchestrator.py <project> [--role main|world]
        [--place app|terminal] [--model <id>] [--advisor fable] [--account 1|2] [--standby] [--new-window] [--dry-run]

app: run from inside an app session, it prints the start_session call that session makes (a script can't start an
app session itself). Run from anywhere else, or with --account other than APP_ACCOUNT (the app's login), it starts a
terminal tab instead.
terminal: a tab in her most recent Terminal window, in the maps root, running `claude --model <model> "<prompt>"`.
Without --account a terminal tab starts on the account of the session running this script (its CLAUDE_CONFIG_DIR;
unset is account 1). --account 1|2 overrides, e.g. to move to the other login when this one runs low (see claude2.py).
Run it only after the role's handoff file (ROLES) is current; the new session claims the file and messages the old one.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

TOOLS = Path(__file__).resolve().parents[1]
MAPS = TOOLS.parents[1]
for _p in (str(MAPS), str(TOOLS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import claude2  # noqa: E402
import claude_audit  # noqa: E402
import twpaths  # noqa: E402
import worker_models  # noqa: E402

MODEL = worker_models.cli_model("opus")
# Where orchestrator sessions start (her 12-08): "app" (the Claude desktop app) or "terminal" (Windows Terminal).
# docs/orchestrator.md "Current settings" points here; the watchdog and open_questions_tab.py read it too.
PLACE = "app"
APP_ACCOUNT = 1  # the login the app runs on (her 12-08); a session on the other account goes to the terminal


class Role(NamedTuple):
    handoff: str   # its file under <project>/notes/
    takeover: str  # /takeover's args after the project
    world: bool    # owns only the world lines' agents (tasks.WORLD_LINES); see docs/orchestrator-world.md
    name: str      # in sidebar titles (her 12-09): "standby: <name> A"
    working: str   # a working orchestrator's title, before its start hour (24 h)


# Each orchestrator role (her 12-07: world data split off). orch_watchdog.py watches every one of them.
ROLES = {"main": Role("handoff.md", "", False, "{project}", "{project} orchestrator"),
         "world": Role("handoff-world.md", "world", True, "world data", "world data orch")}
ORCH_SESSION_RE = re.compile(r"^Orchestrator:\s+session\s+([^\s,]+)", re.M)
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)


def orchestrator_session(role, tw):
    """The session UUID on `role`'s Orchestrator line under `tw`/notes/, or None."""
    try:
        text = (Path(tw) / "notes" / ROLES[role].handoff).read_text(encoding="utf-8")
    except OSError:
        return None
    m = ORCH_SESSION_RE.search(text)
    return m.group(1) if m and UUID_RE.fullmatch(m.group(1)) else None


def takeover_args(project, role):
    return f"{project} {ROLES[role].takeover}".strip()


def brief(project, role, *, place, standby, hour):
    """(prompt, title) for a new session of `role`."""
    r, args = ROLES[role], takeover_args(project, role)
    name = r.name.format(project=project)
    if standby:
        # the standby detaches and names itself: the session that started it may not get another turn (her 12-09)
        return (f"You are a standby {name} orchestrator. Run ListAgents to learn your own name and see the other "
                f"standbys. Right away, move yourself to the top level (detach_session self) and rename yourself "
                f"(set_session_title self) to 'standby: {name} A', or 'standby: {name} B' if a live session already "
                f"has the A name. Then, so a takeover starts without reading time (her 12-18), read now what /takeover "
                f"reads first: {project}/CLAUDE.md, {project}/docs/orchestrator.md, "
                f"{f'{project}/docs/orchestrator-world.md, ' if role == 'world' else ''}and in {project}/docs/orchestrator/ "
                f"traps.md, handover.md, agents.md and landing.md (not the handoff file, which changes). When /takeover "
                f"comes, re-read only those that changed since (git log). Then wait and do nothing else until a message "
                f"asks you to run /takeover {args}.",
                f"standby: {name}")
    # a start_session brief is read as a message, so it names the skill
    prompt = f"/takeover {args}" if place == "terminal" else \
        f"Please run /takeover {args} now (Skill takeover, args {args})."
    # the start hour tells successive orchestrators apart in the sidebar: "trainworld orchestrator 22"
    return prompt, f"{r.working.format(project=project)} {hour}"


def own_account():
    """(account number, why) for the session running this script, from CLAUDE_CONFIG_DIR as it was inherited."""
    env = os.environ.get("CLAUDE_CONFIG_DIR")
    if not env:
        return 1, "CLAUDE_CONFIG_DIR is unset in this session"
    norm = lambda p: os.path.normcase(os.path.abspath(os.path.expanduser(p)))
    for i, d in enumerate(claude2.ACCOUNTS):
        if norm(env) == norm(d):
            return i + 1, f"this session runs with CLAUDE_CONFIG_DIR={env}"
    return 1, f"CLAUDE_CONFIG_DIR={env} matches no known account"


def in_app():
    return os.environ.get("CLAUDE_CODE_ENTRYPOINT") == "claude-desktop"


def start(prompt, title, *, place, account, model=MODEL, advisor=None, new_window=False, code_mode=True,
          name=None, dry_run=False):
    """Start one session where `place` says; returns what was done, as one line."""
    if place == "app" and account != APP_ACCOUNT:
        print(f"the app runs on account {APP_ACCOUNT}, not {account}: starting a terminal tab instead")
        place = "terminal"
    if place == "app" and in_app():
        return ("in the app: start it with your start_session tool (initiation user_asked, context fresh, "
                f"use_worktree false, model {model}, title \"{title}\"), prompt: {prompt}")
    if place == "app":
        # a claude://code/new link did nothing when tried (12-08), so outside an app session this opens a terminal tab
        print("not inside an app session, which is the only place an app session can be started from: "
              "starting a terminal tab instead")
        place = "terminal"
    wt = shutil.which("wt") or shutil.which("wt.exe")
    if not wt:
        raise SystemExit("Windows Terminal (wt.exe) not found")
    cmd = [wt, "-w", "new" if new_window else "0", "new-tab", "--title", title, "-d", str(MAPS),
           "claude", "--model", model] + (["--advisor", advisor] if advisor else []) \
        + (["--name", name] if name else []) + [prompt]
    print(" ".join(cmd) + (f"  [CLAUDE_CONFIG_DIR={claude2.ACCOUNTS[1]}]" if account == 2 else ""))
    if dry_run:
        return "dry run"
    # wt hands its caller's environment to the new tab; launched from inside a Claude session that carries
    # CLAUDECODE and friends, the new session counts itself a child and never registers as a messageable peer.
    env = twpaths.dedupe_path(claude_audit.clean_env(account))
    env["CLAUDE_CODE_FORCE_SESSION_PERSISTENCE"] = "1"  # Anita 2026-11-16: keep transcripts
    if code_mode:  # the filter above drops it with the rest; it is read at startup, terminal tabs only
        env["CLAUDE_CODE_EXPERIMENTAL_CODE_MODE"] = "1"
    subprocess.Popen(cmd, cwd=str(MAPS), env=env)
    return "started"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--role", choices=tuple(ROLES), default="main",
                    help="which orchestrator to start: main (notes/handoff.md) or world (notes/handoff-world.md)")
    ap.add_argument("--place", choices=("app", "terminal"), default=PLACE, help=f"where it starts (default {PLACE})")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--advisor", help="advisor model, terminal only, e.g. fable (Anita 2026-11-16 trial)")
    ap.add_argument("--standby", action="store_true",
                    help="a standby session that detaches, takes the A/B standby title, and waits (Anita 2026-11-21)")
    ap.add_argument("--no-code-mode", action="store_true",
                    help="terminal: start without Code Mode (on by default, Anita 2026-11-23: 'that is usual procedure now')")
    ap.add_argument("--new-window", action="store_true",
                    help="terminal: open it in a new Terminal window instead of a tab in the latest one (her 11-24: a frozen window)")
    ap.add_argument("--account", type=int, choices=(1, 2),
                    help="which Claude login the new session runs on (1: ~/.claude; 2: ~/.claude-2); default: the "
                         "app's in the app, this session's in the terminal")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.account:
        why = "--account given"
    elif a.place == "app":
        a.account, why = APP_ACCOUNT, "the app's login"
    else:
        a.account, why = own_account()
    print(f"account {a.account} ({why})")
    handoff = ROLES[a.role].handoff
    if not (MAPS / a.project / "notes" / handoff).exists():
        raise SystemExit(f"no {a.project}/notes/{handoff} under {MAPS}")
    prompt, title = brief(a.project, a.role, place=a.place, standby=a.standby, hour=time.localtime().tm_hour)
    print(start(prompt, title, place=a.place, account=a.account, model=a.model, advisor=a.advisor,
                new_window=a.new_window, code_mode=not a.no_code_mode, dry_run=a.dry_run))


if __name__ == "__main__":
    main()
