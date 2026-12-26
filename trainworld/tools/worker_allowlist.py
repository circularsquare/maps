"""The commands an unattended code worker may run beyond git reads and the typecheck, one list for both runners:
gemini_agent.py renders it as agy regex rules; for Claude, claude_agent.py's settings allow whole programs (claude_allow)
and the tree_guard.py --worker hook refuses, part by part as the shell splits the command, what claude_refusal refuses.

    python trainworld/tools/worker_allowlist.py "<command>" [--tree <name>]    whether a Gemini and a Claude worker (on tree <name>) may run it
    python trainworld/tools/worker_allowlist.py "write_file(<path>)" --tree <name>    Gemini file rules

These rules guard against a worker's accidents, not malice (Anita 12-07). A worker starts only the programs on the list
(no shell rm, mv, cp, sed -i, find, node -e or python -c). Use git rm for tracked files and agent-tree.mjs delete
for untracked additions. Inside these programs two things are refused:
  - writes into the folders every tree shares (JUNCTIONS) or the bookkeeping docs. Python's writes are the venv's write
    guard's (twpaths.guard: only the tree, the scratch folder and the temp folder), so python runs only as the venv's
    python.exe and never with -S, on the scripts and -m modules py_runs names. Native programs have no guard, so they keep
    to the tree here: node runs a relative path or the own scratch folder (no ".."), TS unit tests run through the pinned
    app npm script (npm run test:ts --prefix trainworld/app src/<path>.test.ts), ruff only checks non-junction
    trainworld/ paths with no -c/--config, -o/--output-file or --cache-dir (ruff's writes follow trainworld/ruff.toml),
    git apply only where the patch says and never into them; and the shell's own writes are refused: a > into a file,
    sort -o, rg --pre.
  - the orchestrator's jobs, by name: its scripts (REFUSED_SCRIPTS), the benchmarks but in the forms bench_forms names,
    tools/ops (but bench_hold.ps1 in those forms) and tools/aws, cores.py but list, or claim or release under the own tree's name, agent_cargo.py's shared-seed and other-tree forms, and pipeline scripts but their
    tests and PIPELINE_READS (the rest start world builds, whose native programs write packs outside the write guard).
    AWS, raw cargo, 8800, smoke, commits and pushes are rendered from one deny-data source here (agy_deny_rules,
    claude_deny_rules). agent-tree.mjs checks its own worker commands (workerRefusal): rebase, continue
    [--take-deleted trainworld/<file> ...] and restore|delete <own tree> trainworld/<file> ...
"""
import json
import re
import sys
from pathlib import Path

import agy_session
import twpaths   # the maps root the rules name, asked at each use

TW = Path(__file__).resolve().parent.parent
CHECKS = TW / "checks"
# Astra deletes with its patch tool.
AGENT_TREE = "agent-tree.mjs"
TREE_SUBCOMMANDS = ("rebase", "continue")
TREE_RESTORE = "restore"
CORES = "cores.py"   # the cores ledger; the runner releases a worker's claim when its session ends
# agent_cargo.py warm-seed and --tree refresh the shared seed or build another tree (agent_cargo.py refuses both too).
AGENT_CARGO_REFUSED = ("warm-seed", "--tree")
# python -S skips site, so the venv's write guard (tw_write_guard.pth) never loads; -s is refused with it, as Claude's
# hook reads commands in lower case. Options before the script or -m only.
_PY_NO_SITE = r"(.*[ /\\])?(python[0-9.]*|py|pythonw)(\.exe)?['\"]?( -[A-Za-z]+| -[XWxw] [^ ]+)* -[A-Za-z]*[sS]( .*)?"
_QUOTES = "[\"']*"
# Pipeline forms that read and print, writing nothing outside the tree's own folders ("" takes any arguments). Add a
# form here only when its code shows it writes no pack, plan, borders.json, data cache or config.
PIPELINE_READS = {
    "world_plan.py": ("airports",),
    "admin_totals.py": ("check",),
    "brazil.py": ("check",),
    "everyday_rates.py": ("show",),
    "parts_run.py": ("--status",),
    "realauto.py": ("report",),
    "border_fit.py": ("--dry",),   # her 12-17 yes
    "hotel_rooms.py": ("--dry",),
    "market_pull.py": ("--dry",),
    "market_tourism.py": ("--dry",),
    "zone_successors.py": ("--dry",),
    "longtrip_fit.py": ("--check", "--fit"),   # her 12-12 yes; --write stays the orchestrator's (T-5960)
}
# A worker runs any script directly in tools/ and under board/ and checks/ (but the refused names); not tools/ subfolders,
# whose country scripts download into data/raw with curl, outside the write guard, except NEW_ZONES_MAP.
PY_DIRS = ("board", "checks")
# Reads zone outlines and writes one PNG (Anita 12-23). The write guard refuses its default --out, the shared review
# folder, so a worker passes --out in its scratch folder; a Gemini worker can't, as git_option_denies refuses --out.
NEW_ZONES_MAP = "trainworld/tools/release/new_zones_map.py"
PY_MODULES = ("unittest", "pytest")   # python -m with any args; ruff check and py_compile use tree-path forms below
# Both runners must keep test execution on the path that counts diagnosis runs.
DIAGNOSIS_OTHER_TESTS = (
    r"(npm run test:ts|node (--test|trainworld[/\\]checks[/\\]\S+|\S+\.test\.mjs)"
    r"|(\S*[/\\])?(python[0-9.]*|py|pythonw)(\.exe)?( -[A-Za-z]+)* "
    r"(-m (%s)|\S*[/\\]test_\S+\.py|trainworld[/\\]checks[/\\]\S+\.py))( .*)?" % "|".join(PY_MODULES)
)
# A worker times its own tree with these, under the core hold (T-5809); every other form of them is refused (bench_forms).
BENCHES = ("edit_bench.mjs", "perf_bench.mjs", "fps_bench.mjs")
BENCH_HOLD = "bench_hold.ps1"
HOLD_WORDS = ("powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", f"trainworld/tools/ops/{BENCH_HOLD}")
_BENCH_WORD = r"[A-Za-z0-9_.,:=/\\+@-]+"   # nothing that cmd /c, which runs bench_hold's -Run, reads as more than text
# What no bench run takes: --baseline and --published set the numbers every tree is judged against, --shots writes into
# any folder, and ".." in a label would put a run's files elsewhere.
BENCH_DENY = r'(.*[ "])?node .*(%s).*( --(baseline|published|shots)\b|\.\.).*' % "|".join(map(re.escape, BENCHES))
# The board, inbox, agents and handoff are the orchestrator's; deploy, queue and cleanup scripts act outside the tree, and
# the benchmarks and the save converter write the shared ledgers, baselines and saves.
REFUSED_SCRIPTS = ("tasks.py", "handoff.py", "reports.py", "asks.py", "tell.py", "agent_tokens.py",
                   "run_history.py", "gemini_agent.py", "gemini_audit.py", "claude_agent.py", "claude_audit.py",
                   "codex_agent.py", "codex_audit.py", "claude_play.py", "chain.py", "rebuildq.py", "inbox.py", "watch.py", "scratch_sweep.py", "deploy.py", "r2_purge.py",
                   "restart_serve.py", "serve.py", "brief.py", "verdict.py", "packzip.py", "keep_assets.py",
                   "snap_wasm.py", "setbuilt.py", "restore.py", "export.py", "builder.py", "close_check.py",
                   *BENCHES, "convert_legacy_saves.mjs")
REFUSED_DIRS = ("ops", "aws")
# Shared deny data rendered per runner (agy_deny_rules, claude_deny_rules).
# Git subcommands denied by backstop rules; `apply` is allowed for Claude (applies patches from artifacts/, checked by _git_refusal).
GIT_DENY_VERBS = (
    "commit", "push", "pull", "fetch", "merge", "rebase", "reset", "stash",
    "checkout", "switch", "restore", "clean", "worktree", "cherry-pick", "revert",
    "am", "apply", "gc", "prune", "update-ref", "config", "remote", "submodule",
    "filter-branch",
)
GIT_DENY_CLAUDE_EXEMPT = frozenset({"apply"})
# Options of allowed git reads that run a program, write a file, read outside the tree or change config for the call:
# (flag, min_abbrev_len, pre_subcommand). agy refuses every unique abbreviation (agy_session.git_option_denies);
# Claude refuses pre-subcommand flags after `git ` and subcommand flags anywhere after `git * `.
GIT_DENY_LONG = (
    ("--output", 3, False),                   # diff, log, show write the diff to any file
    ("--open-files-in-pager", 4, False),      # grep -O: runs a program on the files
    ("--ext-diff", 4, False),                 # runs the configured external diff driver
    ("--textconv", 4, False),                 # runs the configured textconv driver (diff, show, blame, grep)
    ("--no-index", 6, False),                 # diff and grep read files anywhere
    ("--exec-path", 4, True),
    ("--config-env", 4, True),
    ("--git-dir", 4, True),
    ("--work-tree", 4, True),
    ("--namespace", 4, True),
    ("--paginate", 4, True),
    ("--super-prefix", 4, True),
    ("--attr-source", 4, True),
)
GIT_DENY_SHORT_PRE = ("-c", "-p")             # before subcommand (agy denies all `git -*`)
GIT_DENY_SHORT_ANY = ("-O",)                  # grep pager / diff orderfile
DENY_PROGRAMS = ("aws", "taskkill", "tskill", "Stop-Process", "wmic")
DENY_WORDS = ("8800", "smoke.mjs", "smoke8800")
# Claude-only backstops (agy denies unlisted commands by default and denies cargo in gemini_agent.settings).
CLAUDE_DENY_SUBSTRINGS = ("aws ", "boto3", "botocore")
CLAUDE_DENY_COMMANDS = (
    "cargo", "curl", "wget", "ssh", "scp", "wsl",
    "python -c", "python3 -c", "py -c", "rm -rf", "Remove-Item",
)
# Read-only git verbs beyond the shared reads (claude_agent._GIT_READ_SUBCOMMANDS, agy_session.read_rules).
GIT_READS_EXTRA = ("check-ignore", "rev-parse", "rev-list", "merge-base")
GIT_C_VERBS = ("status", "diff", "log", "show", "grep", "ls-files", "blame")   # git -C <folder> reads only
NODE_TEST_DIRS = ("tools", "board", "checks")
# The folders agent-tree.mjs links into every tree from the main one (its LINKS): a write there is a write for every tree,
# so the file tools may not write through them (gemini_agent.PROTECTED, tree_guard.py). The worker's scratch folder is
# written by its main-tree path, outside the tree.
JUNCTIONS = ("trainworld/data", "trainworld/app/node_modules", "artifacts/trainworld", "venv")
VENV_PY = "venv/Scripts/python.exe"
COPY_COMMAND = f"{VENV_PY} trainworld/tools/worker_copy.py SOURCE NEW_DEST"
# Bare names that are the venv's python in a worker run, as venv_scripts() comes first on its PATH (gemini_agent.worker_env).
# Not python3 or py: the venv has no python3.exe, and py is the launcher, which picks an install itself.
BARE_PY = ("python",)
# A path step: never "." or "..", and never contains "..". Lowercase _SEG keeps py_runs from matching Tasks.py/Watch.py;
# _SEG_CI is for non-executing checks and camelCase .test.ts / .test.mjs filenames.
_SEG = r"[a-z0-9_-](?:\.?[a-z0-9_-])*"
_SEG_CI = r"[A-Za-z0-9_-](?:\.?[A-Za-z0-9_-])*"


_OPT_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-"
_SEG_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
_SEG_TAIL = r"(?:\.?[A-Za-z0-9_-])*"


def _not_words(words, chars, tail=None, dot_after=False):
    """Regex for a non-empty word over `chars` (followed by `tail`) that does not equal any word in `words`
    (case-insensitive, no lookahead, for agy)."""
    trie = {}
    for w in words:
        node = trie
        for c in w.lower():
            node = node.setdefault(c, {})
        node[""] = True
    full = "[" + chars.replace("-", r"\-") + "]"
    rest = (full + "*") if tail is None else tail

    def build(node, depth):
        alts = []
        if depth > 0 and "" not in node:
            alts.append(r"\.[A-Za-z0-9_-]" + rest if dot_after else "")
            if dot_after:
                alts.append("")
        elif depth > 0 and dot_after:
            alts.append(r"\.[A-Za-z0-9_-]" + rest)
        other = "".join(x for x in chars if x.lower() not in node)
        if other:
            alts.append("[" + other.replace("-", r"\-") + "]" + rest)
        for c, sub in sorted(node.items()):
            if not c:
                continue
            step = f"[{c}{c.upper()}]" if c.isalpha() else re.escape(c)
            alts.append(step + build(sub, depth + 1))
        return "(?:" + "|".join(alts) + ")" if len(alts) > 1 else alts[0]

    return build(trie, 0)


# Safe ruff check option: short flag without c/C or o/O, or long flag other than --cache-dir / --config / --output-file,
# with no ".." in value. Ruff's writes follow trainworld/ruff.toml.
_RUFF_OPT = (r"(?:-[A-BD-NP-Za-bd-np-z0-9]+|--%s(?:=(?:[A-Za-z0-9_,:/@-]|\.[A-Za-z0-9_,:/@-])+)?)"
             % _not_words(("cache-dir", "config", "output-file"), _OPT_CHARS))
# Non-junction trainworld/ paths: excludes trainworld/data, trainworld/app/node_modules (JUNCTIONS) and trainworld/tools/aws.
_RUFF_TOP = _not_words(("data", "app", "tools"), _SEG_CHARS, _SEG_TAIL, dot_after=True)
_RUFF_APP = _not_words(("node_modules",), _SEG_CHARS, _SEG_TAIL, dot_after=True)
_RUFF_TOOLS = _not_words(("aws",), _SEG_CHARS, _SEG_TAIL, dot_after=True)


def ruff_check_form(sep):
    """One description of allowed `ruff check` for both Gemini and Claude: safe options and non-junction trainworld/ paths."""
    path = (r"trainworld(?:%s(?:%s(?:%s%s)*|[aA][pP][pP](?:%s%s(?:%s%s)*)?|[tT][oO][oO][lL][sS](?:%s%s(?:%s%s)*)?))?%s?"
            % (sep, _RUFF_TOP, sep, _SEG_CI, sep, _RUFF_APP, sep, _SEG_CI, sep, _RUFF_TOOLS, sep, _SEG_CI, sep))
    return r"ruff check( (%s|%s))*" % (_RUFF_OPT, path)


def py_compile_form(sep):
    """One description of allowed `py_compile` for both Gemini and Claude: optional -q and tree trainworld/ .py paths only."""
    return r"py_compile( -q)?( trainworld(%s%s)*\.py)+" % (sep, _SEG_CI)


def ts_test_form(sep):
    """One description of running a TS unit test under trainworld/app/src/ for both Gemini and Claude (no options, no
    other script, no path outside src/). Runs inside trainworld/app via npm --prefix against the pinned vite-node."""
    return r"npm run test:ts --prefix trainworld%sapp( --)? src(%s%s)+\.test\.ts" % (sep, sep, _SEG_CI)


def node_test_form(sep):
    """One description of `node [--test]` on one or more .test.mjs files under tools/, board/ or checks/."""
    return r"node( --test)?( trainworld%s(%s)%s%s\.test\.mjs)+" % (sep, "|".join(NODE_TEST_DIRS), sep, _SEG_CI)


def venv_scripts():
    """The venv's Scripts folder, first on a worker's PATH."""
    return str(twpaths.maps() / Path(VENV_PY).parent)


def _bash_path(p):
    """C:/x as Git Bash writes it: /c/x."""
    return "/" + p[0].lower() + p[2:] if len(p) > 1 and p[1] == ":" else p


def scratch_dir(tree):
    """The worker's folder for screenshots and other files it writes, outside its tree and outside the temp folder (which
    both runners deny): artifacts/trainworld/scratch/<tree>. The brief names it; prepare_run makes it."""
    return twpaths.scratch(tree).as_posix()


def sandbox_roots(tree, run_dir):
    """Folders outside the tree a sandboxed Astra worker command may write (Codex permissions.astra)."""
    return (
        Path(scratch_dir(tree)),                                               # screenshots, notes, scratch scripts
        Path(run_dir),                                                         # warned.flag
        twpaths.maps() / "trainworld" / "app" / "node_modules" / ".vite-temp", # Vite bundled-config temp file (test:ts)
    )


def py_spellings():
    """The venv's python as workers type it, forward slashes; _claude_py adds the backslash forms. Only the venv's
    python loads the write guard (twpaths.guard)."""
    absolute = f"{twpaths.maps().as_posix()}/{VENV_PY}"
    return (VENV_PY, "../../" + VENV_PY, absolute, f"'{absolute}'", _bash_path(absolute)) + BARE_PY


def scratch_run_dirs(tree):
    """The worker's scratch folder as a script path starts, by its main-tree path: C:/... and /c/... Never with no tree."""
    if not tree:
        return []
    d = scratch_dir(tree)
    return [d, _bash_path(d)]


def _lit(s):
    """re.escape for agy's regex engine too, which may refuse an escaped space."""
    return re.sub(r"([.\\+*?^$()\[\]{}|])", r"\\\1", s)


def tree_of(path):
    """The agent tree a path is in (the folder after .tw-trees), or None."""
    parts = [p.lower() for p in Path(path or "").parts]
    return Path(path).parts[parts.index(".tw-trees") + 1] if ".tw-trees" in parts[:-1] else None


def _path_lit(s, sep):
    return "".join(sep if c == "/" else _lit(c) for c in s)


def py_runs(tree, sep, lower=False):
    """What may follow the venv's python and its options, as a regex: -m PY_MODULES, a script in tools/ or under PY_DIRS,
    NEW_ZONES_MAP, a pipeline test or read form, a script in the worker's own scratch folder, or cores.py claim|release under its tree's
    name. Any arguments may follow. sep is the regex for a path separator."""
    under = "(%s%s)*" % (sep, _SEG)
    runs = [r"-m (%s)" % "|".join(PY_MODULES),
            r"trainworld%stools%s[a-z0-9_-]+\.py" % (sep, sep),
            _path_lit(NEW_ZONES_MAP, sep),
            r"trainworld%s(%s)%s\.py" % (sep, "|".join(PY_DIRS), under),
            r"trainworld%spipeline%stest_[a-z0-9_]+\.py" % (sep, sep),
            r"%s list" % _lit(CORES)]
    runs += [_path_lit(f"trainworld/pipeline/{s}", sep) + ("" if v == ("",) else " (%s)" % "|".join(map(_lit, v)))
             for s, v in PIPELINE_READS.items()]
    if tree:
        t = _lit(tree.lower() if lower else tree)
        runs += ["(%s)%s\\.py" % ("|".join(_path_lit(d.lower() if lower else d, sep) for d in scratch_run_dirs(tree)), under),
                 r"%s (claim [0-9]+|release) %s" % (_lit(CORES), t)]
    return "(%s)" % "|".join(runs)


def checks_scripts():
    """The normal node checks. agy_checks constrains the arguments for translation batches."""
    return sorted(p.name for p in CHECKS.glob("*.mjs") if p.name not in (AGENT_TREE, "smoke.mjs"))


L10N_BATCH = "node trainworld/checks/l10n.mjs batch"


def agy_checks(sep, safe, tree):
    # The Git --output backstop exempts this prefix, so batch must never take the generic check arguments.
    names = "|".join(_lit(s) for s in checks_scripts() if s != "l10n.mjs")
    other = _not_words(["batch"], _OPT_CHARS)
    rules = [rf"command(regex:node trainworld{sep}checks{sep}({names}|l10n\.mjs {other})( {safe}*)?)"]
    if tree:
        scope = rf"(--all-keys|--keys [A-Za-z0-9_][A-Za-z0-9_.,-]*|--folder (\.|[A-Za-z0-9_]{_SEG_TAIL}(/{_SEG_CI})*))"
        rules.append(rf"command(regex:{_lit(L10N_BATCH)} [a-z]+(-[A-Za-z]+)? {scope}( --all)? --out {_lit(scratch_dir(tree))}/{_SEG_CI}\.json)")
    return rules


def agy_tree_allow(sep, tree):
    """Own-tree operations with relative file arguments."""
    if not tree:
        return []
    script = _path_lit(f"trainworld/checks/{AGENT_TREE}", sep)
    rel = rf"trainworld({sep}{_SEG_CI})+"
    return [rf"command(regex:node {script} rebase {_lit(tree)})",
            rf"command(regex:node {script} continue {_lit(tree)}( --take-deleted {rel})*)",
            rf"command(regex:node {script} ({TREE_RESTORE}|delete) {_lit(tree)}( {rel})+)"]


def _agy_py(sep):
    alts = "|".join(sorted({_lit(s).replace("/", sep) for s in py_spellings()}, key=len, reverse=True))
    return r"(%s)( -[A-Za-z]+)*" % alts


def agy_allow(sep, arg, tree=None):
    """The venv's python on py_runs, ruff_check_form (bare or via python -m), or py_compile_form, node on one .mjs in
    the worker's own scratch folder, and bench_forms."""
    py = _agy_py(sep)
    out = [r"command(regex:%s %s( %s*)?)" % (py, py_runs(tree, sep), arg),
           r"command(regex:(?:%s -m )?%s)" % (py, ruff_check_form(sep)),
           r"command(regex:%s -m %s)" % (py, py_compile_form(sep))]
    if tree:
        dirs = "|".join(_path_lit(d, sep) for d in scratch_run_dirs(tree))
        out.append(r"command(regex:node (%s)(%s%s)*\.mjs( %s*)?)" % (dirs, sep, _SEG, arg))
    return out + ["command(regex:%s)" % f for f in bench_forms(sep, tree)]


def bench_forms(sep, tree):
    """The whole timing commands as regexes, less BENCH_DENY. Under the core hold: an own scratch script, edit_bench,
    fps_bench on a dist built under the tree's label, or
    perf_bench run, compare or a build of the own tree. A build empties its label's dist folder, which every tree shares,
    so the label starts with the tree's name. Without the hold: edit_bench --show, which only prints (--compare starts a
    run). None with no tree: the paths are from a tree's root."""
    if not tree:
        return []
    tools = "trainworld%stools%s" % (sep, sep)
    # cmd /c needs Windows paths, without the Bash spellings or shell syntax.
    win = agy_session.SEP
    label = _lit(tree) + r"(-[A-Za-z0-9_-]+)?"
    dists = _path_lit(f"{twpaths.maps().as_posix()}/artifacts/trainworld/perfbench/dist/", win)
    perf = rf"perf_bench\.mjs ((run|compare)( {_BENCH_WORD})+|build \. --label {label})"
    fps = rf"fps_bench\.mjs {dists}{label} --save {_BENCH_WORD}( {_BENCH_WORD})*"
    bench = rf"node {tools}(edit_bench\.mjs( {_BENCH_WORD})*|{perf}|{fps})"
    script = _path_lit(scratch_dir(tree), win) + rf"({win}{_SEG})+"
    py = "|".join(_path_lit(s, win) for s in py_spellings() if not s.startswith(("/", "'")))
    scratch = rf"(node {script}\.mjs|({py})( -I)? {script}\.py)( {_BENCH_WORD})*"
    run = rf"({bench}|{scratch})"
    hold = _path_lit(" ".join(HOLD_WORDS), sep)
    return ['%s( -(Cores [1-8]|Timeout [0-9]+))* -Run "%s"' % (hold, run),
            r"node %sedit_bench\.mjs --show( [A-Za-z0-9_.@+-]+)?" % tools]


_AGY_WORD = r"[^ \t;&|<>$`\"'(){}\r\n]+"   # one unquoted word
_AGY_QUOTED = r"\"[^\"$`\r\n]*\""          # a double-quoted word, which may hold | (a wait.mjs pattern)


def agy_more_allow(sep, arg):
    """node --check a file, a task check the worker wrote, node [--test] of tools/board/checks tests, TS unit tests
    under src/, wait.mjs with a quoted pattern holding |, and the extra read-only git verbs."""
    words = "( (%s|%s))*" % (_AGY_WORD, _AGY_QUOTED)
    return [
        r"command(regex:node --check trainworld%s[^ \t;&|<>$`\"'\r\n]+\.(mjs|js|cjs))" % sep,
        r"command(regex:node trainworld%schecks%st[0-9][a-z0-9_.-]*\.mjs%s)" % (sep, sep, words),
        r"command(regex:node trainworld%schecks%swait\.mjs%s)" % (sep, sep, words),
        r"command(regex:%s)" % node_test_form(sep),
        r"command(regex:%s)" % ts_test_form(sep),
        r"command(regex:git (%s)( %s*)?)" % ("|".join(map(_lit, GIT_READS_EXTRA)), arg),
    ]


def agy_write(tree):
    """The worker's file tools may write its scratch folder."""
    return ["write_file(%s)" % scratch_dir(tree)] if tree else []


def _agy_run_deny(target, suffix=".*"):
    """agy deny rules refusing `target` by run position: non-python runners, python script runs (no -m), and python -m
    on executing modules (PY_MODULES) or a refused module name. ruff check, py_compile and git reads need no exemption.
    Pass suffix="" when target already ends in other_than(...)."""
    tail = r"(.*[ /\\.])?(%s)%s" % (target, suffix)
    non_py = r"(.*[ /\\])?(node|powershell|pwsh)(\.exe)?['\"]?( -[A-Za-z]+)* "
    py = r"(.*[ /\\])?(python3?|py|python\.exe)(\.exe)?['\"]?"
    mods = "|".join(PY_MODULES)
    return [
        r"command(regex:%s%s)" % (non_py, tail),
        r"command(regex:%s( -[A-LN-Za-ln-z]+)* ((%s)%s|[^-].*[ /\\.](%s)%s))" % (py, target, suffix, target, suffix),
        r"command(regex:%s( -[A-Za-z]+)* -[A-Za-z]*m (%s) %s)" % (py, mods, tail),
        r"command(regex:%s( -[A-Za-z]+)* -[A-Za-z]*m ([^ ]*[ /\\.])?(%s)%s)" % (py, target, suffix),
    ]


def agy_deny_rules(agent_tree=True, ops_deny=True):
    """Deny rules for what no Gemini run may do. A deny beats any allow, also the global grants in
    ~/.gemini/config/config.json (two aws commands among them), and fails only that call rather than the whole turn.
    A code worker passes agent_tree=False and ops_deny=False: worker_allowlist.py decides agent-tree commands and
    enforces runner-scoped tools/ops denies so ruff check, py_compile and git reads can inspect tools/ops/."""
    sep, q = agy_session.SEP, agy_session.Q
    at = "agent-tree|" if agent_tree else ""
    dirs = "|".join(REFUSED_DIRS if ops_deny else ("aws",))
    words = [q.join(DENY_WORDS[0]), f"{at}checks{sep}{_lit(DENY_WORDS[1])}", DENY_WORDS[2], f"tools{sep}({dirs}){sep}"]
    return [
        r"command(regex:git( .*)? (%s)( .*)?)" % "|".join(GIT_DENY_VERBS),
        r"command(regex:.*\b(%s)\b.*)" % "|".join(DENY_PROGRAMS),
        # 8800 also split by quotes (88''00), which PowerShell joins
        r"command(regex:.*(%s).*)" % "|".join(words),
        "mcp(*)",
    ] + agy_session.git_option_denies([(flag, n) for flag, n, _ in GIT_DENY_LONG],
                                      output_exception=None if agent_tree else L10N_BATCH)


def claude_deny_rules():
    """Claude Bash/MCP deny backstops rendered from the shared deny data (claude_agent.worker_deny_rules adds Edit/Write)."""
    deny = []
    for sub in GIT_DENY_VERBS:
        if sub not in GIT_DENY_CLAUDE_EXEMPT:
            deny.append(f"Bash(git {sub}:*)")
            deny.append(f"Bash(git * {sub}:*)")
    for flag in GIT_DENY_SHORT_PRE:
        deny.append(f"Bash(git {flag}:*)")
    for flag, _, pre in GIT_DENY_LONG:
        deny.append(f"Bash(git {flag}:*)" if pre else f"Bash(git * {flag}*)")
    for flag in GIT_DENY_SHORT_ANY:
        deny.append(f"Bash(git * {flag}*)")
    deny += [f"Bash({p}:*)" for p in DENY_PROGRAMS]
    deny += [f"Bash(*{s}*)" for s in CLAUDE_DENY_SUBSTRINGS]
    deny += [f"Bash(*{w}*)" for w in DENY_WORDS]
    deny += [f"Bash({c}:*)" for c in CLAUDE_DENY_COMMANDS]
    deny.append("mcp__*")
    return deny


def _codex_py():
    """The venv's python spellings for Codex execpolicy rules (forward/backslash relative, absolute, bare python)."""
    maps_posix = twpaths.maps().as_posix()
    maps_win = str(twpaths.maps())
    py_win = VENV_PY.replace("/", "\\")
    raw = [VENV_PY, py_win, f"{maps_posix}/{VENV_PY}", f"{maps_win}\\{py_win}", *BARE_PY]
    return list(dict.fromkeys(raw))


def _codex_rule(pattern, decision, justification=None):
    pat = ", ".join(json.dumps(tok) for tok in pattern)
    if justification:
        return f"prefix_rule(pattern=[{pat}], decision={json.dumps(decision)}, justification={json.dumps(justification)})"
    return f"prefix_rule(pattern=[{pat}], decision={json.dumps(decision)})"


def _slash_variants(rel_path):
    win = rel_path.replace("/", "\\")
    return (rel_path, win) if win != rel_path else (rel_path,)


def probe_check(tree):
    return f"trainworld/checks/{Path(tree).name}-probe.mjs"


def codex_rules(tree=None):
    """Codex execpolicy .rules text for an Astra worker on `tree`: allow rules for trusted entry points that run
    outside the sandbox under their own guards, plus forbidden rules from the shared deny data."""
    tree_name = Path(tree).name if tree else None
    pys = _codex_py()
    lines = ["# Generated by worker_allowlist.codex_rules; do not edit."]

    # Trusted entry points that need cores.json, git dir, cargo cache, or localhost.
    for py in pys:
        for script in _slash_variants("trainworld/tools/agent_cargo.py"):
            lines.append(_codex_rule([py, script], "allow"))
        for script in _slash_variants("trainworld/tools/question.py"):
            lines.append(_codex_rule([py, script], "allow"))
        lines.append(_codex_rule([py, CORES, "list"], "allow"))
        if tree_name:
            lines.append(_codex_rule([py, CORES, "release", tree_name], "allow"))
            for n in range(1, 9):
                lines.append(_codex_rule([py, CORES, "claim", str(n), tree_name], "allow"))
        for mod in PY_MODULES:
            lines.append(_codex_rule([py, "-m", mod], "allow"))
        lines.append(_codex_rule([py, "-m", "py_compile"], "allow"))
        lines.append(_codex_rule([py, "-m", "ruff", "check"], "allow"))
    lines.append(_codex_rule(["ruff", "check"], "allow"))

    for app_dir in _slash_variants("trainworld/app"):
        lines.append(_codex_rule(["npm", "run", "check", "--prefix", app_dir], "allow"))
        lines.append(_codex_rule(["npm", "--prefix", app_dir, "run", "check"], "allow"))
        lines.append(_codex_rule(["npx", "--prefix", app_dir, "tsc", "--noEmit"], "allow"))
        lines.append(_codex_rule(["npm", "run", "test:ts", "--prefix", app_dir], "allow"))
    lines.append(_codex_rule(["npx", "tsc", "--noEmit"], "allow"))

    checks = [f"trainworld/checks/{name}" for name in checks_scripts()]
    if tree_name:
        checks.append(probe_check(tree_name))
    for check in dict.fromkeys(checks):
        for script in _slash_variants(check):
            lines.append(_codex_rule(["node", script], "allow"))
    if tree_name:
        for script in _slash_variants(HOLD_WORDS[-1]):
            lines.append(_codex_rule([*HOLD_WORDS[:-1], script], "allow"))
        for sub in (*TREE_SUBCOMMANDS, TREE_RESTORE):
            for script in _slash_variants(f"trainworld/checks/{AGENT_TREE}"):
                lines.append(_codex_rule(["node", script, sub, tree_name], "allow"))

    # Forbidden rules from the shared deny data (beat any allow rule and block inside-tree git mutations).
    for sub in GIT_DENY_VERBS:
        lines.append(_codex_rule(["git", sub], "forbidden", "git mutation not allowed for workers"))
    for flag in GIT_DENY_SHORT_PRE:
        lines.append(_codex_rule(["git", flag], "forbidden", "git option not allowed for workers"))
    for flag, _, pre in GIT_DENY_LONG:
        if pre:
            lines.append(_codex_rule(["git", flag], "forbidden", "git option not allowed for workers"))
    for prog in DENY_PROGRAMS:
        lines.append(_codex_rule([prog], "forbidden", "program not allowed for workers"))
    lines.append(_codex_rule(["cargo"], "forbidden", "use agent_cargo.py, never raw cargo"))
    for script in _slash_variants("trainworld/checks/smoke.mjs"):
        lines.append(_codex_rule(["node", script], "forbidden", "smoke.mjs is not allowed for workers"))
    for py in pys:
        for bad in AGENT_CARGO_REFUSED:
            for script in _slash_variants("trainworld/tools/agent_cargo.py"):
                lines.append(_codex_rule([py, script, bad], "forbidden", "agent_cargo option not allowed for workers"))
        lines.append(_codex_rule([py, "-S"], "forbidden", "python -S skips the venv write guard"))
        lines.append(_codex_rule([py, "-s"], "forbidden", "python -s is not allowed for workers"))
        for script_name in REFUSED_SCRIPTS:
            if script_name.endswith(".py"):
                for script in _slash_variants(f"trainworld/tools/{script_name}"):
                    lines.append(_codex_rule([py, script], "forbidden", "orchestrator script not allowed for workers"))
    for script_name in REFUSED_SCRIPTS:
        if script_name.endswith(".mjs"):
            for script in _slash_variants(f"trainworld/tools/{script_name}"):
                lines.append(_codex_rule(["node", script], "forbidden", "orchestrator script not allowed for workers"))

    return "\n".join(lines) + "\n"


def agy_deny():
    """tools/aws is in agy_deny_rules; tools/ops (other than BENCH_HOLD) and REFUSED_SCRIPTS are denied
    here when run by an interpreter, so ruff check, py_compile and git reads can inspect them. A bench is not denied
    by name, as that would beat bench_forms through powershell; node is denied on one directly, but for edit_bench --show."""
    # agent_cargo's forms with quotes anywhere in the word ("cargo", ca""rgo), as a shell drops them
    words = "|".join(_QUOTES.join(map(_lit, w)) for w in AGENT_CARGO_REFUSED)
    names = "|".join(_lit(s) for s in REFUSED_SCRIPTS if s not in BENCHES)
    ops_sep = r"[/\\.]"
    ops_target = r"tools%sops%s%s" % (ops_sep, ops_sep, agy_session.other_than(BENCH_HOLD))
    node = r"(.*[/\\])?node(\.exe)?['\"]?( -[^ ]+)* [^ ]*"
    return (_agy_run_deny(names)
            + _agy_run_deny(ops_target, suffix="")
            + [rf"command(regex:{node}{_lit(s)}.*)" for s in BENCHES if s != "edit_bench.mjs"]
            + [r"command(regex:%sedit_bench\.mjs['\"]?( %s)?)" % (node, agy_session.other_than("--show")),
               "command(regex:%s)" % BENCH_DENY,
               r"command(regex:.*agent_cargo\.py +%s(%s)\b.*)" % (_QUOTES, words),
               r"command(regex:%s)" % _PY_NO_SITE])


def _claude_py():
    """The venv's python as a Claude worker types it: py_spellings with / and \\, without the ../../ one."""
    out = [s for s in py_spellings() if ".." not in s]
    return list(dict.fromkeys(out + [s.replace("/", "\\") for s in out if not s.startswith("/")]))


def claude_allow(tree=None):
    """The programs a Claude worker may start, any arguments, and the scratch folder's Edit/Write. What runs inside
    them is claude_refusal's to decide (the tree_guard.py --worker hook, on every Bash call)."""
    out = [f"Bash({py}:*)" for py in _claude_py()] + ["Bash(node:*)", "Bash(npm run test:ts --prefix trainworld/app:*)"]
    out += [f"Bash(git {v}:*)" for v in GIT_READS_EXTRA] + ["Bash(git -C:*)", "Bash(git apply:*)", "Bash(git add:*)"]   # _git_refusal
    if tree:
        d = scratch_dir(tree)
        out += [f"Edit(/{_bash_path(d)}/**)", f"Write(/{_bash_path(d)}/**)"]   # //c/... is an absolute path in a rule
        out.append(f"Bash({' '.join(HOLD_WORDS)}:*)")
    return out


def prompt_lines(tree=None):
    """The Python commands in a Gemini worker prompt's list of what runs."""
    import agent_cargo
    reads = ", ".join(f"{s} {v}".strip() for s, vs in PIPELINE_READS.items() for v in vs)
    py = VENV_PY
    out = [
        f"{py} trainworld/tools/agent_cargo.py test | wasm | check | figures"
        + "   (filtered run: test <name> [--ignored] [--nocapture] [--save <path>] [--secs N], never a bare --)"
        + "   (never raw cargo; test checks its suites first, then runs the tests of the modules you changed (the landing runs them all); "
        + "wasm only when app/ or game checks need it)",
        f"{py} trainworld/tools/agent_cargo.py cargo " + " | ".join(agent_cargo.WORKER_VERBS)
        + " ...   (compile only: test needs --no-run before --; no --release, other --profile or --target-dir)",
        f"{py} trainworld/tools/<script>.py, trainworld/<board|checks>/.../<script>.py ... and trainworld/pipeline/test_*.py "
        f"...; {py} -m " + " | ".join(PY_MODULES) + f" ...; {py} -m py_compile [-q] trainworld/<path>.py ...; "
        f"{py} -m ruff check [options] [trainworld/<path> ...]; "
        "your python writes only in your tree, your scratch folder and the temp folder",
        f"{py} trainworld/pipeline/<script>.py, read-only forms only: " + reads,
        "  (not tools/ops, tools/aws or the orchestrator's " + ", ".join(REFUSED_SCRIPTS[:3]) + " and the like)",
        "node --check trainworld/<file>.mjs; node [--test] trainworld/<tools|board|checks>/<name>.test.mjs ...; "
        "npm run test:ts --prefix trainworld/app src/<path>.test.ts; git "
        + " | ".join(GIT_READS_EXTRA) + " ...",
    ]
    if tree:
        out.append(f"your scratch folder {scratch_dir(tree)} takes files you write (screenshots: play.mjs shot); "
                   f"{twpaths.maps().as_posix()}/{VENV_PY} [-I] {scratch_dir(tree)}/<name>.py [args] or node "
                   f"{scratch_dir(tree)}/<name>.mjs [args] runs a script you wrote in it, for a read-only "
                   "reproduction of a failing build step on real data")
        out.append(f"node trainworld/checks/{AGENT_TREE} {TREE_RESTORE} {tree} trainworld/<file> ...   (restore tracked files to HEAD)")
        hold = " ".join(HOLD_WORDS)
        out += [f'{hold} [-Cores 4] -Run "node trainworld/tools/edit_bench.mjs ..." (or perf_bench.mjs run | compare ..., '
                f"perf_bench.mjs build . --label {tree}[-name], fps_bench.mjs <absolute dist from that build> --save <save> ..., "
                "or either read-only scratch command above "
                r"with simple arguments, using venv\Scripts\python.exe for Python), only the timings your brief asks for; never "
                "--baseline, --published or --shots",
                "node trainworld/tools/edit_bench.mjs --show [run id]   (prints a stored run)"]
    return out


def _claude_rule_regex(body):
    r"""A Bash rule as Claude Code's own matcher reads it. Ending in :*, it is the text before, taken literally (a * too),
    then any arguments. Otherwise * is any text and \* and \\ are a literal * and \; a lone trailing " *" is optional.
    A rule with no wildcard is the exact command."""
    if body.endswith(":*") and len(body) > 2:
        return re.compile(re.escape(body[:-2]) + r"( .*)?", re.S)
    tokens = re.findall(r"\\\*|\\\\|.", body, re.S)
    if "*" not in tokens:
        return re.compile(re.escape(body))
    optional = tokens.count("*") == 1 and tokens[-2:] == [" ", "*"]
    out = "".join(".*" if t == "*" else re.escape(t[-1]) for t in (tokens[:-2] if optional else tokens))
    return re.compile(out + (r"( .*)?" if optional else ""), re.S)


def _shell_form(s):
    """A command as the shell and Windows read it: lower case, / for \\, no quotes, single spaces."""
    return " ".join(s.lower().replace("\\", "/").replace('"', "").replace("'", "").split())


_PY_RUN = r"(\S*/)?(python[0-9.]*|py|pythonw)(\.exe)?( |$)"
# A refused script or folder run by an interpreter named anywhere before it, and agent_cargo's forms that reach outside
# the tree. python -m ruff check and -m py_compile run no script, so REFUSED_SCRIPTS and tools/ops are checked too (Anita 12-07).
_RUN_REFUSED = re.compile(r"(python(?!\S*( -[a-z]+)* -m (ruff check|py_compile) )|(^| )py |node |powershell|pwsh)(.*[/ ])?((%s)|(.*\.)?tools[/.](%s)[/.])|agent_cargo\.py (%s)"
                          % ("|".join(map(_lit, REFUSED_SCRIPTS)), "|".join(REFUSED_DIRS), "|".join(AGENT_CARGO_REFUSED)))
# The read-only inspect tools' options that write a file or run a program.
_INSPECT_WRITES = re.compile(r"sort( .*)? (-[a-z]*o|--o|--com)|rg( .*)? --pre")
# node's options that run the code that follows them instead of a file.
_NODE_INLINE = re.compile(r"-[a-z]*[ep]|--eval(=.*)?|--print(=.*)?")
_UP = re.compile(r"(^|[/=])\.\.(/|$)")   # a ".." path step


def _python_refusal(part, tree):
    """Why a python part (shell form) is refused, or None."""
    if re.fullmatch(_PY_NO_SITE, part):
        return "python -S skips the venv's write guard"
    mod = re.fullmatch(r"\S+( -[a-z]+)* -m ((ruff|py_compile)( .*)?)", part)
    if mod:
        return _ruff_refusal(mod[2]) if mod[3] == "ruff" else _py_compile_refusal(mod[2])
    if re.fullmatch(r"\S+( -[a-z]+)* %s( .*)?" % py_runs(tree, "/", lower=True), part):
        return None
    return (f"a worker's python runs -m {'|'.join(PY_MODULES)}, -m py_compile, -m ruff check, a script in trainworld/tools/ "
            f"or under trainworld/{'|'.join(PY_DIRS)}/, {NEW_ZONES_MAP}, trainworld/pipeline/test_*.py, a read-only pipeline form, "
            f"{CORES} list | claim <1-8> {tree or '<your tree>'} | release {tree or '<your tree>'}, or a .py in "
            f"{scratch_dir(tree) if tree else 'your scratch folder'} (by its full path)")


def _ruff_refusal(part):
    if re.fullmatch(ruff_check_form("/"), part):
        return None
    return "ruff runs as ruff check [options] [trainworld/<path> ...], with no -c, --config, -o, --output-file, --cache-dir or junction paths"


def _py_compile_refusal(part):
    if re.fullmatch(py_compile_form("/"), part):
        return None
    return "py_compile runs as -m py_compile [-q] trainworld/<path>.py ..."


def _ts_test_refusal(part):
    if re.fullmatch(ts_test_form("/"), part):
        return None
    return "TS unit tests run as npm run test:ts --prefix trainworld/app src/<path>.test.ts (no options, no paths outside src/)"


def _node_refusal(part, tree):
    """Why a node part (shell form) is refused, or None: it runs a file in the worker's own tree (a relative path) or
    its scratch folder, not code inline, and names no ".." path. agent-tree.mjs checks worker commands in workerRefusal."""
    words = part.split()
    if any(_UP.search(w) for w in words):
        return "'..' in a node command; name paths from your tree root"
    for w in words[1:]:
        if _NODE_INLINE.fullmatch(w):
            return "node runs a file, not code inline"
        if not w.startswith("-"):
            outside = w.startswith("/") or re.match(r"[a-z]:", w)
            if outside and not any(w.startswith(d.lower() + "/") for d in scratch_run_dirs(tree)):
                return "node runs a file in your tree (a relative path) or your scratch folder"
            return None
    return None


_KEPT_REDIRECT = re.compile(r"&?>>?[ \t]*(&\d+|/dev/null(?=[\s;&|]|$))")


def _split(cmd, diagnosis=False):
    """(the parts of a command as bash runs them, None) or (None, why the hook won't read it). Parts end at &&, ||, ;, |,
    & and newlines outside quotes; a backslash keeps the next character (outside single quotes). Refused: $( and
    backticks (also in double quotes, where bash still runs them), <( and >(, an unquoted # (a comment hides the rest from
    this reading, not from bash) and a > or >> into a file (2>&1, >&2 and /dev/null pass)."""
    parts, cur, quote, i = [], "", None, 0
    while i < len(cmd):
        c, kept = cmd[i], None
        if quote == "'":
            quote = None if c == "'" else quote
        elif c == "\\":
            kept = cmd[i:i + 2]
        elif c == "`" or cmd.startswith("$(", i):
            return None, "a $( ) or backtick"
        elif quote == '"':
            quote = None if c == '"' else quote
        elif c in "'\"":
            quote = c
        elif cmd.startswith(("<(", ">("), i):
            return None, "a <( ) or >( )"
        elif c == "#" and (not cur or cur[-1].isspace()):
            return None, "a # comment"
        elif c in ">&" and (m := _KEPT_REDIRECT.match(cmd, i)):
            kept = m[0]
        elif c == ">":
            return None, "a > or >> into a file (a worker writes files with Edit or Write)"
        elif (m := re.match(r"&&|\|\||[;|&\n]", cmd[i:])):
            parts.append(cur)
            cur, i = "", i + len(m[0])
            continue
        cur += kept or c
        i += len(kept or c)
    parts = [p.strip() for p in parts + [cur] if p.strip()]
    if diagnosis:
        for raw in parts:
            if re.fullmatch(DIAGNOSIS_OTHER_TESTS, re.sub(_WRAPPERS, "", _shell_form(raw))):
                return None, "a test outside agent_cargo.py test during diagnosis"
    return parts, None


def _git_refusal(part, tree):
    """Why a git part (shell form) is refused beyond the runners' deny rules, or None: git -C only reads, and git apply
    applies one patch in the worker's own tree that touches no shared folder or bookkeeping doc, where the patch says
    (no --directory or --unsafe-paths)."""
    words = part.split()
    if words[1] == "-c":   # git -C in shell form; git -c name=value is a deny rule
        return None if len(words) > 3 and words[3] in GIT_C_VERBS else f"git -C <folder> only reads: {'|'.join(GIT_C_VERBS)}"
    if words[1] == "apply":
        patches = [w for w in words[2:] if not w.startswith("-")]
        if not tree or len(patches) != 1 or any(w.startswith(("--directory", "--unsafe-paths")) for w in words):
            return "git apply takes one patch file, in your own tree, without --directory or --unsafe-paths"
        return _patch_refusal(patches[0])
    return None


def _patch_paths(path):
    """The repo paths a patch file touches (both sides of every file), or None when it can't be read. Each header path
    counts both as written and with its first step dropped, as git apply's default -p1 reads it."""
    if path.startswith("/") and len(path) > 2 and path[2] == "/":
        path = path[1] + ":" + path[2:]
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    out = set()
    for line in text.splitlines():
        if line.startswith(("diff --git ", "--- ", "+++ ")):
            words = [line[4:].split("\t")[0].strip()] if line.startswith(("---", "+++")) else line[11:].split()
            for p in (w.strip('"') for w in words if w.strip('"') != "/dev/null"):
                out.update({p, p.split("/", 1)[-1]})
        elif line.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
            out.add(line.split(" ", 2)[2].strip().strip('"'))
    return out


def protected_path(p):
    """Whether a path from a tree's root is one a worker never writes: a bookkeeping doc, .git, .claude, a folder linked
    into every tree (gemini_agent.PROTECTED), or one that climbs out with "..". For git apply and builder.py's edits."""
    import gemini_agent   # loaded already wherever claude_refusal runs (tree_guard imports claude_agent)
    steps = [s for s in p.replace("\\", "/").lower().split("/") if s not in ("", ".")]
    p = "/".join(steps)
    return ".." in steps or any(p == q.lower() or p.startswith(q.lower() + "/") for q in gemini_agent.PROTECTED)


def _patch_refusal(path):
    """Why applying the patch file is refused, or None: it writes only what the worker's file tools may write."""
    paths = _patch_paths(path)
    if not paths:
        return f"git apply: can't read a file in the patch {path}"
    bad = sorted(p for p in paths if protected_path(p))
    return f"git apply: the patch touches {', '.join(bad)}, which a worker doesn't write" if bad else None


# Words Claude Code may drop before it matches a rule (timeout 5 git apply ...): the hook checks each part without them.
_WRAPPERS = r"^(((timeout|time|nice|nohup|stdbuf|env|command|exec|builtin)( -\S+| [0-9.]+[a-z]?)*|[a-z_][a-z0-9_]*=\S*) )+"


def _programs(tree):
    """The programs worker-settings.json lets a Claude worker start (shell form): the first word of each Bash rule."""
    import claude_agent   # imports this module; loaded already wherever claude_refusal runs
    return {_shell_form(r[5:-1].split(":*")[0]).split(" ")[0] for r in claude_agent.worker_allow_rules(tree) if r.startswith("Bash(")}


def _command_refusal(why, command, parts):
    message = f"refused: {why} ({command})"
    if len(parts) == 1 and _shell_form(command).partition(" ")[0] in ("cp", "copy", "copy-item"):
        return f"{message}. To copy to a new destination, use {COPY_COMMAND}"
    return message


def claude_refusal(cmd, deny, tree=None):
    """Why tree_guard.py --worker refuses a Claude worker's Bash command on `tree`, or None. The settings allow whole
    programs (claude_allow); per part as bash splits the command (_split, which also refuses writes into files,
    substitutions and comments), this refuses a program the settings don't name (acceptEdits may approve rm, mv or cp
    itself), a deny rule matching the part in lower case and without quotes, and what the module doc lists."""
    parts, why = _split(cmd, diagnosis=twpaths.worker_diagnosis())
    if why:
        return f"refused: {why} in a worker command ({cmd})"
    rules = [_claude_rule_regex(_shell_form(r[5:-1])) for r in deny if r.startswith("Bash(") and not r.startswith("Bash(git")]
    programs = _programs(tree)
    for raw in parts:
        full = _shell_form(raw)
        part = re.sub(_WRAPPERS, "", full)
        program = part.split(" ", 1)[0]
        why = (_part_refusal(raw, full, part, tree, rules) if program in programs
               else f"{program} is not a program a worker runs")
        if why:
            return _command_refusal(why, full, parts)
    return None


def _part_refusal(raw, full, part, tree, rules):
    if part.startswith("git "):
        return _git_refusal(part, tree)
    denied = any(r.fullmatch(f) for r in rules for f in (full, part))
    # a benchmark is matched as typed, quotes and case kept
    if not denied and any(re.fullmatch(f, raw) for f in bench_forms("/", tree)) and not re.fullmatch(BENCH_DENY, raw):
        return None
    if denied or _RUN_REFUSED.search(part):
        return "the orchestrator's, not a worker's"
    if part.startswith("powershell"):
        return f"powershell runs only {BENCH_HOLD} on a benchmark"
    if re.match(_PY_RUN, part):
        return _python_refusal(part, tree)
    if re.match(r"(\S*/)?node(\.exe)? ", part):
        return _node_refusal(part, tree)
    if part.startswith("npm ") and not re.match(r"npm (--prefix trainworld/app )?run check( |$)", part):
        return _ts_test_refusal(part)
    if part.startswith("npx ") and not re.match(r"npx (--prefix trainworld/app )?tsc --noemit( |$)", part):
        return "npx runs only tsc --noEmit (use npm run test:ts --prefix trainworld/app src/<path>.test.ts for TS tests)"
    if re.match(r"ruff( |$)", part):
        return _ruff_refusal(part)
    return "an option that writes a file or runs a program" if _INSPECT_WRITES.match(part) else None


# What Claude Code strips before it matches a Bash rule (its docs, "Wrappers"); unlike _WRAPPERS, no VAR=value prefix.
_CLAUDE_WRAPPERS = r"^(((timeout|time|nice|nohup|stdbuf|command|builtin|noglob)( -\S+| [0-9.]+[a-z]?)*) )+"


def claude_rules_refusal(cmd, allow, deny, diagnosis=False):
    """Why Claude Code's own match of a worker's Bash rules refuses cmd, or None: as Claude Code splits a compound
    command, every part must match an allow rule (wrappers stripped) and none a deny rule (a deny beats an allow), case
    and quotes as typed. builder.py applies it for a tw-builder, where no settings file holds the worker's rules."""
    parts, why = _split(cmd, diagnosis)
    if why:
        return f"refused: {why} in a worker command ({cmd})"
    allowed = [_claude_rule_regex(r[5:-1]) for r in allow if r.startswith("Bash(")]
    denied = [_claude_rule_regex(r[5:-1]) for r in deny if r.startswith("Bash(")]
    for raw in parts:
        bare = re.sub(_CLAUDE_WRAPPERS, "", raw)
        if any(r.fullmatch(p) for r in denied for p in (raw, bare)):
            return _command_refusal("a worker's deny rule matches it", raw, parts)
        if not any(r.fullmatch(bare) for r in allowed):
            return _command_refusal("no rule of a worker's allows it", raw, parts)
    return None


def claude_ok(cmd, allow, deny, tree=None):
    """Claude Code's Bash rule match (claude_rules_refusal) plus the tree_guard.py --worker hook."""
    return not claude_rules_refusal(cmd, allow, deny) and not claude_refusal(cmd, deny, tree)


def agy_ok(cmd, allow, deny):
    def hits(rules):
        return any(r.startswith("command(regex:") and re.fullmatch(r[len("command(regex:"):-1], cmd) for r in rules)
    return hits(allow) and not hits(deny)


def agy_write_ok(path, tree, allow, deny):
    """Model agy's folder rules after junction resolution, including the workspace's implicit grant."""
    root = twpaths.maps() / ".tw-trees" / tree

    def resolved(p):
        p = root / p
        for link in JUNCTIONS:
            if p.is_relative_to(root / link):
                return (twpaths.maps() / p.relative_to(root)).resolve()
        return p.resolve()

    target = resolved(path)

    def hits(rules):
        prefix = "write_file("
        return any(target.is_relative_to(resolved(r[len(prefix):-1])) for r in rules if r.startswith(prefix))
    return (target.is_relative_to(root.resolve()) or hits(allow)) and not hits(deny)


def verdict(cmd, tree=None):
    """{"gemini": bool, "claude": bool} for one command, by the rules each runner writes for the worker on `tree`."""
    import claude_agent
    import gemini_agent
    g = gemini_agent.settings(tree)["permissions"]
    c = claude_agent.worker_settings(tree)["permissions"]
    return {"gemini": agy_ok(cmd, g["allow"], g["deny"]), "claude": claude_ok(cmd, c["allow"], c["deny"], tree)}


if __name__ == "__main__":
    if len(sys.argv) not in (2, 4) or (len(sys.argv) == 4 and sys.argv[2] != "--tree"):
        sys.exit(__doc__)
    tree = sys.argv[3] if len(sys.argv) == 4 else None
    write = re.fullmatch(r"write_file\((.+)\)", sys.argv[1])
    if tree and write:
        import gemini_agent
        v = {"gemini": agy_write_ok(write[1], tree, **gemini_agent.settings(tree)["permissions"])}
    else:
        v = verdict(sys.argv[1], tree)
    print(", ".join(f"{k}: {'allowed' if ok else 'refused'}" for k, ok in v.items()))
    sys.exit(0 if all(v.values()) else 1)
