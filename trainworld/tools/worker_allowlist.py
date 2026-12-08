"""The commands an unattended code worker may run beyond git reads and the typecheck, one list for both runners:
gemini_agent.py renders it as agy regex rules; for Claude, claude_agent.py's settings allow whole programs (claude_allow)
and the tree_guard.py --worker hook decides each python and node form from the same lists (claude_refusal), so the two
can't drift apart (test_worker_allowlist.py also checks that the brief never tells a worker to run a refused command).

    python trainworld/tools/worker_allowlist.py "<command>" [--tree <name>]    whether a Gemini and a Claude worker (on tree <name>) may run it

A worker runs scripts under trainworld/tools/ (its own new ones too) at the trust of the checks it already runs (Anita
12-06): asked, not enforced, since an allowed command runs whatever the tree holds. It writes files in its scratch folder,
and runs from it only a script directly in it, a .py with the venv's python or a .mjs with node (scratch_run: a read-only
reproduction of a failing build step on real data, her 12-07); vite-node and node --test run nothing there (screenshots
come from checks/play.mjs). The orchestrator's own scripts, the scripts that write packs, plans or outside the tree,
tools/ops and tools/aws stay refused by name where they are run (reading them is fine). The 12-07 permission sweep
(artifacts/trainworld/review/worker-permission-sweep.md, P2-P12) added node --check, any check under checks/, tools/
and board/ tests, more git reads, git -C reads of agent trees (Claude) and git apply of a parked patch (Claude). Anita's
12-07 grants (given when needed, sanity-checked after; Neon's review closed each to one exact form): git add -- of the own
tree's conflicted files while its rebase is stopped (Claude, _add_refusal), ruff check on tree paths with no option,
tools/ops too (ruff_form; Gemini has no tools/ops, agy_session's backstop), and cores.py claim/release under the worker's
own tree name (both, cores_form; the runner releases it at the end). These rules guard against a worker's
mistakes: names match in any case (Windows paths do), a Claude worker's command may hold no ".." or > redirect, and
tree_guard.py --worker checks Claude's deny rules again on the command as the shell runs it (claude_refusal). Pipeline scripts
download data, run world builds and write packs, the plan and borders.json, so a worker runs only pipeline/test_*.py and
the read-only forms in PIPELINE_READS. The NYC figure diff writes only where figure_out takes (Gemini: agy_figure_allow
and agy_deny; Claude: claude_refusal). Every Python command is accepted with the venv's python.exe only (another install skips the write guard,
twpaths.guard), by a relative or absolute path or as bare python (BARE_PY), with or without -I, with / or \\ in the paths.
"""
import os
import re
import sys
from pathlib import Path

import twpaths   # the maps root the rules name, asked at each use

TW = Path(__file__).resolve().parent.parent
CHECKS = TW / "checks"
# agent-tree.mjs makes and lands trees; a worker runs only these two, on its own tree (CLAUDE.md "Git worktrees").
# Deny rules beat allow rules, so agent-tree is not denied by name: it is left out of the checks a worker may run, and
# the two own-tree commands are allowed one by one.
AGENT_TREE = "agent-tree.mjs"
TREE_SUBCOMMANDS = ("rebase", "continue")
# The cores ledger (the maps root's cores.py, also from the tree's copy): a worker claims and releases under its own tree's
# name only (Anita 12-07), for the pipeline and scripts that start their own browser; the rest of cores.py is the orchestrator's.
CORES = "cores.py"

# Scripts whose other forms reach outside the tree: agent_cargo.py warm-seed/--tree refresh the shared seed or build
# another tree (agent_cargo.py refuses both in a worker run too, and holds its cargo form to compile-only commands).
SCRIPT_SUBCOMMANDS = {"agent_cargo.py": ("test", "wasm", "check", "tested", "checked"), "changelog.py": ("add", "list", "reword")}
AGENT_CARGO_REFUSED = ("warm-seed", "--tree")
# python -S skips site, so the venv's write guard (tw_write_guard.pth) never loads; -s is refused with it, as Claude's
# hook reads commands in lower case. Options before the script or -m only.
_PY_NO_SITE = r"(.*[ /\\])?(python[0-9.]*|py|pythonw)(\.exe)?['\"]?( -[A-Za-z]+| -[XWxw] [^ ]+)* -[A-Za-z]*[sS]( .*)?"
# The NYC figure diff (T-5589): save_net.py <save> <out>, then agent_cargo.py figures <args>, whose only writes besides
# its own sim/target build are demand_mem's --lines and --meta FILEs. Every path they write is one file name, no "..",
# directly in the tree's own sim/target behind figures- (off the files agent_cargo and the warm seed's hard links keep
# there) or in the worker's scratch folder by its main-tree path (the tree's artifacts/ is a link).
SAVE_NET = "trainworld/checks/save_net.py"
FIGURE_OUT_FLAGS = ("--lines", "--meta")
_NAME = r"[A-Za-z0-9_-]+(\.[A-Za-z0-9_-]+)*"
_QUOTES = "[\"']*"
# Pipeline forms that read and print, writing nothing outside the tree's own folders ("" takes any arguments). Add a
# form here only when its code shows it writes no pack, plan, borders.json, data cache or config.
PIPELINE_READS = {
    "world_plan.py": ("airports",),
    "admin_totals.py": ("check",),
    "brazil.py": ("check",),
    "campus_outlines.py": ("status",),
    "everyday_rates.py": ("show",),
    "parts_run.py": ("--status",),
    "realauto.py": ("report",),
    "market_pull.py": ("--dry",),
    "market_tourism.py": ("--dry",),
    "seams.py": ("--dry",),
    "zone_successors.py": ("--dry",),
    "seam_record.py": ("",),
}
PY_MODULES = ("unittest", "pytest", "py_compile")   # pytest is not in the venv yet; unittest runs the tests
# ruff check, bare or as python -m, only on paths in the tree's trainworld/ and with no option (Anita 12-07: lint any tools/
# file, tools/ops too): a ruff option can write anywhere (--fix, -o in any cluster, --config, --cache-dir), and ruff is
# a native program the venv's write guard never sees. A step never starts with "." (no "..", no hidden folder) or holds ~.
RUFF_SEG = "[A-Za-z0-9_-][A-Za-z0-9_.-]*"


def ruff_form(sep="/", lower=False):
    seg = RUFF_SEG.replace("A-Za-z", "a-z") if lower else RUFF_SEG
    return r"ruff check( trainworld(%s%s)*)*" % (sep, seg)
FIXED = ("trainworld/board/linecounts.py --dry-run",)
# The board, inbox, agents and handoff are the orchestrator's (the cores ledger too, but for CORES); deploy, queue and cleanup scripts act outside the tree.
REFUSED_SCRIPTS = ("tasks.py", "handoff.py", "reports.py", "asks.py", "tell.py", "agent_tokens.py",
                   "run_history.py", "gemini_agent.py", "gemini_audit.py", "claude_agent.py", "claude_audit.py",
                   "claude_play.py", "chain.py", "rebuildq.py", "scratch_sweep.py", "deploy.py", "r2_purge.py",
                   "restart_serve.py", "serve.py", "brief.py", "verdict.py", "packzip.py", "keep_assets.py",
                   "snap_wasm.py", "setbuilt.py", "restore.py", "export.py")
REFUSED_DIRS = ("ops", "aws")
# A refused name or folder is refused only where it is run (P2 of the 12-07 permission sweep): a command naming it after an
# interpreter. Reading, grepping or diffing tasks.py or tools/ops/ is harmless.
_AGY_RUNNER = r"(.*[ /\\])?(python3?|py|python\.exe|node|powershell|pwsh)(\.exe)?['\"]?( -[A-Za-z]+)* (.*[ /\\])?"
# Read-only git verbs beyond the shared reads (claude_agent._GIT_READ_SUBCOMMANDS, agy_session.read_rules).
GIT_READS_EXTRA = ("check-ignore", "rev-parse", "rev-list", "merge-base")
# git -C on another agent tree (P8): read verbs only, the target a .tw-trees folder (claude_refusal holds both).
GIT_C_VERBS = ("status", "diff", "log", "show", "grep", "ls-files", "blame")
# git apply of a parked patch (P11): these options only, one patch under artifacts/trainworld/ (not scratch/), applied in
# the worker's own tree (the hook's cwd). -3 touches the tree's index.
GIT_APPLY_OPTS = ("--check", "--stat", "--numstat", "--summary", "-3", "--3way", "-v", "--verbose")
# node: --check a file (P4), --test a test file (P6), only these arguments.
NODE_TEST_DIRS = ("tools", "board")
_NODE_CHECK = r"node --check trainworld/[a-z0-9_./-]+\.(mjs|js|cjs|ts)"
_NODE_TEST_ARG = (r"trainworld/checks/[a-z0-9_./-]+\.mjs|trainworld/(tools|board)/[a-z0-9_./-]+\.test\.mjs"
                  r"|--test-(name|skip)-pattern=[^ ]+|--test-only|2>&1")
# The folders agent-tree.mjs links into every tree from the main one (its LINKS): a write there is a write for every tree,
# so the file tools may not write through them (gemini_agent.PROTECTED, tree_guard.py). The worker's scratch folder is
# written by its main-tree path, outside the tree.
JUNCTIONS = ("trainworld/data", "trainworld/app/node_modules", "artifacts/trainworld", "venv")
VENV_PY = "venv/Scripts/python.exe"
# Bare names that are the venv's python in a worker run, as venv_scripts() comes first on its PATH (gemini_agent.worker_env).
# Not python3 or py: the venv has no python3.exe, and py is the launcher, which picks an install itself.
BARE_PY = ("python",)


def venv_scripts():
    """The venv's Scripts folder, first on a worker's PATH."""
    return str(twpaths.maps() / Path(VENV_PY).parent)


def _bash_path(p):
    """C:/x as Git Bash writes it: /c/x."""
    return "/" + p[0].lower() + p[2:] if len(p) > 1 and p[1] == ":" else p


def scratch_dir(tree):
    """The worker's folder for screenshots and other files it writes (scratch_run runs its .py files), outside its tree and outside the temp folder (which
    both runners deny): artifacts/trainworld/scratch/<tree>. The brief names it; prepare_run makes it."""
    return twpaths.scratch(tree).as_posix()


def trees_posix():
    return (twpaths.maps() / ".tw-trees").as_posix()


def py_spellings():
    """The venv's python as workers type it, forward slashes; _claude_py adds the backslash forms. Only the venv's
    python loads the write guard (twpaths.guard)."""
    absolute = f"{twpaths.maps().as_posix()}/{VENV_PY}"
    return (VENV_PY, "../../" + VENV_PY, absolute, f"'{absolute}'", _bash_path(absolute)) + BARE_PY


def scratch_run_dirs(tree):
    """The worker's scratch folder as a script path starts, by its main-tree path: C:/... and /c/... (agy adds the
    backslash form; claude_refusal reads \\ as /). Not through the tree's artifacts/ link, and never with no tree."""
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


def figure_out_dirs(tree, lower=False):
    """What a figure-diff output path starts with, then _NAME."""
    out = ["trainworld/sim/target/figures-"]
    if tree:
        d = scratch_dir(tree)
        out += [d + "/", _bash_path(d) + "/"]
    return [d.lower() for d in out] if lower else out


def _path_lit(s, sep):
    return "".join(sep if c == "/" else _lit(c) for c in s)


def figure_out(tree, sep, lower=False):
    return "(%s)%s" % ("|".join(_path_lit(d, sep) for d in figure_out_dirs(tree, lower)), _NAME)


def _cls(chars):
    return "".join("\\" + c if c in "\\]^-[" else c for c in sorted(chars))


def figure_not_out(tree, sep, seps, blank, lower=False):
    """A word (no blank) that figure_out does not match, without lookahead, which agy's engine may not take: a path that
    leaves the trie of figure_out_dirs or ends inside it, or a name that is empty or not _NAME."""
    tok = "[^%s]" % blank
    bad_name = r"(%s*[^A-Za-z0-9_.%s-]%s*|%s*\.\.%s*|\.%s*|%s*\.)?" % (tok, blank, tok, tok, tok, tok, tok)
    trie = {}
    for d in figure_out_dirs(tree, lower):
        node = trie
        for c in d:
            node = node.setdefault(c, {})

    def walk(node):
        if not node:
            return bad_name
        chars = set().union(*(seps if c == "/" else c for c in node))
        alts = [(sep if c == "/" else _lit(c)) + walk(child) for c, child in sorted(node.items())]
        return "([^%s%s]%s*|%s)?" % (_cls(chars), blank, tok, "|".join(alts))
    return walk(trie)


def _quoted(word):
    """A word with quotes anywhere in it, as PowerShell joins them."""
    return _QUOTES + _QUOTES.join(map(_lit, word)) + _QUOTES


def checks_scripts():
    """The node checks a worker may run with any arguments: every one but agent-tree.mjs and smoke.mjs (denied by name anyway)."""
    return sorted(p.name for p in CHECKS.glob("*.mjs") if p.name not in (AGENT_TREE, "smoke.mjs"))


def _subcommands():
    """(path under trainworld/, its allowed first arguments) for every script allowed only in some forms."""
    return [(f"tools/{s}", v) for s, v in SCRIPT_SUBCOMMANDS.items()] + [(f"pipeline/{s}", v) for s, v in PIPELINE_READS.items()]


def agy_checks(sep, safe):
    names = "|".join(map(_lit, checks_scripts()))
    return r"command(regex:node trainworld%schecks%s(%s)( %s*)?)" % (sep, sep, names, safe)


def agy_tree_allow(sep, tree):
    """rebase and continue on the worker's own tree, nothing after the name; cores.py claim and release under its name."""
    if not tree:
        return []
    return [r"command(regex:node trainworld%schecks%s%s (%s) %s)" % (sep, sep, _lit(AGENT_TREE), "|".join(TREE_SUBCOMMANDS), _lit(tree)),
            r"command(regex:%s %s)" % (_agy_py(sep), cores_form(tree))]


def cores_form(tree):
    """cores.py's forms a worker runs (CORES), as a regex on what follows the python: claim <1-8> <its tree> [--min <1-8>]
    [--timeout <s>], or release <its tree>. No --pid (the call's process ends with the call) and no note: the runner
    releases the claim when the session ends (gemini_agent.release_cores). Claude's hook reads commands in lower case,
    so claude_refusal also holds the name to its exact case (cores.py compares names by case)."""
    t = _lit(tree)
    return r"%s (claim [1-8] %s( --min [1-8])?( --timeout [0-9]{1,5})?|release %s)" % (_lit(CORES), t, t)


def _agy_py(sep):
    alts = "|".join(sorted({_lit(s).replace("/", sep) for s in py_spellings()}, key=len, reverse=True))
    return r"(%s)( -I)?" % alts


def agy_allow(sep, safe, arg):
    py = _agy_py(sep)
    subs = "|".join(r"%s( (%s))?" % (_lit(p).replace("/", sep), "|".join(_lit(s) for s in v if s)) if "" in v
                    else r"%s (%s)" % (_lit(p).replace("/", sep), "|".join(map(_lit, v))) for p, v in _subcommands())
    fixed = "|".join(_lit(f).replace("/", sep) for f in FIXED)
    return [
        r"command(regex:%s trainworld%s(%s)( %s*)?)" % (py, sep, subs, safe),
        # lower case only, so Tasks.py is not a way past the refused names (no script here has a capital)
        r"command(regex:%s trainworld%s(tools%s[a-z0-9_-]+|(pipeline|board)%stest_[a-z0-9_-]*)\.py( %s*)?)" % (py, sep, sep, sep, arg),
        r"command(regex:%s -m (%s)( %s*)?)" % (py, "|".join(map(_lit, PY_MODULES)), arg),
        r"command(regex:%s -m %s)" % (py, ruff_form(sep)),
        r"command(regex:%s (%s))" % (py, fixed),
    ]


def agy_figure_allow(sep, tree):
    """save_net.py with an output figure_out takes; agent_cargo.py figures runs by the tools rule of agy_allow."""
    word = r"[^ \t;&|<>$`(){}\r\n\"']+"
    return [r"command(regex:%s %s %s %s)" % (_agy_py(sep), _path_lit(SAVE_NET, sep), word, figure_out(tree, sep))]


def agy_scratch_run(sep, tree, arg):
    """The venv's python on one .py file, or node on one .mjs file, directly in the worker's scratch folder, any arguments."""
    if not tree:
        return []
    py = _agy_py(sep)
    dirs = "|".join(_path_lit(d, sep) for d in scratch_run_dirs(tree))
    return [r"command(regex:%s (%s)%s%s\.py( %s*)?)" % (py, dirs, sep, _NAME, arg),
            r"command(regex:node (%s)%s%s\.mjs( %s*)?)" % (dirs, sep, _NAME, arg)]


_AGY_WORD = r"[^ \t;&|<>$`\"'(){}\r\n]+"   # one unquoted word
_AGY_QUOTED = r"\"[^\"$`\r\n]*\""          # a double-quoted word, which may hold | (a wait.mjs pattern)


def agy_more_allow(sep, arg):
    """node --check a file (P4), a task check the worker wrote (P5), node --test of a tools/ or board/ test (P6), wait.mjs
    with a quoted pattern holding | (P9), and the extra read-only git verbs (P7)."""
    words = "( (%s|%s))*" % (_AGY_WORD, _AGY_QUOTED)
    return [
        r"command(regex:node --check trainworld%s[^ \t;&|<>$`\"'\r\n]+\.(mjs|js|cjs))" % sep,
        r"command(regex:node trainworld%schecks%st[0-9][a-z0-9_.-]*\.mjs%s)" % (sep, sep, words),
        r"command(regex:node trainworld%schecks%swait\.mjs%s)" % (sep, sep, words),
        r"command(regex:node --test trainworld%s(%s)%s[a-z0-9_.-]+\.test\.mjs)" % (sep, "|".join(NODE_TEST_DIRS), sep),
        r"command(regex:git (%s)( %s*)?)" % ("|".join(map(_lit, GIT_READS_EXTRA)), arg),
    ]


def agy_write(tree):
    """The worker's file tools may write its scratch folder."""
    return ["write_file(%s)" % scratch_dir(tree)] if tree else []


def _figures_bad(blank, flags, not_out):
    """agent_cargo.py figures writing a --lines or --meta FILE that figure_out does not take."""
    return r".*agent_cargo\.py[%s]+%s([%s].*)?[%s](%s)[%s]+%s([%s].*)?" % (
        blank, flags[0], blank, blank, "|".join(flags[1:]), blank, not_out, blank)


def agy_deny(tree=None):
    """tools/ops and tools/aws are in agy_session.backstop_rules already."""
    # agent_cargo's forms with quotes anywhere in the word ("cargo", ca""rgo), as a shell drops them
    words = "|".join(_QUOTES.join(map(_lit, w)) for w in AGENT_CARGO_REFUSED)
    sep, blank = r"[/\\]", r" \t"
    flags = [_quoted("figures")] + [_quoted(f) for f in FIGURE_OUT_FLAGS]
    return [r"command(regex:%s(%s).*)" % (_AGY_RUNNER, "|".join(map(_lit, REFUSED_SCRIPTS))),
            r"command(regex:.*agent_cargo\.py +%s(%s)\b.*)" % (_QUOTES, words),
            r"command(regex:%s)" % _PY_NO_SITE,
            r"command(regex:%s)" % _figures_bad(blank, flags, figure_not_out(tree, sep, "/\\", blank))]


def _claude_py():
    """The venv's python as a Claude worker types it: py_spellings with / and \\ (claude_refusal refuses any "..")."""
    out = [s for s in py_spellings() if ".." not in s]
    return list(dict.fromkeys(out + [s.replace("/", "\\") for s in out if not s.startswith("/")]))


def claude_allow(tree=None):
    """The programs a Claude worker may start, any arguments, and the scratch folder's Edit/Write. Which python and node
    forms run is claude_refusal's to decide (the tree_guard.py --worker hook, on every Bash call)."""
    out = [f"Bash({py}:*)" for py in _claude_py()] + ["Bash(node:*)", "Bash(npx vite-node:*)"]
    out += [f"Bash(git {v}:*)" for v in GIT_READS_EXTRA] + ["Bash(git -C:*)", "Bash(git apply:*)", "Bash(git add:*)"]   # _git_refusal
    if tree:
        d = scratch_dir(tree)
        out += [f"Edit(/{_bash_path(d)}/**)", f"Write(/{_bash_path(d)}/**)"]   # //c/... is an absolute path in a rule
    return out


def prompt_lines(tree=None):
    """The Python commands in a worker prompt's list of what runs."""
    import agent_cargo
    reads = ", ".join(f"{s} {v}".strip() for s, vs in PIPELINE_READS.items() for v in vs)
    py = VENV_PY
    out = [
        f"{py} trainworld/tools/agent_cargo.py " + " | ".join(SCRIPT_SUBCOMMANDS["agent_cargo.py"])
        + "   (never raw cargo; test runs check first, then claims cores and writes tw-sim-tested; wasm only when app/ or game checks need it)",
        f"{py} trainworld/tools/agent_cargo.py cargo " + " | ".join(agent_cargo.WORKER_VERBS)
        + " ...   (compile only: test needs --no-run before --; no --release, other --profile or --target-dir)",
        f"{py} trainworld/tools/changelog.py " + " | ".join(SCRIPT_SUBCOMMANDS["changelog.py"]) + " ...",
        f"{py} trainworld/tools/<script>.py ... and trainworld/pipeline/test_*.py ...; {py} -m "
        + " | ".join(PY_MODULES) + " ...; " + f"{py} -m ruff check [trainworld/<path> ...] (no options)",
        f"{py} trainworld/pipeline/<script>.py, read-only forms only: " + reads,
        f"the NYC figure diff: {py} {SAVE_NET} <save> <out>, then {py} trainworld/tools/agent_cargo.py figures "
        "--zones nyc --save <out> --rounds 3 --lines <file>; <out>, --lines and --meta are one file named "
        "trainworld/sim/target/figures-<name>" + (f" or {scratch_dir(tree)}/<name>" if tree else ""),
        "  (not tools/ops, tools/aws or the orchestrator's " + ", ".join(REFUSED_SCRIPTS[:3]) + " and the like)",
        "node --check trainworld/<file>.mjs; node --test trainworld/tools/<name>.test.mjs (or board/); git "
        + " | ".join(GIT_READS_EXTRA) + " ...",
    ]
    if tree:
        out.append(f"your scratch folder {scratch_dir(tree)} takes files you write (screenshots: play.mjs shot); "
                   f"{twpaths.maps().as_posix()}/{VENV_PY} [-I] {scratch_dir(tree)}/<name>.py [args] or node "
                   f"{scratch_dir(tree)}/<name>.mjs [args] runs a script you wrote directly in it, for a read-only "
                   "reproduction of a failing build step on real data (write only in that folder)")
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
    """A command as the shell and Windows read it: lower case, / for \\, no quotes, single spaces, 0x/0o/0b numbers
    in decimal (node's Number() reads 0x2260 as 8800)."""
    s = " ".join(s.lower().replace("\\", "/").replace('"', "").replace("'", "").split())
    return re.sub(r"\b0(x[0-9a-f]+|o[0-7]+|b[01]+)\b", lambda m: str(int(m[0], 0)), s)


def _figure_refusals(tree):
    """Shell-form regexes of the figure-diff commands claude_allow's broad rules let through but figure_out refuses."""
    out = figure_out(tree, "/", lower=True)
    run_save_net = r"(\S*/)?(python3?|py|python\.exe)( -i)? %s" % _lit(SAVE_NET)
    bad_save_net = r"%s(?! [^ ]+ %s$)( .*)?" % (run_save_net, out)
    return [re.compile(bad_save_net), re.compile(_figures_bad(" ", ["figures"] + list(FIGURE_OUT_FLAGS),
                                                              figure_not_out(tree, "/", "/", " ", lower=True)))]


_PY_RUN = r"(\S*/)?(python[0-9.]*|py|pythonw)(\.exe)?( |$)"
_NODE_RUN = r"(\S*/)?node(\.exe)?( |$)"
# A refused script or folder run by an interpreter named anywhere before it (P2), agent_cargo's forms that reach outside
# the tree, and vite-node on a scratch folder (python and node run there only by _python_refusal's and _node_refusal's form).
# python -m ruff check reads the files it names (only in ruff_form), so tools/ops is linted too (Anita 12-07).
_RUN_REFUSED = re.compile(r"(python(?!\S* (-i )?-m ruff check )|(^| )py |node |powershell|pwsh).*([/ ](%s)|tools/(%s)/)|agent_cargo\.py (%s)|vite-node .*artifacts/trainworld/scratch/"
                          % ("|".join(map(_lit, REFUSED_SCRIPTS)), "|".join(REFUSED_DIRS), "|".join(AGENT_CARGO_REFUSED)))
# The read-only inspect tools' options that write a file or run a program.
_INSPECT_WRITES = re.compile(r"sort( .*)? (-[a-z]*o|--o|--com)|rg( .*)? --pre")
_RUFF_RUN = re.compile(r"(\S+ (-i )?-m )?ruff( |$)")
# A script path a worker runs: no glob, brace or ~ (a short name), which bash or Windows would turn into another script.
_PATH = r"[a-z0-9_./-]+"


def _scratch_script(tree, ext):
    dirs = "|".join(_lit(d.lower()) for d in scratch_run_dirs(tree))
    return [r"(%s)/%s\.%s" % (dirs, _NAME.lower(), ext)] if dirs else []


def _python_refusal(part, tree):
    """Why a python part (shell form) is refused, or None: only the venv's python [-I], on a tools/ script, a pipeline or
    board test, a read-only pipeline form (PIPELINE_READS), save_net.py, -m PY_MODULES, FIXED, or (scratch_run) one .py
    directly in the worker's own scratch folder."""
    spell = "|".join(_lit(s.strip("'").lower()) for s in py_spellings() if ".." not in s)
    runs = [r"-m (%s)" % "|".join(map(_lit, PY_MODULES)), r"trainworld/tools/[a-z0-9_-]+\.py", r"trainworld/(pipeline|board)/test_[a-z0-9_-]+\.py",
            _lit(SAVE_NET), *_scratch_script(tree, "py")]
    runs += [_lit(f"trainworld/pipeline/{s}") + ("" if v == ("",) else " (%s)" % "|".join(map(_lit, v))) for s, v in PIPELINE_READS.items()]
    exact = [*map(_lit, FIXED), "-m " + ruff_form(lower=True)] + ([cores_form(tree.lower())] if tree else [])
    if re.fullmatch(r"(%s)( -i)? ((%s)( .*)?|%s)" % (spell, "|".join(runs), "|".join(exact)), part):
        return None
    return (f"a worker's python is {VENV_PY} [-I] on trainworld/tools/<script>.py, trainworld/pipeline/test_*.py or "
            f"board/test_*.py, a read-only pipeline form, -m {'|'.join(PY_MODULES)}, -m ruff check [trainworld/<path> ...] "
            f"(no options), {CORES} claim <1-8> {tree or '<your tree>'} [--min <1-8>] [--timeout <s>] or release "
            f"{tree or '<your tree>'}, or one .py directly in {scratch_dir(tree) if tree else 'your scratch folder'} "
            "(by the venv's full path)")


def _node_refusal(part, tree):
    """Why a node part (shell form) is refused, or None: a check is one .mjs word under trainworld/checks/ (P5),
    agent-tree.mjs only rebase or continue on the worker's own tree, node --check takes one file (P4), node --test only
    test paths in the tree and a few options (P6), and node runs one .mjs directly in the worker's scratch folder (P10)."""
    if "agent-tree" in part:
        own = tree and re.fullmatch(r"node trainworld/checks/agent-tree\.mjs (%s) %s" % ("|".join(TREE_SUBCOMMANDS), _lit(tree.lower())), part)
        return None if own else "agent-tree.mjs runs only as node trainworld/checks/agent-tree.mjs rebase|continue <your tree>"
    words = part.split()[2:]
    if part.startswith("node --test ") and all(re.fullmatch(_NODE_TEST_ARG, w) for w in words) and any(w.startswith("trainworld/") for w in words):
        return None
    runs = [r"trainworld/checks/%s\.mjs" % _PATH, *_scratch_script(tree, "mjs")]
    if re.fullmatch(r"node (%s)( .*)?|%s( 2>&1)?" % ("|".join(runs), _NODE_CHECK), part):
        return None
    return ("node runs a check (node trainworld/checks/<name>.mjs [args]), node --check trainworld/<file>.mjs, node --test "
            "trainworld/tools/<name>.test.mjs (or checks/, board/) [--test-name-pattern=<text>], or one .mjs directly in your "
            "scratch folder")


_KEPT_REDIRECT = re.compile(r"&?>>?[ \t]*(&\d+|/dev/null(?=[\s;&|]|$))")


def _split(cmd):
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
    return [p.strip() for p in parts + [cur] if p.strip()], None


def _git_refusal(part, n_parts, tree):
    """Why a git part (shell form) is refused beyond the exact rules, or None: git -C reads another agent tree (P8),
    git apply applies one parked patch under artifacts/trainworld/ in the worker's own tree, alone in its command (P11),
    and git add marks files decided while the worker's own rebase is stopped (_add_refusal)."""
    root = twpaths.maps().as_posix()
    maps = "|".join(_lit(m.lower()) for m in (root, _bash_path(root)))
    if part.startswith("git -c "):   # git -C in shell form; git -c name=value is denied by its own rule as well
        m = re.fullmatch(r"git -c (\S+) (\S+)( .*)?", part)
        if not (m and ".." not in m[1] and re.fullmatch(r"(%s)/\.tw-trees/[^/ ]+(/trainworld)?/?" % maps, m[1]) and m[2] in GIT_C_VERBS):
            return f"git -C only reads another agent tree: git -C {trees_posix()}/<tree> {'|'.join(GIT_C_VERBS)} ..."
    elif re.match(r"git apply( |$)", part):
        words = part.split()[2:]
        seg = r"[a-z0-9_]([a-z0-9_.-]*[a-z0-9_-])?"   # no . or .. step, no trailing dot (Windows drops it)
        patch = r"(%s)/artifacts/trainworld/(?!scratch)%s(/%s)*\.(patch|diff)" % (maps, seg, seg)
        if not (tree and n_parts == 1 and words and re.fullmatch(patch, words[-1]) and ".." not in words[-1]
                and all(w in GIT_APPLY_OPTS for w in words[:-1])):
            return (f"git apply takes one patch under {root}/artifacts/trainworld/ (not scratch/), from your "
                    f"own tree, alone in its command, with only {' '.join(GIT_APPLY_OPTS)}")
        return _patch_refusal(words[-1])
    elif re.match(r"git add( |$)", part):
        return _add_refusal(part.split()[2:], tree)
    return None


def rebase_stopped(tree):
    """True while agent tree `tree` has a rebase stopped (on a conflict: agent-tree.mjs rebase leaves none otherwise)."""
    gd = twpaths.git_dir(twpaths.maps() / ".tw-trees" / tree)
    return any((gd / d).is_dir() for d in ("rebase-merge", "rebase-apply"))


def conflicted(tree):
    """The repo paths agent tree `tree` has unmerged (git diff --diff-filter=U), or None when git can't say."""
    import subprocess
    try:
        r = subprocess.run(["git", "-C", str(twpaths.maps() / ".tw-trees" / tree), "-c", "core.quotepath=false", "diff",
                            "--name-only", "--diff-filter=U"], capture_output=True, text=True, encoding="utf-8",
                           timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired):
        return None
    return [l.strip() for l in r.stdout.splitlines() if l.strip()] if r.returncode == 0 else None


def _add_refusal(words, tree):
    """Why git add <words> is refused, or None (CLAUDE.md "Git worktrees": decide the text, git add, then agent-tree.mjs
    continue; Anita 12-07). One form only: git add -- <file>..., from the worker's own tree while its rebase is stopped,
    each word written exactly as git names one of the tree's conflicted files, and resolving (os.path.realpath) to that
    existing file inside the tree. So no option, folder, absolute path, pathspec magic, glob or short name gets through."""
    usage = "git add runs only as git add -- <file>..., your own tree's conflicted files as git diff --name-only --diff-filter=U names them"
    if not (tree and rebase_stopped(tree)) or words[:1] != ["--"] or len(words) < 2:
        return usage
    root = os.path.realpath(twpaths.maps() / ".tw-trees" / tree)
    named = {p.lower(): p for p in conflicted(tree) or []}
    for w in words[1:]:
        real = os.path.realpath(os.path.join(root, named.get(w, "")))
        if w not in named or not os.path.isfile(real) or os.path.normcase(real) != os.path.normcase(
                os.path.join(root, *named[w].split("/"))):
            return f"{usage} ({w} is not one)"
    return _protected_refusal("git add", words[1:])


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


def _patch_refusal(path):
    """Why applying the patch file is refused, or None: it writes only what the worker's file tools may write, so nothing
    in the bookkeeping docs, .git, .claude or the folders linked into every tree (gemini_agent.PROTECTED)."""
    paths = _patch_paths(path)
    if not paths:
        return f"git apply: can't read a file in the patch {path}"
    return _protected_refusal("git apply: the patch", paths)


def _protected_refusal(what, paths):
    """Why `what` may not touch these repo paths, or None: none in the bookkeeping docs, .git, .claude or the folders
    linked into every tree (gemini_agent.PROTECTED), as the worker's file tools."""
    import gemini_agent   # loaded already wherever claude_refusal runs (tree_guard imports claude_agent)
    def touches(p):
        steps = [s for s in p.replace("\\", "/").lower().split("/") if s not in ("", ".")]
        p = "/".join(steps)
        return ".." in steps or any(p == q.lower() or p.startswith(q.lower() + "/") for q in gemini_agent.PROTECTED)
    bad = sorted(p for p in paths if touches(p))
    return f"{what} touches {', '.join(bad)}, which a worker doesn't write" if bad else None


# Words Claude Code may drop before it matches a rule (timeout 5 git apply ...): the hook checks each part with them too.
_WRAPPERS = r"^(((timeout|time|nice|nohup|stdbuf|env|command|exec|builtin)( -\S+| [0-9.]+[a-z]?)*|[a-z_][a-z0-9_]*=\S*) )+"


def _programs():
    """The programs worker-settings.json lets a Claude worker start (shell form): the first word of each Bash rule."""
    import claude_agent   # imports this module; loaded already wherever claude_refusal runs
    return {_shell_form(r[5:-1].split(":*")[0]).split(" ")[0] for r in claude_agent.worker_allow_rules() if r.startswith("Bash(")}


def _git_option_rules():
    """agy_session's refused git options (abbreviations, -O in a cluster) on the part as written; not its rule against
    an option before the verb, as Claude's git -C has its own check and deny rules."""
    import agy_session
    return [re.compile(r[len("command(regex:"):-1]) for r in agy_session.git_option_denies() if not r.startswith("command(regex:git +")]


def claude_refusal(cmd, deny, tree=None):
    """Why tree_guard.py --worker refuses a Claude worker's Bash command on `tree`, or None. The settings allow whole
    programs (claude_allow); this decides the rest, part by part as bash splits the command (_split, which also refuses
    redirects into files, substitutions and comments): a program the settings don't name (acceptEdits may approve rm, mv
    or cp itself), a part holding "..", a deny rule matching the part in its shell form, a refused script run
    (_RUN_REFUSED), a python, node, npm or npx form the worker doesn't run, a figure diff writing where figure_out does
    not take, or an option that writes a file or runs a program (_INSPECT_WRITES, the git options of agy_session).
    Git parts are otherwise left to the exact rules (a git grep may name tasks.py), except git -C and git apply
    (_git_refusal). Each part is checked as written and without leading _WRAPPERS."""
    parts, why = _split(cmd)
    if why:
        return f"refused: {why} in a worker command ({cmd})"
    rules = [_claude_rule_regex(_shell_form(r[5:-1])) for r in deny if r.startswith("Bash(") and not r.startswith("Bash(git")]
    figures, programs, git_options = _figure_refusals(tree), _programs(), _git_option_rules()
    for raw in parts:
        part = _shell_form(raw)
        bare = re.sub(_WRAPPERS, "", part)
        if bare.split(" ")[0] not in programs:
            return f"refused: {bare.split(' ')[0]} is not a program a worker runs ({part})"
        if bare.startswith("git ") and any(r.fullmatch(raw) for r in git_options):
            return f"refused: a git option that writes a file, runs a program or reads outside the tree ({raw})"
        if tree and re.search(r"(^|[ /])cores\.py (claim|release) ", bare) and tree not in raw.replace('"', "").replace("'", "").split():
            return f"refused: {CORES} takes your tree's name exactly as it is, {tree} ({raw})"
        for form in dict.fromkeys((part, bare)):
            why = _part_refusal(form, len(parts), tree, rules, figures)
            if why:
                return why
    return None


# npm and npx forms: the typecheck (no trace or build-info file) and vite-node on a tree script (not agent-tree or a bench).
_NPM_FORMS = re.compile(r"npm (run check( --prefix trainworld/app)?|--prefix trainworld/app run check)"
                        r"|npx (--prefix trainworld/app )?tsc --noemit( (?!--generatetrace|--tsbuildinfofile|--build|-b$)\S+)*"
                        r"|npx vite-node trainworld/(app|tools|checks)/[a-z0-9_./-]+\.(ts|mts|js|mjs)( .*)?")


def _part_refusal(part, n_parts, tree, rules, figures):
    if part.startswith("git "):
        why = _git_refusal(part, n_parts, tree)
        return f"refused: {why} ({part})" if why else None
    if re.search(r"\.{2,}(?=[/ ]|$)", part):   # a path step; a JS spread or a Rust range is not one (P3)
        return f"refused: '..' in a worker command ({part}); name the path from the tree root"
    if any(r.fullmatch(part) for r in rules) or _RUN_REFUSED.search(part):
        return f"refused for workers: {part}"
    if re.fullmatch(_PY_NO_SITE, part):
        return f"refused: python -S skips the write guard ({part})"
    why = (_python_refusal(part, tree) if re.match(_PY_RUN, part) else _node_refusal(part, tree) if re.match(_NODE_RUN, part)
           else None)
    if not why and re.match(r"np[mx] ", part) and (not _NPM_FORMS.fullmatch(part) or re.search(r"agent-tree|bench", part)):
        why = ("npm and npx run as npm run check [--prefix trainworld/app], npx [--prefix trainworld/app] tsc --noEmit, or "
               "npx vite-node trainworld/<app|tools|checks>/<file>.ts [args]")
    if not why and _INSPECT_WRITES.match(part):
        why = "an option that writes a file or runs a program"
    if not why and _RUFF_RUN.match(part) and not re.fullmatch(r"(\S+ (-i )?-m )?" + ruff_form(lower=True), part):
        why = "ruff runs only as ruff check [trainworld/<path> ...], no options"
    if why:
        return f"refused: {why} ({part})"
    if any(r.fullmatch(part) for r in figures):
        return (f"refused: a figure diff writes one file named trainworld/sim/target/figures-<name> or "
                f"{scratch_dir(tree) if tree else '(your scratch folder)'}/<name> ({part})")
    return None


def claude_ok(cmd, allow, deny, tree=None):
    """Approximates Claude Code's Bash rule match (_claude_rule_regex; a deny beats an allow) plus the
    tree_guard.py --worker hook."""
    def hits(rules):
        return any(r.startswith("Bash(") and _claude_rule_regex(r[5:-1]).fullmatch(cmd) for r in rules)
    return hits(allow) and not hits(deny) and not claude_refusal(cmd, deny, tree)


def agy_ok(cmd, allow, deny):
    def hits(rules):
        return any(r.startswith("command(regex:") and re.fullmatch(r[len("command(regex:"):-1], cmd) for r in rules)
    return hits(allow) and not hits(deny)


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
    v = verdict(sys.argv[1], sys.argv[3] if len(sys.argv) == 4 else None)
    print(", ".join(f"{k}: {'allowed' if ok else 'refused'}" for k, ok in v.items()))
    sys.exit(0 if all(v.values()) else 1)
