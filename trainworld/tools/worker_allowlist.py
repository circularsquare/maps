"""The commands an unattended code worker may run beyond git reads and the typecheck, one list for both runners:
gemini_agent.py renders it as agy regex rules, claude_agent.py as Claude Code permission rules, so the two can't drift
apart (test_worker_allowlist.py also checks that the brief never tells a worker to run a refused command).

    python trainworld/tools/worker_allowlist.py "<command>" [--tree <name>]    whether a Gemini and a Claude worker (on tree <name>) may run it

A worker runs scripts under trainworld/tools/ (its own new ones too) at the trust of the checks it already runs (Anita
12-06): asked, not enforced, since an allowed command runs whatever the tree holds. It writes files in its scratch folder,
and runs from it only a script directly in it with the venv's python (scratch_run: a read-only reproduction of a failing
build step on real data, her 12-07); node and vite-node run nothing there (screenshots come from checks/play.mjs). The orchestrator's own scripts, the scripts that write
packs, plans or outside the tree, tools/ops and tools/aws stay refused by name. These rules guard against a worker's
mistakes: names match in any case (Windows paths do), a Claude worker's command may hold no "..", and tree_guard.py
--worker checks Claude's deny rules again on the command as the shell runs it (claude_refusal). Pipeline scripts
download data, run world builds and write packs, the plan and borders.json, so a worker runs only pipeline/test_*.py and
the read-only forms in PIPELINE_READS. The NYC figure diff writes only where figure_out takes (Gemini: agy_figure_allow
and agy_deny; Claude: claude_refusal). Every Python command is accepted in each spelling workers use: python, py or the venv's python.exe by a
relative or absolute path, with or without -I, with / or \\ in the paths.
"""
import os
import re
import sys
from pathlib import Path

TW = Path(__file__).resolve().parent.parent
MAPS = Path(os.environ.get("TW_MAPS_ROOT") or TW.parent)   # as the runners set it
CHECKS = TW / "checks"
SCRATCH = MAPS / "artifacts" / "trainworld" / "scratch"
# agent-tree.mjs makes and lands trees; a worker runs only these two, on its own tree (CLAUDE.md "Git worktrees").
# Deny rules beat allow rules, so agent-tree is not denied by name: it is left out of the checks a worker may run, and
# the two own-tree commands are allowed one by one.
AGENT_TREE = "agent-tree.mjs"
TREE_SUBCOMMANDS = ("rebase", "continue")

# Scripts whose other forms reach outside the tree: agent_cargo.py cargo/warm-seed/--tree run any cargo command,
# refresh the shared seed or build another tree.
SCRIPT_SUBCOMMANDS = {"agent_cargo.py": ("test", "wasm", "check", "tested"), "changelog.py": ("add", "list", "reword")}
AGENT_CARGO_REFUSED = ("cargo", "warm-seed", "--tree")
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
PY_MODULES = ("unittest", "pytest", "ruff check", "py_compile")   # pytest is not in the venv yet; unittest runs the tests
FIXED = ("trainworld/board/linecounts.py --dry-run",)
# The board, inbox, agents, cores ledger and handoff are the orchestrator's; deploy, queue and cleanup scripts act outside the tree.
REFUSED_SCRIPTS = ("tasks.py", "handoff.py", "cores.py", "reports.py", "asks.py", "tell.py", "agent_tokens.py",
                   "run_history.py", "gemini_agent.py", "gemini_audit.py", "claude_agent.py", "claude_audit.py",
                   "claude_play.py", "chain.py", "rebuildq.py", "scratch_sweep.py", "deploy.py", "r2_purge.py",
                   "restart_serve.py", "serve.py", "brief.py", "verdict.py", "packzip.py", "keep_assets.py",
                   "snap_wasm.py", "setbuilt.py", "restore.py", "export.py")
REFUSED_DIRS = ("ops", "aws")
# The folders agent-tree.mjs links into every tree from the main one (its LINKS): a write there is a write for every tree,
# so the file tools may not write through them (gemini_agent.PROTECTED, tree_guard.py). The worker's scratch folder is
# written by its main-tree path, outside the tree.
JUNCTIONS = ("trainworld/data", "trainworld/app/node_modules", "artifacts/trainworld", "venv")
VENV_PY = "venv/Scripts/python.exe"


def _bash_path(p):
    """C:/x as Git Bash writes it: /c/x."""
    return "/" + p[0].lower() + p[2:] if len(p) > 1 and p[1] == ":" else p


def scratch_dir(tree):
    """The worker's folder for screenshots and other files it writes (scratch_run runs its .py files), outside its tree and outside the temp folder (which
    both runners deny): artifacts/trainworld/scratch/<tree>. The brief names it; prepare_run makes it."""
    return (SCRATCH / Path(tree).name).as_posix()


def py_spellings():
    """The interpreters as workers type them, forward slashes; claude_allow adds the backslash forms."""
    absolute = f"{MAPS.as_posix()}/{VENV_PY}"
    return ("python", "python3", "py", VENV_PY, "../../" + VENV_PY, absolute, f"'{absolute}'", _bash_path(absolute))


def venv_py_spellings():
    """The venv's python as workers type it, the only interpreter a scratch script runs on (the packages a repro needs)."""
    return tuple(s for s in py_spellings() if s.strip("'").endswith(VENV_PY))


def scratch_run_dirs(tree):
    """The worker's scratch folder as a script path starts, by its main-tree path: C:/... and /c/... (claude_allow and agy
    add the backslash form). Not through the tree's artifacts/ link, and never with no tree."""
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
    """rebase and continue on the worker's own tree, nothing after the name."""
    if not tree:
        return []
    return [r"command(regex:node trainworld%schecks%s%s (%s) %s)" % (sep, sep, _lit(AGENT_TREE), "|".join(TREE_SUBCOMMANDS), _lit(tree))]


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
        r"command(regex:%s trainworld%s(tools%s[a-z0-9_-]+|pipeline%stest_[a-z0-9_-]*)\.py( %s*)?)" % (py, sep, sep, sep, arg),
        r"command(regex:%s -m (%s)( %s*)?)" % (py, "|".join(map(_lit, PY_MODULES)), arg),
        r"command(regex:%s (%s))" % (py, fixed),
    ]


def agy_figure_allow(sep, tree):
    """save_net.py with an output figure_out takes; agent_cargo.py figures runs by the tools rule of agy_allow."""
    word = r"[^ \t;&|<>$`(){}\r\n\"']+"
    return [r"command(regex:%s %s %s %s)" % (_agy_py(sep), _path_lit(SAVE_NET, sep), word, figure_out(tree, sep))]


def agy_scratch_run(sep, tree, arg):
    """The venv's python on one .py file directly in the worker's scratch folder, any arguments."""
    if not tree:
        return []
    py = "(%s)( -I)?" % "|".join(sorted({_lit(s).replace("/", sep) for s in venv_py_spellings()}, key=len, reverse=True))
    dirs = "|".join(_path_lit(d, sep) for d in scratch_run_dirs(tree))
    return [r"command(regex:%s (%s)%s%s\.py( %s*)?)" % (py, dirs, sep, _NAME, arg)]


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
    return [r"command(regex:(.*[ /\\])?(%s).*)" % "|".join(map(_lit, REFUSED_SCRIPTS)),
            r"command(regex:.*agent_cargo\.py +%s(%s)\b.*)" % (_QUOTES, words),
            r"command(regex:%s)" % _figures_bad(blank, flags, figure_not_out(tree, sep, "/\\", blank))]


def claude_checks():
    return [f"Bash(node trainworld/checks/{n}:*)" for n in checks_scripts()]


def claude_tree_allow(tree):
    return [f"Bash(node trainworld/checks/{AGENT_TREE} {s} {tree})" for s in TREE_SUBCOMMANDS] if tree else []


def _claude_py():
    out = []
    for s in (s for s in py_spellings() if ".." not in s):   # claude_refusal refuses any ".."
        for form in dict.fromkeys((s, s.replace("/", "\\") if not s.startswith("/") else s)):
            out += [form, form + " -I"]
    return out


def _rule_path(p, sep):
    r"""A path pattern in a rule: Claude Code reads \* as a literal *, so a \ before a wildcard is written twice."""
    return p.replace("/", sep).replace("\\*", "\\\\*")


def claude_allow(tree=None):
    """Claude Code Bash rules and the scratch folder's Edit/Write. A trailing :* is any arguments only on a rule with no
    wildcard (_claude_rule_regex), so a wildcard path is written twice: bare, and with " *"."""
    out = []
    for sep in ("/", "\\"):
        forms = [_rule_path(f"trainworld/{p}", sep) + (f" {s}" if s else "") for p, v in _subcommands() for s in v]
        bodies = forms + [f + ":*" for f in forms]
        for script in ("trainworld/tools/*.py", "trainworld/pipeline/test_*.py"):
            bodies += [_rule_path(script, sep), _rule_path(script, sep) + " *"]
        bodies.append(_rule_path(SAVE_NET, sep) + ":*")
        bodies += [_rule_path(f, sep) for f in FIXED]
        for py in _claude_py():
            out += [f"Bash({py} {b})" for b in bodies]
    for py in _claude_py():
        out += [f"Bash({py} -m {m}:*)" for m in PY_MODULES]   # fixed module runners only; never -c or other -m modules
    for py in (p for p in _claude_py() if p.replace("\\", "/").removesuffix(" -I").strip("'").endswith(VENV_PY)):
        for d in scratch_run_dirs(tree):   # the * spans / and spaces: claude_refusal holds it to one file name
            for sep in ("/",) if d.startswith("/") else ("/", "\\"):
                body = _rule_path(d + "/*.py", sep)
                out += [f"Bash({py} {body})", f"Bash({py} {body} *)"]
    if tree:
        d = scratch_dir(tree)
        out += [f"Edit(/{_bash_path(d)}/**)", f"Write(/{_bash_path(d)}/**)"]   # //c/... is an absolute path in a rule
    return list(dict.fromkeys(out))


def claude_deny():
    # A name after / \\ or a space, so test_tasks.py and the like still run.
    out = [f"Bash({pre}{n}*)" for n in REFUSED_SCRIPTS for pre in ("*/", "*\\", "* ", "")]
    for d in REFUSED_DIRS:
        out += [f"Bash({_rule_path(f'*tools/{d}/*', sep)})" for sep in ("/", "\\")]
    out += [f"Bash(*agent_cargo.py {a}*)" for a in AGENT_CARGO_REFUSED]
    out.append(f"Bash(node --test*{AGENT_TREE}*)")   # the node --test allowance would otherwise run it
    # node runs nothing in a scratch folder, also by the two runners that take any file (python: scratch_run)
    out += [f"Bash({r} *artifacts/trainworld/scratch/*)" for r in ("*vite-node", "node --test")]
    return out


def prompt_lines(tree=None):
    """The Python commands in a worker prompt's list of what runs."""
    reads = ", ".join(f"{s} {v}".strip() for s, vs in PIPELINE_READS.items() for v in vs)
    out = [
        "python trainworld/tools/agent_cargo.py " + " | ".join(SCRIPT_SUBCOMMANDS["agent_cargo.py"])
        + "   (never raw cargo; test claims cores and writes tw-sim-tested; wasm only when app/ or game checks need it)",
        "python trainworld/tools/changelog.py " + " | ".join(SCRIPT_SUBCOMMANDS["changelog.py"]) + " ...",
        "python trainworld/tools/<script>.py ... and trainworld/pipeline/test_*.py ...; python -m "
        + " | ".join(PY_MODULES) + " ...",
        "python trainworld/pipeline/<script>.py, read-only forms only: " + reads,
        f"the NYC figure diff: python {SAVE_NET} <save> <out>, then python trainworld/tools/agent_cargo.py figures "
        "--zones nyc --save <out> --rounds 3 --lines <file>; <out>, --lines and --meta are one file named "
        "trainworld/sim/target/figures-<name>" + (f" or {scratch_dir(tree)}/<name>" if tree else ""),
        "  (not tools/ops, tools/aws or the orchestrator's " + ", ".join(REFUSED_SCRIPTS[:3]) + " and the like)",
    ]
    if tree:
        out.append(f"your scratch folder {scratch_dir(tree)} takes files you write (screenshots: play.mjs shot); "
                   f"{MAPS.as_posix()}/{VENV_PY} [-I] {scratch_dir(tree)}/<name>.py [args] runs a script you wrote "
                   "directly in it, for a read-only reproduction of a failing build step on real data (write only in "
                   "that folder)")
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


def _scratch_refusal(part, tree):
    """True when a Python command (shell form) runs a script in any scratch folder other than one file directly in the
    worker's own, by the venv's python."""
    run = r"(\S*/)?(python3?|py|python\.exe)( -i)? "
    if not re.match(run + r"\S*artifacts/trainworld/scratch/", part):
        return False
    py = "|".join(_lit(s.strip("'").lower()) for s in venv_py_spellings() if ".." not in s)
    dirs = "|".join(_lit(d.lower()) for d in scratch_run_dirs(tree))
    return not (dirs and re.fullmatch(r"(%s)( -i)? (%s)/%s\.py( .*)?" % (py, dirs, _NAME.lower()), part))


def claude_refusal(cmd, deny, tree=None):
    """Why tree_guard.py --worker refuses a Claude worker's Bash command on `tree`, or None: a part holding "..", a deny
    rule matching the part in its shell form, a scratch script other than scratch_run's, or a figure diff writing where
    figure_out does not take. Git parts are
    left to the exact rules (git -C is not git -c, and a git grep may name tasks.py)."""
    rules = [_claude_rule_regex(_shell_form(r[5:-1])) for r in deny if r.startswith("Bash(") and not r.startswith("Bash(git")]
    figures = _figure_refusals(tree)
    for part in re.split(r"&&|\|\||[;|\n]", _shell_form(cmd)):
        part = part.strip()
        if not part or part.startswith("git "):
            continue
        if ".." in part:
            return f"refused: '..' in a worker command ({part}); name the path from the tree root"
        if any(r.fullmatch(part) for r in rules):
            return f"refused for workers: {part}"
        if _scratch_refusal(part, tree):
            return (f"refused: a worker runs only its own script directly in its scratch folder, with the venv's python: "
                    f"{MAPS.as_posix()}/{VENV_PY} [-I] {scratch_dir(tree) if tree else '(your scratch folder)'}/<name>.py ({part})")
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
