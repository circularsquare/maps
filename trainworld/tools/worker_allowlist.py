"""The Python commands an unattended code worker may run, one list for both runners: gemini_agent.py renders it as agy
regex rules, claude_agent.py as Claude Code permission rules, so the two can't drift apart (test_worker_allowlist.py
also checks that the brief never tells a worker to run a refused command).

    python trainworld/tools/worker_allowlist.py "<command>"     whether a Gemini and a Claude worker may run it

A worker runs scripts under trainworld/tools/ (its own new ones too) at the trust of the checks it already runs (Anita
12-06): asked, not enforced, since an allowed command runs whatever the tree holds. The orchestrator's own scripts,
tools/ops and tools/aws stay refused by name. Pipeline scripts other than its tests download data or run world builds,
so a worker runs only pipeline/test_*.py.
"""
import re
import sys

# Scripts whose other forms reach outside the tree: agent_cargo.py cargo/figures/warm-seed/--tree run any cargo command,
# read master's json, refresh the shared seed or build another tree.
SCRIPT_SUBCOMMANDS = {"agent_cargo.py": ("test", "wasm", "check", "tested"), "changelog.py": ("add", "list", "reword")}
AGENT_CARGO_REFUSED = ("cargo", "figures", "warm-seed", "--tree")
PY_MODULES = ("unittest", "ruff check", "py_compile")
FIXED = ("trainworld/board/linecounts.py --dry-run",)
# The board, inbox, agents, cores ledger and handoff are the orchestrator's; deploy, queue and cleanup scripts act outside the tree.
REFUSED_SCRIPTS = ("tasks.py", "handoff.py", "cores.py", "reports.py", "asks.py", "tell.py", "agent_tokens.py",
                   "run_history.py", "gemini_agent.py", "gemini_audit.py", "claude_agent.py", "claude_audit.py",
                   "claude_play.py", "chain.py", "rebuildq.py", "scratch_sweep.py", "deploy.py", "r2_purge.py",
                   "restart_serve.py", "serve.py")
REFUSED_DIRS = ("ops", "aws")


def _lit(s):
    """re.escape for agy's regex engine too, which may refuse an escaped space."""
    return re.sub(r"([.\\+*?^$()\[\]{}|])", r"\\\1", s)


def agy_allow(sep, safe, arg):
    py = r"(python|py|venv%sScripts%spython(\.exe)?)" % (sep, sep)
    subs = "|".join(r"%s (%s)" % (_lit(s), "|".join(map(_lit, v))) for s, v in SCRIPT_SUBCOMMANDS.items())
    fixed = "|".join(_lit(f).replace("/", sep) for f in FIXED)
    return [
        r"command(regex:%s trainworld%stools%s(%s)( %s*)?)" % (py, sep, sep, subs, safe),
        r"command(regex:%s trainworld%s(tools%s[\w-]+|pipeline%stest_[\w-]*)\.py( %s*)?)" % (py, sep, sep, sep, arg),
        r"command(regex:%s -m (%s)( %s*)?)" % (py, "|".join(map(_lit, PY_MODULES)), arg),
        r"command(regex:%s (%s))" % (py, fixed),
    ]


def agy_deny():
    """tools/ops and tools/aws are in agy_session.backstop_rules already."""
    return [r"command(regex:(.*[ /\\])?(%s).*)" % "|".join(map(_lit, REFUSED_SCRIPTS)),
            r"command(regex:.*agent_cargo\.py +(%s)\b.*)" % "|".join(map(_lit, AGENT_CARGO_REFUSED))]


def claude_allow(py_prefixes):
    out = []
    for py in py_prefixes:
        for script, subs in SCRIPT_SUBCOMMANDS.items():
            for sub in subs:
                out += [f"Bash({py} trainworld/tools/{script} {sub})", f"Bash({py} trainworld/tools/{script} {sub}:*)"]
        out += [f"Bash({py} -m {m}:*)" for m in PY_MODULES]   # fixed module runners only; never -c or other -m modules
        out += [f"Bash({py} trainworld/tools/*.py:*)", f"Bash({py} trainworld/pipeline/test_*.py:*)"]
        out += [f"Bash({py} {f})" for f in FIXED]
    return out


def claude_deny():
    # A name after / \ or a space, so test_tasks.py and the like still run.
    out = [f"Bash({pre}{n}*)" for n in REFUSED_SCRIPTS for pre in ("*/", "*\\", "* ", "")]
    for d in REFUSED_DIRS:
        out += [f"Bash(*tools/{d}/*)", f"Bash(*tools\\{d}\\*)"]
    out += [f"Bash(*agent_cargo.py {a}*)" for a in AGENT_CARGO_REFUSED]
    return out


def prompt_lines():
    """The Python commands in a worker prompt's list of what runs."""
    return [
        "python trainworld/tools/agent_cargo.py " + " | ".join(SCRIPT_SUBCOMMANDS["agent_cargo.py"])
        + "   (never raw cargo; test claims cores and writes tw-sim-tested; wasm only when app/ or game checks need it)",
        "python trainworld/tools/changelog.py " + " | ".join(SCRIPT_SUBCOMMANDS["changelog.py"]) + " ...",
        "python trainworld/tools/<script>.py ... and trainworld/pipeline/test_*.py ...; python -m "
        + " | ".join(PY_MODULES) + " ...",
        "  (not tools/ops, tools/aws or the orchestrator's " + ", ".join(REFUSED_SCRIPTS[:3]) + " and the like)",
    ]


def _claude_rule_regex(body):
    tail = r"( .*)?" if body.endswith(":*") else ""
    body = body[:-2] if tail else body
    return re.compile(".*".join(map(re.escape, body.split("*"))) + tail, re.S)


def claude_ok(cmd, allow, deny):
    """Approximates Claude Code's Bash rule match: * is any text, a trailing :* any arguments; a deny beats an allow."""
    def hits(rules):
        return any(r.startswith("Bash(") and _claude_rule_regex(r[5:-1]).fullmatch(cmd) for r in rules)
    return hits(allow) and not hits(deny)


def agy_ok(cmd, allow, deny):
    def hits(rules):
        return any(r.startswith("command(regex:") and re.fullmatch(r[len("command(regex:"):-1], cmd) for r in rules)
    return hits(allow) and not hits(deny)


def verdict(cmd):
    """{"gemini": bool, "claude": bool} for one command, by the rules each runner writes for its workers."""
    import claude_agent
    import gemini_agent
    g = gemini_agent.settings()["permissions"]
    c = claude_agent.worker_settings()["permissions"]
    return {"gemini": agy_ok(cmd, g["allow"], g["deny"]), "claude": claude_ok(cmd, c["allow"], c["deny"])}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    v = verdict(sys.argv[1])
    print(", ".join(f"{k}: {'allowed' if ok else 'refused'}" for k, ok in v.items()))
    sys.exit(0 if all(v.values()) else 1)
