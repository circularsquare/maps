"""The one rule for `git rm` in a worker tree (T-5503, Anita 12-05); tree_guard.py (Claude hook), claude_agent.py and
gemini_agent.py (agy allow and deny rules) all take it from here.

Invariant: a worker may run exactly `git rm [--] <path>...` where every path is a plain relative file path under
trainworld/ (no wildcard, no `..`, no option such as -r, -f or --cached) that is not shared or protected: the junctioned
data/, artifacts/, app/node_modules and .tw-trees, the bookkeeping docs the main tree owns, .claude and .git. Anything else
(chaining, quoting, redirection, other flags) is refused, so one command can delete only the files it names.
"""
import fnmatch
import re

ALLOWED_ROOT = "trainworld"
SEGMENT = r"[A-Za-z0-9_@+][A-Za-z0-9_.@+-]*"      # no leading dot (.git, .claude), no wildcard, quote or space
PATH = r"%s(?:/%s)+" % (ALLOWED_ROOT, SEGMENT)
SHELL_META = re.compile(r"[;&|<>$`(){}\"'\\*?\[\]!~\r\n]")
# Shared via a junction (a delete there reaches the main tree), or edited in the main tree only.
PROTECTED_PREFIXES = ("trainworld/data", "trainworld/artifacts", "trainworld/app/node_modules", "trainworld/.tw-trees",
                      "trainworld/notes/handoff.md", "trainworld/notes/asks.json", "trainworld/notes/asks-log.jsonl",
                      "trainworld/changelog/next.json")
PROTECTED_NAMES = ("TODO.md", "TASKS.md", "DECISIONS.md", "ARCHIVE*.md", "LINES.md", "GOALS.md", "CLAUDE.md", "GEMINI.md", "SPEC.md")
PROTECTED_DIRS = (".claude", ".git", ".tw-trees", "node_modules", "artifacts")


def why_refused(path):
    """None when `path` may be removed, else why not."""
    if not re.fullmatch(PATH, path):
        return "%s is not a plain relative path under trainworld/ (no .., wildcard, quote or leading dot)" % path
    low = path.lower()
    segs = low.split("/")
    for p in PROTECTED_PREFIXES:
        if low == p.lower() or low.startswith(p.lower() + "/"):
            return "%s is shared or protected (%s)" % (path, p)
    if any(s in PROTECTED_DIRS for s in segs[:-1]):
        return "%s is inside a shared or protected folder" % path
    if any(fnmatch.fnmatchcase(segs[-1], n.lower()) for n in PROTECTED_NAMES):
        return "%s is a bookkeeping doc edited in the main tree only" % path
    return None


GIT_RM_RE = re.compile(r'''(?:^|[;&|(\n])\s*git(?:\s+-\S+(?:\s+(?!rm\b)(?:"[^"]*"|'[^']*'|[^\s;&|()]+))?)*\s+rm\b''')


def verdict(command):
    """None when `command` is not a git rm or is an allowed one, else the refusal text. Whole-command check: a git rm
    chained with anything, or with an option, is refused."""
    cmd = (command or "").strip()
    if not GIT_RM_RE.search(cmd):
        return None
    if SHELL_META.search(cmd):
        return "git rm: no chaining, quoting, wildcards or redirection; name each file as a plain trainworld/... path"
    words = cmd.split()
    if words[:2] != ["git", "rm"]:
        return "git rm: only the plain form `git rm [--] <path>...` is allowed"
    args = words[2:]
    if args[:1] == ["--"]:
        args = args[1:]
    if not args:
        return "git rm: name at least one file"
    for a in args:
        if a.startswith("-"):
            return "git rm: no options (-r, -f, --cached, ...); only an initial -- is allowed"
        msg = why_refused(a)
        if msg:
            return "git rm: " + msg
    return None


def agy_allow_rule():
    return r"command(regex:git rm( --)?( %s)+)" % PATH


def agy_deny_rules():
    """Deny beats allow, so the allow regex needs only the path shape; these add the protected paths (a substring match
    is the safe side: it also refuses a longer name that merely contains one)."""
    # (?i): Windows paths ignore case, as why_refused does.
    rules = [r"command(regex:(?i)git rm .*\.\..*)"]
    for p in PROTECTED_PREFIXES:
        rules.append(r"command(regex:(?i)git rm .*%s.*)" % re.escape(p))
    for n in PROTECTED_NAMES:
        rules.append(r"command(regex:(?i)git rm .*%s( .*)?)" % re.escape(n).replace(r"\*", r"[^ ]*"))
    for d in PROTECTED_DIRS:
        rules.append(r"command(regex:(?i)git rm .*/%s/.*)" % re.escape(d))
    return rules
