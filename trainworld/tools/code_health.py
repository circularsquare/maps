#!/usr/bin/env python
"""Metrics for the code health review (docs/code-health.md, T-4653).

Prints, per area: file sizes, longest functions, churn without data files, fix commits and perfOff uses, so a
reviewer starts from the table instead of building it. Read-only: git and file reads, nothing is written.

    venv\Scripts\python.exe trainworld/tools/code_health.py                  all areas, last 14 days
    venv\Scripts\python.exe trainworld/tools/code_health.py --since 28       the last 28 days (or a date, 2026-11-14)
    venv\Scripts\python.exe trainworld/tools/code_health.py --area demand,workers --top 15
    venv\Scripts\python.exe trainworld/tools/code_health.py --json           the same numbers as JSON

Areas are the AREAS table below, first match wins; files that match none land in "other", so a new folder shows up
there instead of vanishing. Only code counts (CODE_EXT): data files, generated WASM glue and retired checks are
left out of sizes and churn alike. Function lengths come from line shapes, not a parser (Python uses ast): a
function starts at a declaration line and ends at the first closing brace at the same indent, which holds for
rustfmt and prettier layouts. A fix commit is one logged as change == "fix" in notes/landings.jsonl (prefix match), or
if not logged, whose subject matches FIX_WORDS, and that touches the area's code.
"""
import argparse
import ast
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict

CODE_EXT = (".ts", ".tsx", ".js", ".mjs", ".rs", ".py", ".css", ".ps1")
SKIP = ("trainworld/app/src/wasm/", "trainworld/app/public/", "trainworld/sim/target/",
        "trainworld/app/dist/", "trainworld/app/node_modules/")
SKIP_SUFFIX = (".d.ts", ".min.js")

# Area name -> path prefixes under trainworld/, first match wins. Hand-kept: the one place that says what an area is.
AREAS = [
    ("demand", ("sim/src/demand/", "app/src/workers/demand", "app/src/workers/clockDemand")),
    ("track", ("sim/src/track/", "sim/src/shared/", "sim/src/bin/", "sim/src/clock.rs", "sim/src/heap.rs", "sim/src/lib.rs")),
    ("drawing", ("app/src/map/", "app/src/diagram/", "app/src/ferry/", "sim/src/diagram.rs")),
    ("workers", ("app/src/workers/", "app/src/game/")),
    ("ui", ("app/src/",)),
    ("pipeline", ("pipeline/",)),
    ("checks", ("checks/",)),
    ("tools", ("tools/", "board/")),
]
FIX_WORDS = re.compile(r"\b(fix|fixes|fixed|bug|bugs|regression|revert|reverted)\b", re.I)
FLAG_FILE = "trainworld/app/src/perfFlags.ts"
BIG_FN = 100  # a function this long (lines) counts in the "long functions" column

NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def git(root, *args):
    r = subprocess.run(("git", "-c", "core.quotepath=off") + args, cwd=root, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, creationflags=NO_WIN)
    if r.returncode:
        sys.exit("git %s failed: %s" % (" ".join(args), r.stderr.decode("utf-8", "replace")[:300]))
    return r.stdout.decode("utf-8", "replace")


def area_of(path):
    rel = path[len("trainworld/"):]
    for name, prefixes in AREAS:
        if rel.startswith(prefixes):
            return name
    return "other"


def is_code(path):
    return (path.startswith("trainworld/") and path.endswith(CODE_EXT) and not path.endswith(SKIP_SUFFIX)
            and not path.startswith(SKIP))


# ---- functions -------------------------------------------------------------------------------------------------

TS_FUNC = re.compile(r"^(\s*)(?:export\s+)?(?:default\s+)?(?:async\s+)?function\*?\s*(\w+)")
TS_CONST = re.compile(r"^(\s*)(?:export\s+)?(?:const|let|var)\s+(\w+)\s*(?::[^=]*)?=\s*(?:async\s+)?(?:function\b|\(|<[^>]*>\s*\(|\w+\s*=>)")
TS_METHOD = re.compile(r"^(\s+)(?:(?:public|private|protected|static|async|override|abstract|get|set)\s+)*\*?\s*(#?\w+)\s*(?:<[^>(]*>)?\(")
TS_CLASS = re.compile(r"^(\s*)(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+(\w+)")
RS_FN = re.compile(r"^(\s*)(?:pub(?:\([^)]*\))?\s+)?(?:default\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?(?:extern\s+\"[^\"]*\"\s+)?fn\s+(\w+)")
RS_IMPL = re.compile(r"^(\s*)(?:unsafe\s+)?impl\b(.*)")
NOT_METHOD = {"if", "for", "while", "switch", "catch", "return", "function", "await", "super", "with", "else", "do", "typeof", "new", "throw"}


def indent(line):
    return len(line) - len(line.lstrip())


def body_end(lines, i, k):
    """Index of the closing line of the block whose signature starts at lines[i] (indent k), or None."""
    n = len(lines)
    j = i
    first = lines[i].rstrip()
    if first.endswith(";") or ("=>" in first and not first.endswith(("(", ",", "=>", "{"))):
        return None
    if not first.endswith("{"):
        j = None
        for t in range(i + 1, min(n, i + 80)):
            s = lines[t].rstrip()
            if not s.strip():
                continue
            if indent(s) > k:
                continue
            if s.endswith("{"):
                j = t
            elif s.lstrip().startswith("where"):
                continue
            break
        if j is None:
            return None
    for t in range(j + 1, n):
        s = lines[t].rstrip()
        if s.startswith(" " * k + "}") and indent(s) == k and not s.endswith("{"):
            return t
        if s.strip() and indent(s) < k:
            return None
    return None


def scan_braces(path, text):
    """[(kind, name, first line, length)] for a TS, JS or Rust file."""
    lines = text.split("\n")
    rust = path.endswith(".rs")
    out = []
    for i, line in enumerate(lines):
        s = line.rstrip()
        if not s or s.lstrip().startswith(("//", "*", "/*")):
            continue
        kind = name = None
        if rust:
            m = RS_FN.match(s)
            if m:
                kind, name = "fn", m.group(2)
            else:
                m = RS_IMPL.match(s)
                if m and (s.endswith("{") or s.endswith("where")):
                    kind, name = "class", m.group(2).strip().rstrip("{").strip()[:60]
        else:
            m = TS_CLASS.match(s)
            if m:
                kind, name = "class", m.group(2)
            else:
                m = TS_FUNC.match(s) or TS_CONST.match(s)
                if m:
                    kind, name = "fn", m.group(2)
                else:
                    m = TS_METHOD.match(s)
                    if m and m.group(2) not in NOT_METHOD and "=>" not in s:
                        tail = s[m.end() - 1:]
                        if s.endswith("(") or re.search(r"\)\s*(?::[^{;]*)?\{$", tail):
                            kind, name = "fn", m.group(2)
        if not kind:
            continue
        k = indent(s)
        e = body_end(lines, i, k)
        if e is not None:
            out.append((kind, name, i + 1, e - i + 1))
    return out


def scan_python(text):
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    out = []

    def walk(node, prefix):
        for c in ast.iter_child_nodes(node):
            if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.append(("fn", prefix + c.name, c.lineno, (c.end_lineno or c.lineno) - c.lineno + 1))
                walk(c, prefix + c.name + ".")
            elif isinstance(c, ast.ClassDef):
                out.append(("class", prefix + c.name, c.lineno, (c.end_lineno or c.lineno) - c.lineno + 1))
                walk(c, prefix + c.name + ".")
            else:
                walk(c, prefix)

    walk(tree, "")
    return out


def read_landings(root):
    """{lowercase commit hash: change} from the main checkout's notes/landings.jsonl (empty if absent)."""
    common = git(root, "rev-parse", "--git-common-dir").strip()
    main = os.path.dirname(os.path.abspath(os.path.join(root, common)))
    path = os.path.join(main, "trainworld", "notes", "landings.jsonl")
    out = {}
    try:
        with open(path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError as e:
                    print("code_health: skipping bad JSON in %s:%d: %s" % (path, lineno, e), file=sys.stderr)
                    continue
                commit = row.get("commit")
                if isinstance(commit, str) and commit:
                    out[commit.lower()] = row.get("change")
    except FileNotFoundError:
        pass
    return out


def is_fix_commit(commit_hash, subject, landings):
    """True if logged as change == 'fix' (prefix match either way), else if subject matches FIX_WORDS."""
    h = commit_hash.lower()
    if h:
        if h in landings:
            return landings[h] == "fix"
        for k, change in landings.items():
            if k.startswith(h) or h.startswith(k):
                return change == "fix"
    return bool(FIX_WORDS.search(subject))


# ---- perfOff ---------------------------------------------------------------------------------------------------

def declared_flags(root):
    p = os.path.join(root, FLAG_FILE)
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        t = f.read()
    m = re.search(r"export const perfOff = \(part: (.*?)\)\s*(?::|=>)", t, re.S)
    return re.findall(r'"(\w+)"', m.group(1)) if m else []


PERF_CALL = re.compile(r"""\bperfOff\(\s*["'](\w+)["']""")


# ---- main ------------------------------------------------------------------------------------------------------

def collect(root, since, top):
    files = [f for f in git(root, "ls-files", "-z", "trainworld").split("\0") if f and is_code(f)]
    files = [f for f in files if os.path.exists(os.path.join(root, f))]
    areas = defaultdict(lambda: {"files": {}, "functions": [], "classes": [], "perf_sites": Counter(), "perf_names": set()})
    texts = {}
    for f in files:
        with open(os.path.join(root, f), encoding="utf-8", errors="replace") as fh:
            t = fh.read()
        texts[f] = t
        a = areas[area_of(f)]
        a["files"][f] = {"lines": t.count("\n") + (0 if t.endswith("\n") or not t else 1), "commits": 0, "added": 0,
                         "deleted": 0, "fixes": 0}
        if f.endswith(".py"):
            found = scan_python(t)
        elif f.endswith((".ts", ".tsx", ".js", ".mjs", ".rs")):
            found = scan_braces(f, t)
        else:
            found = []
        for kind, name, line, length in found:
            (a["functions"] if kind == "fn" else a["classes"]).append({"file": f, "name": name, "line": line, "length": length})
        if f.endswith((".ts", ".tsx", ".js", ".mjs")) and "/app/src/" in "/" + f:
            for nm in PERF_CALL.findall(t):
                a["perf_sites"][nm] += 1
                a["perf_names"].add(nm)

    # churn, from numstat of the window; a commit counts for an area when it touches that area's code
    landings = read_landings(root)
    log = git(root, "log", "--since=" + since, "--no-renames", "--numstat", "--format=@%H\x1f%h\x1f%ad\x1f%s", "--date=short", "--", "trainworld")
    commits = []
    cur = None
    for line in log.split("\n"):
        if line.startswith("@"):
            full, h, d, s = line[1:].split("\x1f", 3)
            cur = {"hash": h, "date": d, "subject": s, "fix": is_fix_commit(full, s, landings), "files": []}
            commits.append(cur)
        elif line.strip() and cur is not None:
            p = line.split("\t")
            if len(p) == 3 and is_code(p[2]):
                add = int(p[0]) if p[0].isdigit() else 0
                dele = int(p[1]) if p[1].isdigit() else 0
                cur["files"].append((p[2], add, dele))
    churn = defaultdict(lambda: {"commits": 0, "added": 0, "deleted": 0, "fix_commits": 0, "recent_fixes": []})
    for c in commits:
        seen = set()
        for f, add, dele in c["files"]:
            name = area_of(f)
            ch = churn[name]
            ch["added"] += add
            ch["deleted"] += dele
            if name not in seen:
                seen.add(name)
                ch["commits"] += 1
                if c["fix"]:
                    ch["fix_commits"] += 1
                    ch["recent_fixes"].append("%s %s %s" % (c["hash"], c["date"], c["subject"][:110]))
            info = areas[name]["files"].get(f)
            if info is not None:
                info["added"] += add
                info["deleted"] += dele
                info["commits"] += 1
                info["fixes"] += 1 if c["fix"] else 0

    # perfOff: the declared switches against their uses in the app, and the live checks and tools that name them
    declared = declared_flags(root)
    uses = defaultdict(lambda: {"sites": 0, "areas": set(), "checks": set()})
    for name, a in areas.items():
        for nm, n in a["perf_sites"].items():
            uses[nm]["sites"] += n
            uses[nm]["areas"].add(name)
    pool = [f for f in texts if f.startswith(("trainworld/checks/", "trainworld/tools/")) and f.endswith((".mjs", ".js", ".py"))]
    wanted = set(declared) | set(uses)
    for f in pool:
        for line in texts[f].split("\n"):
            if "perfOff" in line:
                for w in set(re.findall(r"\w+", line)) & wanted:
                    uses[w]["checks"].add(os.path.basename(f))
    flags = []
    for nm in sorted(wanted):
        u = uses[nm]
        flags.append({"name": nm, "declared": nm in declared, "sites": u["sites"], "areas": sorted(u["areas"]),
                      "checks": sorted(u["checks"])})

    result = {"head": git(root, "rev-parse", "--short", "HEAD").strip(), "since": since, "commits_in_window": len(commits),
              "areas": {}, "perfoff": flags}
    names = [n for n, _ in AREAS] + ["other"]
    for name in names:
        a = areas.get(name)
        if a is None:
            continue
        fl = a["files"]
        funcs = sorted(a["functions"], key=lambda x: -x["length"])
        ch = churn.get(name, {"commits": 0, "added": 0, "deleted": 0, "fix_commits": 0, "recent_fixes": []})
        rows = [dict(file=f[len("trainworld/"):], **v) for f, v in fl.items()]
        result["areas"][name] = {
            "files": len(fl),
            "lines": sum(v["lines"] for v in fl.values()),
            "long_functions": sum(1 for x in funcs if x["length"] >= BIG_FN),
            "commits": ch["commits"], "added": ch["added"], "deleted": ch["deleted"], "fix_commits": ch["fix_commits"],
            "perfoff_sites": sum(a["perf_sites"].values()), "perfoff_names": len(a["perf_names"]),
            "biggest_files": sorted(rows, key=lambda r: -r["lines"])[:top],
            "hottest_files": [r for r in sorted(rows, key=lambda r: (-r["commits"], -(r["added"] + r["deleted"]))) if r["commits"]][:top],
            "longest_functions": [dict(x, file=x["file"][len("trainworld/"):]) for x in funcs[:top]],
            "biggest_classes": [dict(x, file=x["file"][len("trainworld/"):]) for x in sorted(a["classes"], key=lambda x: -x["length"])[:min(top, 5)]],
            "recent_fixes": ch["recent_fixes"][:top],
        }
    return result


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return out


def render(res, only, since_label):
    o = ["# Code health metrics", "",
         "HEAD %s, window: %s (%d commits touch trainworld). Code files only: no data, generated WASM glue or retired checks. "
         "Function lengths are read from line shapes (Python by ast), so treat them as close, not exact." % (res["head"], since_label, res["commits_in_window"]), "",
         "## Areas", ""]
    rows = []
    for name, a in res["areas"].items():
        rows.append((name, a["files"], "{:,}".format(a["lines"]), a["long_functions"], a["commits"],
                     "+{:,}/-{:,}".format(a["added"], a["deleted"]), a["fix_commits"],
                     "%d (%d names)" % (a["perfoff_sites"], a["perfoff_names"])))
    o += table(["area", "files", "lines", "fns >=%d" % BIG_FN, "commits", "churn", "fix commits", "perfOff uses"], rows)
    o += ["", "Area paths (AREAS in tools/code_health.py): " + "; ".join("%s = %s" % (n, ", ".join(p)) for n, p in AREAS), ""]
    for name, a in res["areas"].items():
        if only and name not in only:
            continue
        o += ["## %s" % name, "",
              "%d files, %s lines; %d commits (+%s/-%s), %d fix commits; %d functions of %d+ lines." % (
                  a["files"], "{:,}".format(a["lines"]), a["commits"], "{:,}".format(a["added"]), "{:,}".format(a["deleted"]),
                  a["fix_commits"], a["long_functions"], BIG_FN), "", "### Biggest files", ""]
        o += table(["file", "lines", "commits", "churn", "fix commits"],
                   [(r["file"], "{:,}".format(r["lines"]), r["commits"], "+%d/-%d" % (r["added"], r["deleted"]), r["fixes"]) for r in a["biggest_files"]])
        o += ["", "### Most changed files", ""]
        o += table(["file", "commits", "churn", "fix commits", "lines"],
                   [(r["file"], r["commits"], "+%d/-%d" % (r["added"], r["deleted"]), r["fixes"], "{:,}".format(r["lines"])) for r in a["hottest_files"]]) if a["hottest_files"] else ["none in the window"]
        o += ["", "### Longest functions", ""]
        o += table(["function", "file:line", "lines"], [(x["name"], "%s:%d" % (x["file"], x["line"]), x["length"]) for x in a["longest_functions"]]) if a["longest_functions"] else ["none found"]
        if a["biggest_classes"]:
            o += ["", "### Biggest classes and impl blocks", ""]
            o += table(["name", "file:line", "lines"], [(x["name"], "%s:%d" % (x["file"], x["line"]), x["length"]) for x in a["biggest_classes"]])
        if a["recent_fixes"]:
            o += ["", "### Recent fix commits", ""] + ["- " + s for s in a["recent_fixes"]]
        o.append("")
    flags = res["perfoff"]
    if flags and (not only or "perfoff" in only):
        unused = [f["name"] for f in flags if f["declared"] and not f["sites"]]
        unchecked = [f["name"] for f in flags if f["declared"] and f["sites"] and not f["checks"]]
        o += ["## perfOff switches", "",
              "%d declared in perfFlags.ts. No use in the app: %s. Used in the app but named by no live check or tool: %d (%s)." % (
                  sum(1 for f in flags if f["declared"]), ", ".join(unused) or "none", len(unchecked), ", ".join(unchecked) or "none"), ""]
        o += table(["switch", "uses", "areas", "named by"], [(f["name"] + ("" if f["declared"] else " (not declared)"), f["sites"], ", ".join(f["areas"]) or "-",
                                                                 ", ".join(f["checks"][:3]) + (" +%d" % (len(f["checks"]) - 3) if len(f["checks"]) > 3 else "") or "-") for f in flags])
    return "\n".join(o) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--since", default="14", help="days back (a number) or a date; default 14")
    ap.add_argument("--area", default="", help="comma list: only these areas get a section; the summary stays, and the perfOff table needs \"perfoff\" in the list")
    ap.add_argument("--top", type=int, default=10, help="rows per table")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    root = git(os.getcwd(), "rev-parse", "--show-toplevel").strip()
    since = "%s.days.ago" % args.since if args.since.isdigit() else args.since
    only = set(x for x in args.area.split(",") if x)
    bad = only - set(n for n, _ in AREAS) - {"other", "perfoff"}
    if bad:
        sys.exit("unknown area %s; areas: %s, other, perfoff" % (", ".join(sorted(bad)), ", ".join(n for n, _ in AREAS)))
    res = collect(root, since, args.top)
    if args.json:
        print(json.dumps(res, indent=1))
    else:
        label = "last %s days" % args.since if args.since.isdigit() else "since %s" % args.since
        sys.stdout.write(render(res, only, label))


if __name__ == "__main__":
    main()
