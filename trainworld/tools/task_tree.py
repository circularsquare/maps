"""Draws the open tasks' dependency trees as an SVG and a 2x PNG.

    venv\\Scripts\\python.exe trainworld/tools/task_tree.py [--scope active|all] [--out artifacts/trainworld/review/task-trees.png]

active: every {after:T-...} tree, plus P1/P2, running and Up next tasks. all: every open task.
Reads the main tree's TASKS.md, LINES.md and notes/board-live.json, from an agent worktree too; the SVG is written
beside the PNG. An arrow A -> B means B waits for A.
"""
import argparse
import datetime as dt
import re
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import ImageFont

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "board")]
import build  # noqa: E402
import tasks as tasktool  # noqa: E402
import twpaths  # noqa: E402

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

COLS, CARD_W, GAP_X, GAP_Y = 7, 246, 60, 16
PAD, PANEL_PAD, BAND_GAP = 56, 16, 40
WIDTH = 2 * PAD + COLS * CARD_W + (COLS - 1) * GAP_X
TEXT_W = CARD_W - 28
FONT = "'Segoe UI', Arial, sans-serif"
INK, MUTED, RULE, EDGE = "#0f172a", "#475569", "#cbd5e1", "#64748b"

# status -> (legend label, accent, card fill)
STATUS = {
    "progress": ("Running", "#15803d", "#e9f7ee"),
    "upnext": ("Up next", "#1d4ed8", "#e9f0fe"),
    "ready": ("Ready", "#475569", "#ffffff"),
    "after": ("Blocked", "#a35200", "#fff5e4"),
    "you": ("Waits on Anita", "#a21c64", "#fdecf5"),
}
STATUS_RANK = {k: i for i, k in enumerate(("progress", "upnext", "you", "ready", "after"))}

# Sections go by LINES.md area and line, never by task id, so they stay right as tasks come and go.
SECTIONS = [
    ("track", "Track and stations"),
    ("speed", "Edit speed, solve speed, memory and benchmarks"),
    ("demand", "Borders, demand and world data"),
    ("other", "Other priority work"),
    ("trees", "Other dependency trees"),
    ("you", "Waiting on Anita"),
    ("later", "Standalone later work (P3 and P4)"),
]


def section_of(t, line):
    if t["line"] == "checks" or line.get("area") == "performance":
        return "speed"
    return {"track": "track", "demand": "demand"}.get(line.get("area"), "other")


FONTS = {}


def width(text, size, bold=False):
    key = (size, bold)
    if key not in FONTS:
        FONTS[key] = ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size * 4)
    return FONTS[key].getlength(text) / 4


def wrap(text, size, room, bold=False):
    out, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if width(trial, size, bold) <= room:
            cur = trial
            continue
        if cur:
            out.append(cur)
        cur = word
        while width(cur, size, bold) > room:    # a path or other word longer than the card
            n = len(cur) - 1
            while n > 1 and width(cur[:n], size, bold) > room:
                n -= 1
            slash = cur.rfind("/", 0, n) + 1
            n = slash or n
            out.append(cur[:n])
            cur = cur[n:]
    return out + [cur] if cur else out


def wrap_items(items, size, room):
    """Items joined by dots, broken between items only."""
    out = []
    for s in items:
        joined = f"{out[-1]}   ·   {s}" if out else s
        if out and width(joined, size) <= room:
            out[-1] = joined
        else:
            out += wrap(s, size, room)
    return out


def text(x, y, s, size=13, fill=INK, bold=False, anchor=None):
    extra = (' font-weight="700"' if bold else "") + (f' text-anchor="{anchor}"' if anchor else "")
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}"{extra}>{escape(s)}</text>'


def rect(x, y, w, h, r, fill, stroke="none", sw=1, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}"{d}/>')


def load(root):
    """(tasks by id, lines by slug, board dict) from the trainworld folder root."""
    paths = tasktool.Root(str(root))
    lines = {ln["slug"]: ln for ln in build.parse_lines(Path(paths.lines).read_text(encoding="utf-8"))[0]}
    live = paths.board()
    busy = {}
    for a in live.get("agents") or []:
        for tid in re.findall(r"T-\d+", str(a.get("task", ""))):
            busy[tid] = a.get("name")
    queue = live["upnext"] = tasktool.chain_first(live.get("upnext") or [], tasktool.open_heads(paths))
    found = {}
    for t in build.parse_tasks(Path(paths.tasks).read_text(encoding="utf-8")):
        t["line"] = t["lines"][0] if t["lines"] else ""
        # this drawing shows a taken task as running: it doesn't read which runs have stopped
        t["status"] = build.task_status(t, {*busy, t["id"]} if t["taking"] else busy)
        t["agent"] = busy.get(t["id"]) or t["taker"]
        t["queue"] = queue.index(t["id"]) + 1 if t["id"] in queue else None
        if t["status"] == "ready" and t["queue"]:
            t["status"] = "upnext"
        found[t["id"]] = t
    for t in found.values():
        t["preds"], t["milestones"] = [], []
        for tag in t["after"]:
            for item in tasktool.after_items(tag):
                ids = [i for i in re.findall(r"T-\d+", item) if i in found and i != t["id"]]
                t["preds"] += ids
                if not (ids and tasktool.PURE_ID.match(item)):
                    t["milestones"].append(item)
    return found, lines, live


def components(found):
    """Connected groups of two or more tasks joined by {after:} ids."""
    near = {i: set() for i in found}
    for i, t in found.items():
        for p in t["preds"]:
            near[i].add(p)
            near[p].add(i)
    seen, out = set(), []
    for i in found:
        if i in seen or not near[i]:
            continue
        group, todo = [], [i]
        seen.add(i)
        while todo:
            a = todo.pop()
            group.append(a)
            for b in near[a] - seen:
                seen.add(b)
                todo.append(b)
        out.append(sorted(group, key=lambda x: int(x[2:])))
    return out


def urgent(t):
    return t["pri"] in ("P1", "P2") or t["status"] in ("progress", "upnext") or bool(t["queue"])


def order(t):
    return (STATUS_RANK[t["status"]], t["queue"] or 99, t["pri"] or "P9", t["line"], int(t["id"][2:]))


def layers(group, found):
    """Layered layout of one tree: node -> (rank, row), and each edge as its chain of nodes (long edges get one
    placeholder per skipped rank, so an arrow never runs behind a card)."""
    rank = {}

    def depth(i, path=()):
        if i not in rank:
            rank[i] = max((depth(p, path + (i,)) + 1 for p in found[i]["preds"] if p not in path), default=0)
        return rank[i]

    for i in group:
        depth(i)
    preds, chains = {i: [] for i in group}, []
    for i in group:
        for p in found[i]["preds"]:
            if rank[p] >= rank[i]:      # an {after:} cycle: tasks.py check's business, drawn without that arrow
                continue
            chain = [p]
            for r in range(rank[p] + 1, rank[i]):
                d = (p, i, r)
                rank[d], preds[d] = r, [chain[-1]]
                chain.append(d)
            preds[i].append(chain[-1])
            chains.append(chain + [i])
    row = {}
    for r in range(max(rank.values()) + 1):
        here = [n for n in rank if rank[n] == r]
        want = {n: sum(row[p] for p in preds[n]) / len(preds[n]) if preds[n] else 0 for n in here}
        free = 0
        for n in sorted(here, key=lambda n: (want[n], order(found[n]) if n in found else (9,))):
            row[n] = max(free, int(want[n]))
            free = row[n] + 1
    return {n: (rank[n], row[n]) for n in rank}, chains


class Drawing:
    def __init__(self, found, lines, shown):
        self.found, self.lines, self.out = found, lines, []
        self.body = {i: self.card_text(found[i]) for i in shown}
        self.card_h = max((40 + 18 * len(a) + 8 + 15 * len(b) + 8 for a, b in self.body.values()), default=110)

    def card_text(self, t):
        notes = wrap(self.lines.get(t["line"], {}).get("name") or t["line"] or "No line", 12, TEXT_W)
        if t["status"] == "progress" and t["agent"]:
            notes += wrap(f"Agent {t['agent']}", 12, TEXT_W)
        if t["milestones"]:
            notes += wrap("After " + ", ".join(t["milestones"]), 12, TEXT_W)
        return wrap(t["text"], 14, TEXT_W), notes

    def card(self, i, x, y):
        t = self.found[i]
        label, accent, fill = STATUS[t["status"]]
        if t["queue"] and t["status"] != "progress":
            label = f"Up next {t['queue']}" if t["status"] == "upnext" else f"{label}, queued {t['queue']}"
        o, h = self.out, self.card_h
        strong = t["status"] in ("progress", "upnext", "you")
        o.append(rect(x, y, CARD_W, h, 10, fill, accent if strong else "#94a3b8", 2 if strong else 1,
                      "5 4" if t["status"] == "after" else None))
        o.append(rect(x + 5, y + 10, 4, h - 20, 2, accent))
        o.append(text(x + 17, y + 22, i, 15, bold=True))
        px = x + 17 + width(i, 15, True) + 7
        pri = t["pri"] or "P?"
        hot = pri == "P1"
        o.append(rect(px, y + 9, 26, 17, 5, INK if hot else "#e2e8f0"))
        o.append(text(px + 13, y + 22, pri, 11, "#ffffff" if hot else INK, True, "middle"))
        lw = width(label, 11, True) + 14
        o.append(rect(x + CARD_W - 9 - lw, y + 9, lw, 17, 8.5, accent))
        o.append(text(x + CARD_W - 9 - lw / 2, y + 21.5, label, 11, "#ffffff", True, "middle"))
        title, notes = self.body[i]
        for n, s in enumerate(title):
            o.append(text(x + 17, y + 46 + 18 * n, s, 14))
        base = y + h - 12 - 15 * (len(notes) - 1)
        for n, s in enumerate(notes):
            o.append(text(x + 17, base + 15 * n, s, 12, MUTED))

    def heading(self, title, note, y):
        self.out.append(text(PAD - PANEL_PAD, y + 22, title, 22, bold=True))
        if note:
            self.out.append(text(PAD - PANEL_PAD + width(title, 22, True) + 14, y + 22, note, 14, MUTED))
        self.out.append(f'<path d="M{PAD - PANEL_PAD} {y + 34}H{WIDTH - PAD + PANEL_PAD}" stroke="{RULE}"/>')
        return y + 50

    def tree_size(self, tree):
        pos = tree[0]
        deep = max(r for r, _ in pos.values()) + 1
        bands = [max(row for r, row in pos.values() if r // COLS == b) + 1 for b in range((deep + COLS - 1) // COLS)]
        h = sum(n * (self.card_h + GAP_Y) - GAP_Y for n in bands) + BAND_GAP * (len(bands) - 1)
        return min(deep, COLS), bands, h

    def tree(self, tree, col, y):
        pos, chains = tree
        cols, bands, h = self.tree_size(tree)
        x0 = PAD + col * (CARD_W + GAP_X)
        active = any(n in self.found and self.found[n]["status"] in ("progress", "upnext") for n in pos)
        panel_w = cols * (CARD_W + GAP_X) - GAP_X + 2 * PANEL_PAD
        self.out.append(rect(x0 - PANEL_PAD, y, panel_w, h + 2 * PANEL_PAD + 18, 16,
                             "#f2f6ff" if active else "#f8fafc", "#93b4f5" if active else "#e2e8f0", 1.5))
        self.out.append(text(x0, y + 22, "Active chain" if active else "Chain", 12,
                             "#1d4ed8" if active else MUTED, True))
        top = [y + PANEL_PAD + 18]
        for n in bands:
            top.append(top[-1] + n * (self.card_h + GAP_Y) - GAP_Y + BAND_GAP)

        def at(n):
            r, row = pos[n]
            return (x0 + (r % COLS) * (CARD_W + GAP_X), top[r // COLS] + row * (self.card_h + GAP_Y) + self.card_h / 2)

        for chain in chains:
            d = ""
            for a, b in zip(chain, chain[1:]):
                (ax, ay), (bx, by) = at(a), at(b)
                ax += CARD_W
                d += f"M{ax:.1f} {ay:.1f}" if not d else ""
                end = bx - (7 if b in self.found else 0)
                band = pos[b][0] // COLS
                if band == pos[a][0] // COLS:
                    mid = (ax + end) / 2
                    d += f"C{mid:.1f} {ay:.1f} {mid:.1f} {by:.1f} {end:.1f} {by:.1f}"
                else:       # wraps to the next band: round the right edge, back through the gap between bands
                    gy, rx, lx, c = top[band] - BAND_GAP / 2, ax + 10, bx - 14, 8
                    d += (f"H{rx - c}Q{rx} {ay} {rx} {ay + c}V{gy - c}Q{rx} {gy} {rx - c} {gy}"
                          f"H{lx + c}Q{lx} {gy} {lx} {gy + c}V{by - c}Q{lx} {by} {lx + c} {by}H{end}")
                if b not in self.found:
                    d += f"H{bx + CARD_W}"
            self.out.append(f'<path d="{d}" fill="none" stroke="{EDGE}" stroke-width="2" marker-end="url(#arrow)"/>')
        for n in pos:
            if n in self.found:
                x, mid = at(n)
                self.card(n, x, mid - self.card_h / 2)

    def trees(self, groups, y):
        """Trees side by side while they fit the width, then on the next shelf."""
        col, tall = 0, 0
        for tree in groups:
            cols, _, h = self.tree_size(tree)
            if col + cols > COLS:
                y, col, tall = y + tall + 18, 0, 0
            self.tree(tree, col, y)
            col += cols
            tall = max(tall, h + 2 * PANEL_PAD + 18)
        return y + tall + 18 if groups else y

    def grid(self, ids, y):
        for n, i in enumerate(ids):
            self.card(i, PAD + (n % COLS) * (CARD_W + GAP_X), y + (n // COLS) * (self.card_h + GAP_Y))
        return y + -(-len(ids) // COLS) * (self.card_h + GAP_Y)


def header(d, live, head, scope):
    o, left = d.out, PAD - PANEL_PAD
    right = WIDTH - left
    o.append(text(left, 54, "Trainworld task trees", 32, bold=True))
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    o.append(text(right, 40, f"Drawn {now}, git {head}", 14, MUTED, anchor="end"))
    what = "Every open task" if scope == "all" else "Dependency trees, plus P1, P2, running and Up next tasks"
    o.append(text(right, 60, what, 14, MUTED, anchor="end"))
    y = 90
    queue = [i for i in live["upnext"] if i in d.found]
    rows = [("Running now", [f"{a['name']} ({a['task']})" if a.get("task") else a["name"]
                             for a in live.get("agents") or []]),
            ("Up next", [f"{n}. {i} {d.found[i]['text']}" for n, i in enumerate(queue, 1)])]
    for label, items in rows:
        o.append(text(left, y, label, 15, bold=True))
        for s in wrap_items(items, 15, right - left - 120) or ["Nothing"]:
            o.append(text(left + 120, y, s, 15))
            y += 21
        y += 5
    x = left
    for label, accent, fill in STATUS.values():
        o.append(rect(x, y, 30, 20, 5, fill, accent, 2, "5 4" if label == "Blocked" else None))
        o.append(text(x + 38, y + 15, label, 14))
        x += 38 + width(label, 14) + 28
    o.append(f'<path d="M{x} {y + 10}h36" stroke="{EDGE}" stroke-width="2" marker-end="url(#arrow)"/>')
    o.append(text(x + 54, y + 15, "A → B means B waits for A", 14))
    return y + 52


def draw(found, lines, live, head, scope):
    groups = components(found)
    grouped = {i for g in groups for i in g}
    single = [t for i, t in found.items() if i not in grouped
              and (scope == "all" or urgent(t) or t["status"] == "you")]
    shown = grouped | {t["id"] for t in single}
    d = Drawing(found, lines, shown)

    trees, cards = {k: [] for k, _ in SECTIONS}, {k: [] for k, _ in SECTIONS}
    for g in groups:
        hot = sorted((found[i] for i in g if urgent(found[i])), key=order)
        key = section_of(hot[0], lines.get(hot[0]["line"], {})) if hot else "trees"
        trees[key].append((order(min((found[i] for i in g), key=order)), -len(g), layers(g, found)))
    for t in sorted(single, key=order):
        if t["status"] == "you":
            key = "you"
        elif urgent(t):
            key = section_of(t, lines.get(t["line"], {}))
        else:
            key = "later"
        cards[key].append(t["id"])

    y = header(d, live, head, scope)
    for key, title in SECTIONS:
        these = [x[2] for x in sorted(trees[key], key=lambda x: x[:2])]
        ids = cards[key]
        count = len(ids) + sum(1 for tr in these for n in tr[0] if n in found)
        if not count and key != "you":
            continue
        note = f"{count} task{'s' if count != 1 else ''}" if count else "no task outside the chains above"
        y = d.heading(title, note, y)
        y = d.trees(these, y)
        y = d.grid(ids, y) + 24
    redraw = "Redraw: venv\\Scripts\\python.exe trainworld/tools/task_tree.py" + (" --scope all" if scope == "all" else "")
    d.out.append(text(PAD - PANEL_PAD, y + 8, redraw, 13, MUTED))
    height = int(y + 36)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
           f'viewBox="0 0 {WIDTH} {height}" font-family="{FONT}">\n'
           '<defs><marker id="arrow" viewBox="0 0 10 10" refX="2" refY="5" markerWidth="9" markerHeight="9" '
           f'markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0L10 5L0 10z" fill="{EDGE}"/></marker></defs>\n'
           f'<rect width="100%" height="100%" fill="#ffffff"/>\n' + "\n".join(d.out) + "\n</svg>\n")
    return svg, height, len(shown), len(groups)


# Chrome and Playwright are found by the checks' own helper. No core claim: one still frame, and a claim can wait minutes.
RENDER = """
const [lib, svg, png, w, h, scale] = process.argv.slice(1);
const { playwright, CHROME } = await import(lib);
const { chromium } = await playwright();
const browser = await chromium.launch({ executablePath: CHROME, headless: true });
try {
  const page = await browser.newPage({ viewport: { width: +w, height: +h }, deviceScaleFactor: +scale });
  await page.goto(svg);
  await page.screenshot({ path: png });
} finally { await browser.close(); }
"""


def render(svg_path, png_path, height):
    scale = 2 if height * 2 <= 16000 else 1     # Chrome cannot capture a taller bitmap
    lib = (HERE.parent / "checks" / "lib.mjs").as_uri()
    subprocess.run(["node", "--input-type=module", "-e", RENDER, lib, svg_path.as_uri(), str(png_path),
                    str(WIDTH), str(height), str(scale)], check=True, timeout=60, creationflags=NO_WINDOW)
    return scale


def main():
    root = twpaths.main()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scope", choices=("active", "all"), default="active")
    ap.add_argument("--out", help="the PNG; relative paths are from the main maps folder")
    a = ap.parse_args()
    png = (root.parent / (a.out or "artifacts/trainworld/review/task-trees.png")).with_suffix(".png")
    svg_path = png.with_suffix(".svg")
    found, lines, live = load(root)
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True,
                          check=True, creationflags=NO_WINDOW).stdout.strip()
    svg, height, shown, groups = draw(found, lines, live, head, a.scope)
    png.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text(svg, encoding="utf-8")
    scale = render(svg_path, png, height)
    print(f"{shown} of {len(found)} open tasks, {groups} chains\n{svg_path}\n{png} ({WIDTH * scale}x{height * scale})")


if __name__ == "__main__":
    main()
