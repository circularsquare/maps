"""The changelog for the next published update (T-3424).

One JSON file per release under trainworld/changelog/. The unpublished one is next.json; publish renames it to
<version>.json. An item: id (c001...; <tree>-1 inside an agent tree until finish moves it),text (what the agent wrote), edited (Anita's wording, or null; the only field the "(edited)" mark and the board's "edited" label follow), reworded (an agent's reword through the reword command, or absent; shown in place of text, and Anita's edited wins over it), hidden,
task, by, at, rev (counts changes, so a page saving over a newer change gets refused), area (its icon, T-3466: one of
AREAS), fix (a bug fix: lighter text, after its area's other items), parent (the id of the group it sits under),
group (true for a group item, like "track bug fixes", that others sit under), collapsed (optional bool on groups,
defaulting to bool(fix), controlling whether the group starts collapsed in game), note (optional dev-only provenance),
reviewedRev (optional int, the rev last reviewed by the batch audit) and highlight (true on a top-level item or
group that the game lists first, T-3591: for an update with more than about 20 shown items, 1-8 of the biggest
changes for a player). The page shows edited if set, else reworded if set, else
text. The order of items in the file is her order (the board's drag; new items go first); publish keeps the area
grouping the game shows and uses her order within each area. A hidden item stays in the file and out of the game; a hidden group hides its items too.

    python trainworld/tools/changelog.py add "fixed trains drawn through each other on single track" --area track --fix [--note "..."] --task T-3379 --by bugs1
    python trainworld/tools/changelog.py group "track bug fixes" --area track --fix [--collapsed | --expanded] [--note "..."]
    python trainworld/tools/changelog.py set c002 [--area track] [--fix | --no-fix] [--under c055 | --under none] [--collapsed | --expanded] [--note "..."]
    python trainworld/tools/changelog.py reword c002 "<new line>"      (sets reworded, not Anita's edited mark)
    python trainworld/tools/changelog.py hide c002 [--show]
    python trainworld/tools/changelog.py highlight c002 [--off]     (a top-level item or a group)
    python trainworld/tools/changelog.py move c002 [--before c005] [--under c010|none]   (no --before: last; --under
                                                          puts it in a group, none takes it out; default: as it is)
    python trainworld/tools/changelog.py list [--last N | --all]
    python trainworld/tools/changelog.py preview [--md] [--ids] [--file <path>]
    python trainworld/tools/changelog.py batch <ops.json> [--dry-run] [--file <path>]
    python trainworld/tools/changelog.py line "update v0.3.6: <the start menu's line, 80 characters at most>"
    python trainworld/tools/changelog.py publish --version v0.3.6 [--at 2026-11-17T15:00:00Z] [--dry-run]

Player text rules: her "User-facing text" section (plain words, lowercase here, no dashes between phrases). Never
write a placeholder with braces; a straight apostrophe becomes the curly one at publish (the strings are ICU messages).
Stdlib only; serve.py imports this module for the board's saves.
"""
import argparse
import datetime
import json
import os
import re
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from filelock import FileLock

ROOT = os.path.dirname(HERE)                       # trainworld/
DIR = os.path.join(ROOT, "changelog")
NEXT = os.path.join(DIR, "next.json")
UPDATES_TS = os.path.join(ROOT, "app", "src", "ui", "updates.ts")
MESSAGES = os.path.join(ROOT, "app", "src", "i18n", "messages", "en.json")
CONTEXT = os.path.join(ROOT, "app", "src", "i18n", "context.json")
HIGHLIGHT_MAX = 8
SECTIONS_THRESHOLD = 20
LINE_MAX = 80  # checks/i18n.mjs UPDATE_LINE_MAX
CURLY = chr(0x2019)
# app/src/ui/updates.ts AREAS, in the order the game sorts by. "other" fits none of Anita's areas (a plain dot); "bug" is
# a fix that fits no area (an area's own fixes take its icon)
AREAS = ("track", "demand", "scheduling", "fares", "schematic", "community", "performance", "other", "bug")
AREA_TITLES = {
    "track": "Track",
    "demand": "Demand",
    "scheduling": "Scheduling",
    "fares": "Fares",
    "schematic": "Map & schematic",
    "community": "Community",
    "performance": "Performance",
    "other": "Other",
    "bug": "Bug fixes",
}


def Locked(path):
    """A lock file shared by the CLI and serve.py, so an agent's add and her save never overwrite each other."""
    return FileLock(path + ".lock", err=RuntimeError, message="changelog is locked")


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read(path=NEXT):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {"release": "next", "line": "", "items": []}


def write_file(data, path=NEXT):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def release_version(path):
    return tuple(map(int, path.stem[1:].split(".")))


def newest_release(directory):
    files = (p for p in Path(directory).glob("v*.json") if re.fullmatch(r"v\d+(?:\.\d+)+", p.stem))
    return max(files, key=release_version, default=None)


def line_releases(directory):
    newest = newest_release(directory)
    if not newest:
        return None, []
    prefix = release_version(newest)[:2]
    files = [p for p in Path(directory).glob("v*.json")
             if re.fullmatch(r"v\d+(?:\.\d+)+", p.stem) and release_version(p)[:2] == prefix]
    files.sort(key=release_version, reverse=True)
    return ".".join(map(str, prefix)), files


def released_items(path, current_items):
    """Published items in the newest release's major.minor line, newest release first, excluding items still in next.json.
    An item that shipped (hidden=False) is taken from that release; an item hidden in every release appears once from the
    newest release it appeared in. IDs are prefixed with the release stem so they stay distinct from next.json and any
    reused ID across releases."""
    line_ver, files = line_releases(Path(path).parent)
    if not files:
        return None, []
    current_ids = {i["id"] for i in current_items}
    loaded = [(f.stem, read(f)["items"]) for f in files]
    shown_rows = []
    shown_ids = set()
    group_id = {}
    for rel, rel_items in loaded:
        for i in rel_items:
            if not i.get("hidden"):
                nid = f"{rel}:{i['id']}"
                shown_rows.append((rel, nid, i))
                shown_ids.add(i["id"])
                if i.get("group"):
                    group_id[i["id"]] = nid
    hidden_rows = []
    seen_hidden = set()
    for rel, rel_items in loaded:
        for i in rel_items:
            iid = i["id"]
            if i.get("hidden") and iid not in current_ids and iid not in shown_ids and iid not in seen_hidden:
                nid = f"{rel}:{iid}"
                hidden_rows.append((rel, nid, i))
                seen_hidden.add(iid)
                if i.get("group") and iid not in group_id:
                    group_id[iid] = nid
    kept_ids = {nid for _, nid, _ in shown_rows} | {nid for _, nid, _ in hidden_rows}
    out = []
    for rel, nid, i in shown_rows + hidden_rows:
        copy = dict(i)
        copy["id"] = nid
        copy["release"] = rel
        p = copy.get("parent")
        if p:
            same = f"{rel}:{p}"
            if same in kept_ids:
                copy["parent"] = same
            elif p in group_id:
                copy["parent"] = group_id[p]
            else:
                copy.pop("parent", None)
        out.append(copy)
    return line_ver, out


def mark_changes(items, path):
    release = newest_release(Path(path).parent)
    if not release or release.stem.count(".") < 2:
        return None
    # A beta can hide the rest of its line. Visibility alone doesn't change the wording.
    previous = {i["id"]: shown(i) for i in read(release)["items"]}
    for item in items:
        item["isNew"] = previous.get(item["id"]) != shown(item)
    return release.stem[1:]


def state(path=NEXT):
    """What the page reads: the file plus its version (mtime in microseconds, 0 with no file)."""
    d = read(path)
    d["since"], d["lineVersion"], d["released"] = None, None, []
    if d["release"] == "next":      # any other list stands alone: nothing in it is new, and it has no earlier releases
        d["since"] = mark_changes(d["items"], path)
        d["lineVersion"], d["released"] = released_items(path, d["items"])
    try:
        d["version"] = os.stat(path).st_mtime_ns // 1000
    except OSError:
        d["version"] = 0
    return d


def check_area(area):
    if area not in AREAS:
        raise ValueError("area is one of: " + ", ".join(AREAS))


def check_parent(d, parent, item_id=None):
    if parent is None:
        return
    g = next((i for i in d["items"] if i["id"] == parent), None)
    if g is None or not g.get("group") or parent == item_id:
        raise ValueError("%s is not a group" % parent)


def tree_name():
    """The agent tree this copy of the script sits in (maps/.tw-trees/<name>/...), else None."""
    m = re.search(r"[\\/]\.tw-trees[\\/]([^\\/]+)[\\/]", ROOT + os.sep)
    return m.group(1) if m else None


def next_id(items):
    """c### in the main tree. In an agent tree a provisional <tree>-1, <tree>-2: four trees each making c014 confused
    reports. agent-tree.mjs finish moves the items to the main tree, which gives them their c###."""
    tree = tree_name()
    if tree:
        mine = [int(m.group(1)) for i in items if (m := re.fullmatch(re.escape(tree) + r"-(\d+)", i["id"]))]
        return "%s-%d" % (tree, max(mine + [0]) + 1)
    return "c%03d" % (max([int(i["id"][1:]) for i in items if re.fullmatch(r"c\d+", i["id"])] + [0]) + 1)


def add_item(text, task=None, by="agent", path=NEXT, area=None, fix=False, parent=None, group=False, note=None, collapsed=None):
    text = " ".join(text.split())
    if not text:
        raise ValueError("empty text")
    check_area(area)
    with Locked(path):
        d = read(path)
        check_parent(d, parent)
        item = {"id": next_id(d["items"]), "text": text, "edited": None, "hidden": False,
                "task": task, "by": by, "at": now(), "rev": 1, "area": area, "fix": bool(fix)}
        if parent:
            item["parent"] = parent
        if group:
            item["group"] = True
            item["collapsed"] = bool(fix) if collapsed is None else bool(collapsed)
        if note is not None:
            n = " ".join(str(note).split())
            if n:
                item["note"] = n
        d["items"].insert(0, item)       # her order is the file's: a new item goes first, where she sees it
        write_file(d, path)
    return item


KEEP = object()      # move_item's `under` when the parent is not part of the move


def move_item(item_id, before, path=NEXT, under=KEEP):
    """Her drag on the board: put item_id just before the item `before` (an id), or last when before is None, under the
    group `under` (an id; None for the top level; KEEP leaves the parent as it is). `before` must have the item's new
    parent. A group cannot go under a group. An item that changes parent loses its highlight, and is hidden when
    the group is. Returns the status: 200, 404, 400."""
    with Locked(path):
        d = read(path)
        items = d["items"]
        item = next((i for i in items if i["id"] == item_id), None)
        if item is None:
            return 404
        parent = item.get("parent") if under is KEEP else (under or None)
        changed = parent != item.get("parent")
        if parent:
            g = next((i for i in items if i["id"] == parent), None)
            if g is None:
                return 404
            if not g.get("group") or parent == item_id or item.get("group"):
                return 400
        if before is not None:
            tgt = next((i for i in items if i["id"] == before), None)
            if tgt is None:
                return 404
            if (tgt.get("parent") or None) != parent or tgt is item:
                return 400
        if changed:
            if parent:
                item["parent"] = parent
                item.pop("highlight", None)
                if g.get("hidden"):
                    item["hidden"] = True
            else:
                item.pop("parent", None)
            item["rev"] += 1
            item["changed"] = now()
        items.remove(item)
        items.insert(len(items) if before is None else next(n for n, i in enumerate(items) if i["id"] == before), item)
        write_file(d, path)
    return 200


def delete_group(item_id, rev, path=NEXT):
    """Her board's delete, for a group item with nothing under it (agents' items stay as the record). (status, item)."""
    with Locked(path):
        d = read(path)
        item = next((i for i in d["items"] if i["id"] == item_id), None)
        if item is None:
            return 404, None
        if item["rev"] != rev:
            return 409, item
        if not item.get("group") or any(i.get("parent") == item_id for i in d["items"]):
            return 400, item
        d["items"].remove(item)
        write_file(d, path)
    return 200, item


def update_item(item_id, fields, rev, path=NEXT):
    """Her save: edited (string, or null to go back to the agent's or reworded text), reworded (the reword command's; null clears), hidden, highlight, area, fix, parent (a group's id
    or null). Returns (status, item): 409 with the current item when rev is not the item's; ValueError on a bad
    area or parent."""
    with Locked(path):
        d = read(path)
        item = next((i for i in d["items"] if i["id"] == item_id), None)
        if item is None:
            return 404, None
        if item["rev"] != rev:
            return 409, item
        if "reworded" in fields:
            w = fields["reworded"]
            if w is not None:
                w = " ".join(str(w).split()) or None
            if w is None or w == item["text"]:
                item.pop("reworded", None)
            else:
                item["reworded"] = w
        if "edited" in fields:
            e = fields["edited"]
            if e is not None:
                e = " ".join(str(e).split()) or None
            item["edited"] = e if e != (item.get("reworded") or item["text"]) else None
        if "hidden" in fields:
            item["hidden"] = bool(fields["hidden"])
        if "area" in fields:
            check_area(fields["area"])
            item["area"] = fields["area"]
        if "fix" in fields:
            item["fix"] = bool(fields["fix"])
        if "highlight" in fields:
            if fields["highlight"] and (item.get("parent") or fields.get("parent")):
                raise ValueError("only a top-level item or a group can be a highlight")
            if fields["highlight"]:
                item["highlight"] = True
            else:
                item.pop("highlight", None)
        if "parent" in fields:
            p = fields["parent"] or None
            if item.get("group") and p:
                raise ValueError("a group cannot sit under another")
            check_parent(d, p, item_id)
            if p:
                item["parent"] = p
                item.pop("highlight", None)      # an item under a group is no highlight of its own
            else:
                item.pop("parent", None)
        if "collapsed" in fields:
            if not item.get("group"):
                raise ValueError("only a group can be collapsed")
            if fields["collapsed"] is None:
                item.pop("collapsed", None)
            else:
                item["collapsed"] = bool(fields["collapsed"])
        if "note" in fields:
            n = fields["note"]
            if n is not None:
                n = " ".join(str(n).split()) or None
            if n is None:
                item.pop("note", None)
            else:
                item["note"] = n
        if "reviewedRev" in fields:
            if fields["reviewedRev"] is None:
                item.pop("reviewedRev", None)
            else:
                item["reviewedRev"] = int(fields["reviewedRev"])
        item["rev"] += 1
        item["changed"] = now()
        write_file(d, path)
    return 200, item


def set_line(text, path=NEXT):
    """The start-menu line: whitespace folded, at most LINE_MAX characters (ValueError over). Shared by the CLI and the board."""
    line = " ".join(str(text).split())
    if len(line) > LINE_MAX:
        raise ValueError("the line is %d characters, the limit is %d" % (len(line), LINE_MAX))
    with Locked(path):
        d = read(path)
        d["line"] = line
        write_file(d, path)
    return line


def shown(item):
    return item["edited"] or item.get("reworded") or item["text"]


def rank(i):
    a = i.get("area")
    return (AREAS.index(a) if a in AREAS else len(AREAS)) * 2 + (1 if i.get("fix") else 0)


def is_collapsed(item):
    if not item.get("group"):
        return False
    if "collapsed" in item and item["collapsed"] is not None:
        return bool(item["collapsed"])
    return bool(item.get("fix"))


def open_lines(vis):
    """Initially open lines in the game's changelog (top-level items + subitems of expanded groups)."""
    return len(vis) + sum(len(kids) for i, kids in vis if not is_collapsed(i))


def visible(d):
    """What reaches the game, in the game's order: [(item, [its group's items])]. Sorted by area, an area's fixes
    after its other items, else her (file) order; a group with nothing visible under it is left out."""
    items = d["items"]
    groups = {i["id"]: i for i in items if i.get("group")}
    out = []
    for i in items:
        if i["hidden"] or i.get("parent") in groups:
            continue
        kids = [c for c in items if c.get("parent") == i["id"] and not c["hidden"]] if i.get("group") else []
        if i.get("group") and not kids:
            continue
        out.append((i, kids))
    return [x for _, x in sorted(enumerate(out), key=lambda p: (rank(p[1][0]), p[0]))]


def preview_text(d, md=False, show_ids=False):
    """Render the player-facing changelog as it will appear in the game (Highlights moved out of areas; area sections
    when open_lines >= SECTIONS_THRESHOLD)."""
    vis = visible(d)
    hl_ids = {i["id"] for i, _ in vis if i.get("highlight")}
    vis_by_id = {i["id"]: (i, kids) for i, kids in vis}
    hl = [vis_by_id[i["id"]] for i in d["items"] if i["id"] in hl_ids]
    rest = [(i, kids) for i, kids in vis if i["id"] not in hl_ids]
    use_sections = open_lines(vis) >= SECTIONS_THRESHOLD

    def fmt_item(i, kids):
        tag = "[%s] " % i["id"] if show_ids else ""
        badge = " (%d)" % len(kids) if kids and (i.get("fix") or is_collapsed(i)) else ""
        col = " [collapsed]" if kids and is_collapsed(i) else ""
        lines = ["- %s%s%s%s" % (tag, shown(i), badge, col)]
        for c in kids:
            ctag = "[%s] " % c["id"] if show_ids else ""
            lines.append("  - %s%s" % (ctag, shown(c)))
        return lines

    out = []
    line = (d.get("line") or "").strip()
    if line:
        out.append(("# " if md else "") + line)
        out.append("")
    if not vis:
        out.append("(no visible items)")
        return "\n".join(out) + "\n"
    if hl:
        out.append("## Highlights" if md else "Highlights:")
        for i, kids in hl:
            out.extend(fmt_item(i, kids))
        out.append("")
    if use_sections:
        for area in AREAS:
            area_items = [(i, kids) for i, kids in rest if i.get("area") == area]
            if not area_items:
                continue
            title = AREA_TITLES.get(area, area.title())
            out.append(("## " + title) if md else (title + ":"))
            for i, kids in area_items:
                out.extend(fmt_item(i, kids))
            out.append("")
    else:
        if hl and rest:
            out.append("## Changes" if md else "Changes:")
        for i, kids in rest:
            out.extend(fmt_item(i, kids))
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def apply_batch(ops_data, dry=False, path=NEXT):
    """Apply a JSON list (or {"ops": [...]}) of changelog ops atomically. Never overwrites items where edited != null
    (Anita's board edits always win). Supports symbolic `ref` on created groups/items for later ops in the same batch."""
    if isinstance(ops_data, dict):
        ops = ops_data.get("ops")
        if not isinstance(ops, list):
            raise ValueError("batch JSON object must have an 'ops' list")
    elif isinstance(ops_data, list):
        ops = ops_data
    else:
        raise ValueError("batch JSON must be a list of ops or an object with 'ops'")

    def run_on(d):
        items = d["items"]
        refs = {}
        applied = 0
        skipped = []
        created = []
        ts = now()

        def res(val):
            return refs.get(val, val) if isinstance(val, str) else val

        def find(iid):
            return next((i for i in items if i["id"] == iid), None)

        def target_ids(op):
            if "ids" in op:
                return [res(x) for x in op["ids"]]
            if "id" in op:
                return [res(op["id"])]
            raise ValueError("%s op needs 'id' or 'ids'" % op["op"])

        for idx, op in enumerate(ops):
            if not isinstance(op, dict) or "op" not in op:
                raise ValueError("op #%d must be an object with 'op'" % idx)
            kind = op["op"]
            if kind in ("group", "add"):
                is_group = kind == "group"
                text = " ".join(str(op.get("text") or "").split())
                if not text:
                    raise ValueError("op #%d (%s): empty text" % (idx, kind))
                area = op.get("area")
                check_area(area)
                fix = bool(op.get("fix", False))
                parent = None if is_group else res(op.get("under") or op.get("parent"))
                check_parent(d, parent)
                item = {"id": next_id(items), "text": text, "edited": None, "hidden": bool(op.get("hidden", False)),
                        "task": op.get("task"), "by": op.get("by") or "neon", "at": ts, "rev": 1,
                        "area": area, "fix": fix, "reviewedRev": 1}
                if parent:
                    item["parent"] = parent
                if is_group:
                    item["group"] = True
                    col = op.get("collapsed")
                    item["collapsed"] = fix if col is None else bool(col)
                if op.get("highlight"):
                    if parent:
                        raise ValueError("op #%d: only a top-level item or a group can be a highlight" % idx)
                    item["highlight"] = True
                if op.get("note") is not None:
                    n = " ".join(str(op["note"]).split())
                    if n:
                        item["note"] = n
                items.insert(0, item)
                ref = op.get("ref")
                if ref:
                    refs[ref] = item["id"]
                created.append((item["id"], ref, text))
                applied += 1
            elif kind == "reword":
                iid = res(op.get("id"))
                item = find(iid)
                if item is None:
                    skipped.append((iid, kind, "not found"))
                    continue
                if item.get("edited") is not None:
                    skipped.append((iid, kind, "edited"))
                    continue
                w = " ".join(str(op.get("text") or "").split()) or None
                if w is None or w == item["text"]:
                    item.pop("reworded", None)
                else:
                    item["reworded"] = w
                item["rev"] += 1
                item["changed"] = ts
                item["reviewedRev"] = item["rev"]
                applied += 1
            elif kind in ("hide", "show"):
                hide_val = kind == "hide"
                for iid in target_ids(op):
                    item = find(iid)
                    if item is None:
                        skipped.append((iid, kind, "not found"))
                        continue
                    if item.get("edited") is not None:
                        skipped.append((iid, kind, "edited"))
                        continue
                    item["hidden"] = hide_val
                    item["rev"] += 1
                    item["changed"] = ts
                    item["reviewedRev"] = item["rev"]
                    applied += 1
            elif kind == "highlight":
                on = not bool(op.get("off", False))
                if "value" in op:
                    on = bool(op["value"])
                for iid in target_ids(op):
                    item = find(iid)
                    if item is None:
                        skipped.append((iid, kind, "not found"))
                        continue
                    if item.get("edited") is not None:
                        skipped.append((iid, kind, "edited"))
                        continue
                    if on and item.get("parent"):
                        raise ValueError("op #%d (%s): only a top-level item or a group can be a highlight" % (idx, iid))
                    if on:
                        item["highlight"] = True
                    else:
                        item.pop("highlight", None)
                    item["rev"] += 1
                    item["changed"] = ts
                    item["reviewedRev"] = item["rev"]
                    applied += 1
            elif kind == "set":
                iid = res(op.get("id"))
                item = find(iid)
                if item is None:
                    skipped.append((iid, kind, "not found"))
                    continue
                if item.get("edited") is not None:
                    skipped.append((iid, kind, "edited"))
                    continue
                if "reworded" in op:
                    w = op["reworded"]
                    if w is not None:
                        w = " ".join(str(w).split()) or None
                    if w is None or w == item["text"]:
                        item.pop("reworded", None)
                    else:
                        item["reworded"] = w
                if "hidden" in op:
                    item["hidden"] = bool(op["hidden"])
                if "area" in op:
                    check_area(op["area"])
                    item["area"] = op["area"]
                if "fix" in op:
                    item["fix"] = bool(op["fix"])
                if "under" in op or "parent" in op:
                    raw_p = op["under"] if "under" in op else op["parent"]
                    p = None if raw_p in (None, "", "none") else res(raw_p)
                    if item.get("group") and p:
                        raise ValueError("op #%d (%s): a group cannot sit under another" % (idx, iid))
                    check_parent(d, p, iid)
                    if p:
                        item["parent"] = p
                        item.pop("highlight", None)
                    else:
                        item.pop("parent", None)
                if "highlight" in op:
                    if op["highlight"] and item.get("parent"):
                        raise ValueError("op #%d (%s): only a top-level item or a group can be a highlight" % (idx, iid))
                    if op["highlight"]:
                        item["highlight"] = True
                    else:
                        item.pop("highlight", None)
                if "collapsed" in op:
                    if not item.get("group"):
                        raise ValueError("op #%d (%s): only a group can be collapsed" % (idx, iid))
                    if op["collapsed"] is None:
                        item.pop("collapsed", None)
                    else:
                        item["collapsed"] = bool(op["collapsed"])
                if "note" in op:
                    n = op["note"]
                    if n is not None:
                        n = " ".join(str(n).split()) or None
                    if n is None:
                        item.pop("note", None)
                    else:
                        item["note"] = n
                item["rev"] += 1
                item["changed"] = ts
                item["reviewedRev"] = item["rev"]
                applied += 1
            elif kind == "move":
                iid = res(op.get("id"))
                item = find(iid)
                if item is None:
                    skipped.append((iid, kind, "not found"))
                    continue
                if item.get("edited") is not None:
                    skipped.append((iid, kind, "edited"))
                    continue
                if "under" in op or "parent" in op:
                    raw_p = op["under"] if "under" in op else op["parent"]
                    parent = None if raw_p in (None, "", "none") else res(raw_p)
                else:
                    parent = item.get("parent")
                changed = parent != item.get("parent")
                if parent:
                    g = find(parent)
                    if g is None or not g.get("group") or parent == iid or item.get("group"):
                        raise ValueError("op #%d (%s): bad parent %s" % (idx, iid, parent))
                before = res(op.get("before"))
                if before is not None:
                    tgt = find(before)
                    if tgt is None or (tgt.get("parent") or None) != parent or tgt is item:
                        raise ValueError("op #%d (%s): bad before %s" % (idx, iid, before))
                if changed:
                    if parent:
                        item["parent"] = parent
                        item.pop("highlight", None)
                        if g.get("hidden"):
                            item["hidden"] = True
                    else:
                        item.pop("parent", None)
                    item["rev"] += 1
                    item["changed"] = ts
                items.remove(item)
                items.insert(len(items) if before is None else next(n for n, i in enumerate(items) if i["id"] == before), item)
                item["reviewedRev"] = item["rev"]
                applied += 1
            elif kind == "review":
                if op.get("all"):
                    for item in items:
                        item["reviewedRev"] = item["rev"]
                        applied += 1
                else:
                    for iid in target_ids(op):
                        item = find(iid)
                        if item is None:
                            skipped.append((iid, kind, "not found"))
                            continue
                        item["reviewedRev"] = item["rev"]
                        applied += 1
            elif kind == "sort":
                shown_items = [i for i in items if not i.get("hidden")]
                hidden_items = [i for i in items if i.get("hidden")]
                shown_sorted = [x for _, x in sorted(enumerate(shown_items), key=lambda p: (rank(p[1]), p[0]))]
                d["items"] = shown_sorted + hidden_items
                items = d["items"]
                applied += 1
            elif kind == "line":
                line_text = " ".join(str(op.get("text") or "").split())
                if len(line_text) > LINE_MAX:
                    raise ValueError("op #%d (line): %d characters, limit is %d" % (idx, len(line_text), LINE_MAX))
                d["line"] = line_text
                applied += 1
            else:
                raise ValueError("op #%d: unknown op %r" % (idx, kind))
        return {"applied": applied, "created": created, "skipped": skipped}

    if dry:
        d = read(path)
        return run_on(d)
    with Locked(path):
        d = read(path)
        summary = run_on(d)
        write_file(d, path)
    return summary


KEEP_STARS = " Words between asterisks are bold: keep the asterisks around the translated words, as in the source."


def esc(s):
    return json.dumps(s, ensure_ascii=False)


def publish(version, at=None, dry=False, path=NEXT):
    m = re.fullmatch(r"v(\d+(?:\.\d+)+)", version)
    if not m:
        raise SystemExit("version looks like v0.3.6")
    prefix = "updates.v" + m.group(1).replace(".", "")
    d = read(path)
    vis = visible(d)
    line = (d.get("line") or "").strip()
    if not vis:
        raise SystemExit("no visible items: nothing to publish")
    bare = [i["id"] for i, _ in vis if i.get("area") not in AREAS]
    if bare:
        raise SystemExit("no area: %s (python trainworld/tools/changelog.py set <id> --area ...)" % ", ".join(bare))
    if not line:
        raise SystemExit("no start-menu line: python trainworld/tools/changelog.py line \"update %s: ...\"" % version)
    if len(line) > LINE_MAX:
        raise SystemExit("the line is %d characters, the limit is %d" % (len(line), LINE_MAX))
    hl_ids = {i["id"] for i, _ in vis if i.get("highlight")}
    if len(hl_ids) > HIGHLIGHT_MAX:
        print("warning: %d highlights, the notes are meant to have 1-%d" % (len(hl_ids), HIGHLIGHT_MAX))
    strings = {prefix + "Line": line}
    keys = []      # (key, item) of the list's items
    hl_keys = {}   # a highlight's id: its key
    subs = {}      # a group's key: its items' keys
    collapsed_keys = []
    n = 0
    for i, kids in vis:
        n += 1
        k = "%sChange%d" % (prefix, n)
        strings[k] = shown(i)
        keys.append((k, i))
        if i["id"] in hl_ids:
            hl_keys[i["id"]] = k
        if kids and is_collapsed(i):
            collapsed_keys.append(k)
        for c in kids:
            n += 1
            ck = "%sChange%d" % (prefix, n)
            strings[ck] = shown(c)
            subs.setdefault(k, []).append(ck)
    for k, v in list(strings.items()):
        v2 = v.replace("'", CURLY)
        if re.search(r"[{}]", v2):
            raise SystemExit("%s: braces would be read as a placeholder: %s" % (k, v))
        strings[k] = v2
    ts = open(UPDATES_TS, encoding="utf-8", newline="").read()
    eol = "\r\n" if "\r\n" in ts else "\n"
    if 'version: "%s"' % version in ts:
        raise SystemExit("%s is already in updates.ts" % version)
    at = at or now()
    changes = "".join('      ["%s", "%s"%s],\n' % (k, i["area"], ', "fix"' if i.get("fix") else "") for k, i in keys)
    sub = "".join('      "%s": [%s],\n' % (k, ", ".join('"%s"' % c for c in cs)) for k, cs in subs.items())
    hl = [hl_keys[i["id"]] for i in d["items"] if i["id"] in hl_keys]     # her (file) order
    hl_ts = '    highlights: [%s],\n' % ", ".join('"%s"' % k for k in hl) if hl else ""
    collapsed_ts = '    collapsed: [%s],\n' % ", ".join('"%s"' % k for k in collapsed_keys) if collapsed_keys else ""
    sections_ts = '    sections: true,\n' if open_lines(vis) >= SECTIONS_THRESHOLD else ""
    entry = ('  {\n    version: "%s",\n    at: "%s",\n    line: "%sLine",\n    changes: [\n%s    ],\n%s%s%s%s  },\n'
             % (version, at, prefix, changes, hl_ts, "    sub: {\n%s    },\n" % sub if sub else "", collapsed_ts, sections_ts))
    entry = entry.replace(chr(10), eol)
    anchor = "export const UPDATES: Update[] = [" + eol
    if ts.count(anchor) != 1:
        raise SystemExit("cannot find the UPDATES list in updates.ts")
    if dry:
        print(entry)
        for k, v in strings.items():
            print("  %s: %s" % (k, v))
        print("dry run: nothing written (%d hidden items stay out)" % (len(d["items"]) - sum(1 + len(k) for _, k in vis)))
        return
    new_ts = ts.replace(anchor, anchor + entry, 1)
    en = open(MESSAGES, encoding="utf-8", newline="").read()
    ctx = open(CONTEXT, encoding="utf-8", newline="").read()
    # newest first: before the first existing updates.v...Line key
    pat = re.compile(r'^  "updates\.v(\d+)Line":', re.M)
    for name, text in (("en.json", en), ("context.json", ctx)):
        if not pat.search(text):
            raise SystemExit("no updates.v...Line key in " + name)

    def put(text, lines):
        mm = max(pat.finditer(text), key=lambda x: int(x.group(1)))   # before the newest update's keys
        e = "\r\n" if "\r\n" in text else "\n"
        return text[:mm.start()] + "".join("  %s: %s,%s" % (esc(k), esc(v), e) for k, v in lines) + text[mm.start():]

    new_en = put(en, list(strings.items()))
    ctxl = [(prefix + "Line", "Start-menu announcement for %s. Casual, lowercase, at most %d characters." % (version, LINE_MAX))]
    ctxl += [(k, "Changelog line for %s, written by an agent, wording checked before release.%s" % (version, KEEP_STARS if "*" in v else ""))
             for k, v in strings.items() if k != prefix + "Line"]
    new_ctx = put(ctx, ctxl)
    json.loads(new_en), json.loads(new_ctx)
    for p, s in ((UPDATES_TS, new_ts), (MESSAGES, new_en), (CONTEXT, new_ctx)):
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(s)
    d["release"] = version
    d["published"] = at
    write_file(d, os.path.join(DIR, version + ".json"))
    if os.path.exists(path):
        os.remove(path)
    print("wrote updates.ts, en.json and context.json; the other languages need translating (the usual i18n step)")
    print("moved the items to changelog/%s.json" % version)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("text")
    a.add_argument("--area", required=True, choices=AREAS)
    a.add_argument("--fix", action="store_true", help="a bug fix (lighter text); give it its area, bug only when none fits")
    a.add_argument("--under", help="the id of a group to sit under")
    a.add_argument("--note", help="dev-only provenance note (e.g. 'supersedes c012', 'fixes unreleased T-5200')")
    a.add_argument("--task")
    a.add_argument("--by", default="agent")
    g = sub.add_parser("group")
    g.add_argument("text")
    g.add_argument("--area", required=True, choices=AREAS)
    g.add_argument("--fix", action="store_true")
    g.add_argument("--collapsed", action="store_true", default=None, help="start collapsed in game (default for --fix groups)")
    g.add_argument("--expanded", dest="collapsed", action="store_false", help="start expanded in game (default for feature groups)")
    g.add_argument("--note", help="dev-only provenance note")
    g.add_argument("--by", default="agent")
    s = sub.add_parser("set")
    s.add_argument("id")
    s.add_argument("--area", choices=AREAS)
    s.add_argument("--fix", action="store_true", default=None)
    s.add_argument("--no-fix", dest="fix", action="store_false")
    s.add_argument("--under", help="a group's id, or none")
    s.add_argument("--collapsed", action="store_true", default=None)
    s.add_argument("--expanded", dest="collapsed", action="store_false")
    s.add_argument("--note", help="dev-only provenance note (empty string clears)")
    w = sub.add_parser("reword")
    w.add_argument("id")
    w.add_argument("text")
    h = sub.add_parser("hide")
    h.add_argument("id")
    h.add_argument("--show", action="store_true", help="unhide")
    hl = sub.add_parser("highlight")
    hl.add_argument("id")
    hl.add_argument("--off", action="store_true", help="remove the highlight")
    mv = sub.add_parser("move")
    mv.add_argument("id")
    mv.add_argument("--before")
    mv.add_argument("--under", help="a group's id, or none for the top level")
    ls = sub.add_parser("list")
    ls.add_argument("--last", type=int, default=20, help="show only the N newest items (default 20)")
    ls.add_argument("--all", action="store_true", help="show all items")
    pv = sub.add_parser("preview")
    pv.add_argument("--md", action="store_true", help="render as Markdown (for blind railfan audit)")
    pv.add_argument("--ids", action="store_true", help="include item ids")
    pv.add_argument("--file", default=NEXT, help="changelog JSON file (default next.json)")
    bt = sub.add_parser("batch")
    bt.add_argument("ops", help="path to JSON file of ops")
    bt.add_argument("--dry-run", action="store_true")
    bt.add_argument("--file", default=NEXT, help="changelog JSON file (default next.json)")
    l = sub.add_parser("line")
    l.add_argument("text")
    p = sub.add_parser("publish")
    p.add_argument("--version", required=True)
    p.add_argument("--at")
    p.add_argument("--dry-run", action="store_true")
    r = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # item text can be CJK; the Windows console's code page is not
    if r.cmd == "add":
        it = add_item(r.text, r.task, r.by, area=r.area, fix=r.fix, parent=r.under, note=r.note)
        print("added %s" % it["id"])
    elif r.cmd == "group":
        it = add_item(r.text, None, r.by, area=r.area, fix=r.fix, group=True, note=r.note, collapsed=r.collapsed)
        print("added group %s" % it["id"])
    elif r.cmd == "set":
        fields = {}
        if r.area:
            fields["area"] = r.area
        if r.fix is not None:
            fields["fix"] = r.fix
        if r.under:
            fields["parent"] = None if r.under == "none" else r.under
        if r.collapsed is not None:
            fields["collapsed"] = r.collapsed
        if r.note is not None:
            fields["note"] = r.note
        it = next((i for i in read()["items"] if i["id"] == r.id), None)
        if it is None:
            raise SystemExit("no item " + r.id)
        try:
            code, _ = update_item(r.id, fields, it["rev"])
        except ValueError as e:
            raise SystemExit(str(e))
        if code != 200:
            raise SystemExit("not saved (%d): try again" % code)
    elif r.cmd in ("reword", "hide"):
        # reword sets reworded (shown, but not Anita's edited mark); hide sets hidden; both bump rev and stamp changed
        it = next((i for i in read()["items"] if i["id"] == r.id), None)
        if it is None:
            raise SystemExit("no item " + r.id)
        fields = {"reworded": r.text} if r.cmd == "reword" else {"hidden": not r.show}
        code, _ = update_item(r.id, fields, it["rev"])
        if code != 200:
            raise SystemExit("not saved (%d): try again" % code)
        print("%s %s" % (r.cmd, r.id))
    elif r.cmd == "highlight":
        it = next((i for i in read()["items"] if i["id"] == r.id), None)
        if it is None:
            raise SystemExit("no item " + r.id)
        try:
            code, _ = update_item(r.id, {"highlight": not r.off}, it["rev"])
        except ValueError as e:
            raise SystemExit(str(e))
        if code != 200:
            raise SystemExit("not saved (%d): try again" % code)
        print("%s %s" % ("unhighlighted" if r.off else "highlighted", r.id))
    elif r.cmd == "move":
        under = KEEP if r.under is None else (None if r.under == "none" else r.under)
        code = move_item(r.id, r.before, under=under)
        if code != 200:
            raise SystemExit("not moved (%d): the ids need to exist, --under must be a group (an item, not a group, "
                             "goes in one), and --before must sit in the item's new place" % code)
    elif r.cmd == "list":
        if not r.all and r.last < 0:
            raise SystemExit("--last must be >= 0")
        d = read()
        print("line: %s" % (d.get("line") or "(none)"))
        items = d["items"] if r.all else d["items"][:r.last]
        for i in items:
            print("%s%s%s %s %s%s %s%s%s" % (
                i["id"], " [hidden]" if i["hidden"] else "", " [highlight]" if i.get("highlight") else "", i.get("area") or "(no area)", "fix " if i.get("fix") else "",
                i.get("task") or "-", "  " if i.get("parent") else "", "[group%s] " % (" collapsed" if is_collapsed(i) else "") if i.get("group") else "", shown(i))
                + ("  (edited)" if i["edited"] else "  (reworded)" if i.get("reworded") else ""))
        if len(d["items"]) > len(items):
            print("... showing %d of %d items (use --all or --last N for more)" % (len(items), len(d["items"])))
    elif r.cmd == "preview":
        sys.stdout.write(preview_text(read(r.file), md=r.md, show_ids=r.ids))
    elif r.cmd == "batch":
        try:
            with open(r.ops, encoding="utf-8") as f:
                ops_data = json.load(f)
            summary = apply_batch(ops_data, dry=r.dry_run, path=r.file)
        except (OSError, ValueError) as e:
            raise SystemExit(str(e))
        tag = "(dry run) " if r.dry_run else ""
        print("%sapplied %d op(s), created %d, skipped %d" % (
            tag, summary["applied"], len(summary["created"]), len(summary["skipped"])))
        for cid, ref, text in summary["created"]:
            print("  created %s%s: %s" % (cid, " (%s)" % ref if ref else "", text))
        for sid, op_name, why in summary["skipped"]:
            print("  skipped %s (%s): %s" % (sid, op_name, why))
    elif r.cmd == "line":
        try:
            set_line(r.text)
        except ValueError as e:
            raise SystemExit(str(e))
    elif r.cmd == "publish":
        publish(r.version, r.at, r.dry_run)


if __name__ == "__main__":
    main()
