"""One local server for every map, each under its own path.

    python serve.py            # http://localhost:8800/
    python serve.py 9000

    python serve.py list
    python serve.py add noritetsu noritetsu/dist "Global rail map and ridden-lines tracker"
    python serve.py remove noritetsu
    python serve.py hide twnotes       # still served, left off the front page (show undoes it)

The front page links to each registered map.  The register is served.json beside this file:
the path a map is served under, the folder holding its index.html (relative to maps/), and a
few words for the front page.  Register a map while it is being worked on and remove it when
it is not.  The running server re-reads served.json on every request, so add and remove take
effect on the next page load without a restart.

A page can also start one of the scripts listed in ACTIONS below (diskmap's rescan button),
and append to one of the INBOXES or save to one of the PADS (the trainworld board's), and read
pictures from one of the IMAGES folders.

It speaks HTTP Range, which plain `python -m http.server` does not.  A .pmtiles archive is
read through range requests, and without them the map loads with a basemap and nothing on
it.  It also sends Cache-Control: no-store, so a rebuild shows up on refresh.

The maps' own servers still work (noritetsu/serve.py on 8767, `npx serve` in religiondots,
helper1m/serve.sh).  A different port is a different origin, so localStorage does not carry
over between them: settings saved on one port start fresh on another.

Bound to 127.0.0.1 deliberately; do not bind "" or 0.0.0.0.
"""
import calendar
import html
import http.server
import json
import os
import pathlib
import re
import subprocess
import sys
import threading
import time
import urllib.parse

HERE = pathlib.Path(__file__).resolve().parent
REGISTER = HERE / "served.json"
PORT = 8800

RANGE = re.compile(r"^bytes=(\d*)-(\d*)$")
NAME = re.compile(r"^[a-z0-9][a-z0-9_-]*$")

# Scripts a page may start: POST /<name>/_run/<action> starts one, GET on the same path gives
# {"running", "line" (its latest output line), "code" (exit code once done)}.  Only these run.
# The POST must carry an X-Maps-Run header, which a page on another site cannot send without
# a CORS preflight this server never grants.
ACTIONS = {("diskmap", "rescan"): "diskmap/scan.py",
           ("twboard", "rebuild"): "trainworld/board/build.py"}
RUNS = {}           # (name, action) -> {"proc", "line", "code"}
RUNS_LOCK = threading.Lock()

HELPERS = {"twdemand": "trainworld/tools/demandview/helper.py"}
HELPER_LOCKS = {name: threading.Lock() for name in HELPERS}
PROCESSES = {}


def ask(name, request):
    with HELPER_LOCKS[name]:
        proc = PROCESSES.get(name)
        if proc is None:
            proc = subprocess.Popen(
                [sys.executable, "-u", str(HERE / HELPERS[name])], cwd=HERE,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
                creationflags=0x08000000 if os.name == "nt" else 0)
            PROCESSES[name] = proc
        try:
            proc.stdin.write(json.dumps(request) + "\n")
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())
        except (OSError, ValueError):
            # A broken stream can no longer match replies to requests.
            del PROCESSES[name]
            with proc:
                proc.kill()
            raise

# Append-only files a page may write to (the trainworld board's inbox for the orchestrator).
# POST /<name>/_inbox with a JSON object appends it as one line, with "at" added, and "id" too
# unless it is a {"handled": <id>} line.  Nothing here ever rewrites or truncates the file.
# GET gives {"pending": [actions with no handled line, send-now markers left out],
# "last_at", "sent_at"}.  The POST needs X-Maps-Run, as for ACTIONS.
# Boards listed in INBOX_ANNOUNCE also announce pending actions directly to their orchestrator via actions.py.
INBOXES = {"twboard": "trainworld/notes/board-inbox.jsonl"}
INBOX_ANNOUNCE = {"twboard": "trainworld/board"}
INBOX_ANNOUNCERS = {}
INBOX_ANNOUNCERS_LOCK = threading.Lock()
INBOX_LOCK = threading.Lock()
INBOX_MAX = 64 * 1024
INBOX_LAST_ID = [0]
INBOX_RECENT_DAYS = 14

# Persistent orchestrator messages (T-5167): GET /<name>/_messages returns newest-first messages and
# unread counts from trainworld/tools/tell.py; POST {"op": "read", "id"} or {"op": "read-all", "ids"?}
# (X-Maps-Run) appends read events through tell.mark_read().
MESSAGES = {"twboard": "trainworld/notes/orch-messages.jsonl"}
MESSAGES_LOCK = threading.Lock()

# A free-text file a page keeps saved as its person types (the board's scratch pad).
# GET /<name>/_pad gives {"text", "version"}.  PUT {"text", "version"} (X-Maps-Run, at most 256 KB)
# replaces the file if "version" is the one last read, else 409 with the current {"text", "version"}.
PADS = {"twboard": "trainworld/notes/board-pad.md"}
# The same for the board's roadmap (T-3467) at /<name>/_roadmap: its text is JSON, refused (400) when it does not parse.
ROADMAPS = {"twboard": "trainworld/changelog/roadmap.json"}
PAD_LOCK = threading.Lock()

# The trainworld board's changelog (T-3424): GET /<name>/_changelog gives the release file plus "version";
# POST {"id", "rev", "edited"?, "hidden"?, "area"?, "fix"?, "parent"?} (X-Maps-Run) saves one item through
# trainworld/tools/changelog.py, which the agents' CLI shares (a lock file); 409 with the current item when "rev" is not
# the item's. {"op": "group", "text", "area", "fix"} adds a group item (T-3466); {"op": "delete", "id", "rev"} removes
# a group with nothing under it. {"op": "move", "id", "before", "under"} puts an item before another with the same parent (under: a group's id or null to change it)
# (null: last): the file's order is her order.
# Both take ?list=<name> from this table (default next); a list whose file is gone is a 404. GET adds "lists", those there are.
# Newest first: with nothing in next, the board opens the one after it. A list leaves once its release is online: notes/T-7579.md.
CHANGELOGS = {"twboard": {"next": "trainworld/changelog/next.json", "v0.5.1": "trainworld/changelog/v0.5.1.json",
                          "v0.5": "trainworld/changelog/v0.5-short.json"}}
PAD_MAX = 256 * 1024

# Read-only pictures for a page (the board's thumbnails of screenshots named in tasks and notes):
# GET /<name>/_img/<path> sends <folder>/<path> if it is a png, jpg or webp file inside <folder>.
# No directory listing, nothing outside the folder, nothing else.
IMAGES = {"twboard": "artifacts"}
# POST /<name>/_paste with the image bytes as the body (X-Maps-Run, png/jpeg/webp checked by content, at most
# PASTE_MAX) saves it as <PASTES folder>/<date-time>-<random>.<ext> and answers {"path": "artifacts/..."}.
PASTES = {"twboard": "artifacts/trainworld/board"}
PASTE_MAX = 10 * 1024 * 1024
PASTE_KINDS = ((b"\x89PNG\r\n\x1a\n", None, ".png"), (b"\xff\xd8\xff", None, ".jpg"), (b"RIFF", b"WEBP", ".webp"))
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


def inbox_read(path):
    """The inbox's lines as dicts; a half-written or bad line is skipped."""
    rows = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    except FileNotFoundError:
        pass
    return rows


def inbox_state(path):
    rows = inbox_read(path)
    handled = {str(r["handled"]) for r in rows if "handled" in r}
    pending, last_at, sent_at = [], None, None
    for r in rows:
        if "handled" in r or "id" not in r:
            continue
        if r.get("type") == "send-now":
            sent_at = r.get("at")
            continue
        last_at = r.get("at")
        if str(r["id"]) not in handled:
            pending.append(r)
    # her pad-send and orch-reply actions from the last INBOX_RECENT_DAYS days, handled or not (withdrawn ones left out)
    cutoff = time.time() - INBOX_RECENT_DAYS * 86400
    marks = {str(r["handled"]): r for r in rows if "handled" in r}
    pads, replies = [], []
    for r in rows:
        kind = r.get("type")
        if kind not in ("pad-send", "orch-reply") or "id" not in r:
            continue
        try:
            when = calendar.timegm(time.strptime(r.get("at", ""), "%Y-%m-%dT%H:%M:%SZ"))
        except ValueError:
            continue
        mark = marks.get(str(r["id"]))
        if when < cutoff or (mark and mark.get("note") == "withdrawn"):
            continue
        entry = {"id": r["id"], "at": r["at"], "text": r.get("text", ""),
                 "handled": {"at": mark.get("at"), "by": mark.get("by"), "note": mark.get("note", "")} if mark else None}
        if kind == "pad-send":
            pads.append(entry)
        else:
            if r.get("reply_to"):
                entry["reply_to"] = r["reply_to"]
            replies.append(entry)
    return {"pending": pending, "last_at": last_at, "sent_at": sent_at, "pads": pads, "replies": replies}


def inbox_announcer(name):
    """Lazy-loaded actions.Announcer for a board in INBOX_ANNOUNCE, else None."""
    folder = INBOX_ANNOUNCE.get(name)
    if not folder:
        return None
    with INBOX_ANNOUNCERS_LOCK:
        ann = INBOX_ANNOUNCERS.get(name)
        if ann is None:
            board_dir = HERE / folder
            if str(board_dir) not in sys.path:
                sys.path.insert(0, str(board_dir))
            import actions
            ann = actions.Announcer(HERE / INBOXES[name], board_dir.parent)
            INBOX_ANNOUNCERS[name] = ann
        return ann


def inbox_append(path, obj):
    """Append one line; returns the stored object."""
    now = time.time()
    obj = dict(obj)
    obj["at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
    if "handled" not in obj:
        ms = max(int(now * 1000), INBOX_LAST_ID[0] + 1)     # unique and increasing
        INBOX_LAST_ID[0] = ms
        obj["id"] = f"a{ms}"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    return obj


def pad_state(path):
    """{"text", "version"}; version is the file's mtime in microseconds (small enough for a JS number), 0 while there is no file."""
    try:
        st = os.stat(path)
        return {"text": path.read_text(encoding="utf-8"), "version": st.st_mtime_ns // 1000}
    except FileNotFoundError:
        return {"text": "", "version": 0}


def pad_write(path, text):
    """Replace the file whole (temp file, then os.replace); returns the new state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    for _ in range(20):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:         # Windows: a reader has it open this instant
            time.sleep(0.05)
    else:
        os.replace(tmp, path)
    return pad_state(path)


def load():
    """[(name, folder, about)] from served.json; [] if it is missing or half-written."""
    try:
        rows = json.loads(REGISTER.read_text(encoding="utf-8"))
        return [(r["name"], r["folder"], r.get("about", "")) for r in rows]
    except (OSError, ValueError, KeyError, TypeError):
        return []


class Locked:
    """Agents in different sessions register at once; without this one add can undo another."""
    path = HERE / "served.json.lock"

    def __enter__(self):
        for _ in range(100):
            try:
                os.close(os.open(self.path, os.O_CREAT | os.O_EXCL))
                return
            except FileExistsError:
                try:
                    if time.time() - self.path.stat().st_mtime > 30:    # left by a crash
                        self.path.unlink(missing_ok=True)
                except FileNotFoundError:
                    pass
                time.sleep(0.1)
        sys.exit(f"{self.path} has been held for 10 s; delete it if nothing is registering")

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)


def hidden_names():
    """Names served but left off the front page (another page fetches from them, like twnotes for the board)."""
    try:
        return {r["name"] for r in json.loads(REGISTER.read_text(encoding="utf-8")) if r.get("hidden")}
    except (OSError, ValueError, KeyError, TypeError):
        return set()


def save(maps, hidden=None):
    hidden = hidden_names() if hidden is None else hidden
    rows = [{"name": n, "folder": f, "about": a, **({"hidden": True} if n in hidden else {})} for n, f, a in maps]
    tmp = REGISTER.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for _ in range(20):
        try:
            return os.replace(tmp, REGISTER)
        except PermissionError:         # Windows: the server is reading it this instant
            time.sleep(0.05)
    os.replace(tmp, REGISTER)


def front_page():
    rows = []
    hidden = hidden_names()
    for name, folder, desc in load():
        if name in hidden:
            continue
        missing = "" if (HERE / folder / "index.html").exists() else \
            f' <span class="miss">(no {html.escape(folder)}/index.html)</span>'
        rows.append(f'<li><a href="/{name}/">{html.escape(name)}</a>'
                    f'<span class="desc">{html.escape(desc)}</span>{missing}</li>')
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>maps</title>
<style>
  body {{ font: 16px/1.5 system-ui, sans-serif; margin: 40px auto; max-width: 560px;
          padding: 0 16px; color: #222; background: #fff; }}
  h1 {{ font-size: 18px; font-weight: 600; margin: 0 0 16px; }}
  ul {{ list-style: none; padding: 0; margin: 0; }}
  li {{ padding: 8px 0; border-top: 1px solid #eee; }}
  a {{ color: #1a5fb4; font-weight: 600; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  .desc {{ display: block; color: #666; font-size: 14px; }}
  .miss {{ color: #b00; font-size: 14px; }}
</style></head>
<body><h1>maps on localhost:{PORT}</h1><ul>
{chr(10).join(rows)}
</ul></body></html>
"""


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".pmtiles": "application/octet-stream",
        ".json": "application/json",
        ".geojson": "application/geo+json",
        ".js": "text/javascript",
        ".md": "text/plain; charset=utf-8",
    }

    def translate_path(self, path):
        # /noritetsu/data/x.pmtiles -> <maps>/noritetsu/dist/data/x.pmtiles
        parts = urllib.parse.urlsplit(path).path.split("/")
        want = urllib.parse.unquote(parts[1]) if len(parts) > 1 else ""
        folder = next((f for n, f, _ in load() if n == want), None)
        if folder is None:
            return str(HERE / "served.json.tmp" / "no-such-map")      # never a file: a 404
        self.directory = str(HERE / folder)
        return super().translate_path("/" + "/".join(parts[2:]))

    def send_front_page(self, body_too):
        body = front_page().encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body_too:
            self.wfile.write(body)

    def do_HEAD(self):
        if urllib.parse.urlsplit(self.path).path == "/":
            return self.send_front_page(False)
        super().do_HEAD()

    def action(self):
        """(name, action) if this request is for /<name>/_run/<action>, else None."""
        parts = urllib.parse.urlsplit(self.path).path.split("/")
        if len(parts) == 4 and parts[2] == "_run":
            return parts[1], parts[3]
        return None

    def send_json(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def run_state(self, key):
        run = RUNS.get(key)
        if not run:
            return {"running": False, "line": "", "code": None}
        return {"running": run["code"] is None, "line": run["line"], "code": run["code"]}

    def inbox(self):
        """(name, path) if this request is for /<name>/_inbox of a listed name, else None."""
        parts = urllib.parse.urlsplit(self.path).path.split("/")
        if len(parts) == 3 and parts[2] == "_inbox" and parts[1] in INBOXES:
            return parts[1], HERE / INBOXES[parts[1]]
        return None

    def messages(self):
        """The orchestrator messages file if this request is for /<name>/_messages of a listed name, else None."""
        parts = urllib.parse.urlsplit(self.path).path.split("/")
        if len(parts) == 3 and parts[2] == "_messages" and parts[1] in MESSAGES:
            return HERE / MESSAGES[parts[1]]
        return None

    def post_messages(self, path):
        if not self.headers.get("X-Maps-Run"):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return self.send_error(400)
        if size > INBOX_MAX:
            return self.send_error(413)
        try:
            obj = json.loads(self.rfile.read(size).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return self.send_error(400, "not JSON")
        if not isinstance(obj, dict):
            return self.send_error(400, "not a JSON object")
        tools_dir = str(HERE / "trainworld" / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import tell
        op = obj.get("op")
        try:
            with MESSAGES_LOCK:
                if op == "read" and isinstance(obj.get("id"), str) and obj["id"]:
                    _, missing = tell.mark_read(path, [obj["id"]], by="anita")
                    if missing:
                        return self.send_error(404, "unknown message id")
                elif op == "read-all":
                    ids = obj.get("ids")
                    if ids is not None and (not isinstance(ids, list) or not all(isinstance(x, str) for x in ids)):
                        return self.send_error(400, "ids must be a list of strings")
                    tell.mark_read(path, ids, by="anita")
                else:
                    return self.send_error(400, "unknown op")
                state = tell.state(path)
        except RuntimeError:
            return self.send_error(503, "messages file is locked")
        self.send_json(200, state)

    def post_inbox(self, name, path):
        if not self.headers.get("X-Maps-Run"):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return self.send_error(400)
        if size > INBOX_MAX:
            return self.send_error(413)
        try:
            obj = json.loads(self.rfile.read(size).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return self.send_error(400, "not JSON")
        if not isinstance(obj, dict) or not obj:
            return self.send_error(400, "not a JSON object")
        with INBOX_LOCK:
            stored = inbox_append(path, obj)
        try:
            ann = inbox_announcer(name)
            if ann is not None:
                ann.posted(stored)
        except Exception as e:  # noqa: BLE001 (a broken board import must never break the maps server)
            print(f"inbox announce failed for {name} ({type(e).__name__}: {e})", flush=True)
        self.send_json(200, stored)

    def pad(self):
        """The pad file if this request is for /<name>/_pad of a listed name, else None."""
        parts = urllib.parse.urlsplit(self.path).path.split("/")
        if len(parts) == 3 and parts[2] == "_pad" and parts[1] in PADS:
            return HERE / PADS[parts[1]]
        if len(parts) == 3 and parts[2] == "_roadmap" and parts[1] in ROADMAPS:
            return HERE / ROADMAPS[parts[1]]
        return None

    def image(self):
        """True if this request is for /<name>/_img/... of a listed name (answered here, file or 404)."""
        parts = urllib.parse.urlsplit(self.path).path.split("/")
        if len(parts) < 4 or parts[2] != "_img" or parts[1] not in IMAGES:
            return False
        base = (HERE / IMAGES[parts[1]]).resolve()
        rel = urllib.parse.unquote("/".join(parts[3:]))
        try:
            path = (base / rel).resolve()
        except (OSError, ValueError):
            path = None
        kind = IMAGE_TYPES.get(path.suffix.lower()) if path else None
        if not kind or base not in path.parents or not path.is_file():
            self.send_error(404)
            return True
        try:
            body = path.read_bytes()
        except OSError:
            self.send_error(404)
            return True
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return True

    def post_paste(self, name):
        if not self.headers.get("X-Maps-Run"):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return self.send_error(400)
        if size <= 0:
            return self.send_error(400)
        if size > PASTE_MAX:
            return self.send_error(413)
        data = self.rfile.read(size)
        ext = None
        for head, tag, e in PASTE_KINDS:
            if data.startswith(head) and (tag is None or data[8:12] == tag):
                ext = e
        if not ext:
            return self.send_error(415, "png, jpeg or webp only")
        folder = HERE / PASTES[name]
        folder.mkdir(parents=True, exist_ok=True)
        stem = time.strftime("%Y%m%d-%H%M%S") + "-" + os.urandom(2).hex()
        (folder / (stem + ext)).write_bytes(data)
        self.send_json(200, {"path": PASTES[name] + "/" + stem + ext})

    def changelog(self):
        """(path, the names of the lists there are) if this request is for a list of /<name>/_changelog, else None."""
        url = urllib.parse.urlsplit(self.path)
        parts = url.path.split("/")
        if len(parts) != 3 or parts[2] != "_changelog" or parts[1] not in CHANGELOGS:
            return None
        files = CHANGELOGS[parts[1]]
        lists = [n for n, f in files.items() if n == "next" or (HERE / f).is_file()]     # next.json is made by its first item
        want = urllib.parse.parse_qs(url.query).get("list", ["next"])[0]
        return (HERE / files[want], lists) if want in lists else None

    def post_changelog(self, path):
        sys.path.insert(0, str(HERE / "trainworld" / "tools"))
        import changelog
        if not self.headers.get("X-Maps-Run"):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length") or 0)
            if size > INBOX_MAX:
                return self.send_error(413)
            obj = json.loads(self.rfile.read(size).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return self.send_error(400, "not JSON")
        if isinstance(obj, dict) and obj.get("op") == "line":
            try:
                return self.send_json(200, {"line": changelog.set_line(str(obj.get("line") or ""), str(path))})
            except ValueError as e:
                return self.send_error(400, str(e))
            except RuntimeError:
                return self.send_error(503, "changelog is locked")
        if isinstance(obj, dict) and obj.get("op") == "group":
            try:
                item = changelog.add_item(str(obj.get("text") or ""), None, "Anita", str(path), area=obj.get("area"),
                                          fix=bool(obj.get("fix")), group=True)
            except ValueError as e:
                return self.send_error(400, str(e))
            except RuntimeError:
                return self.send_error(503, "changelog is locked")
            changelog.mark_changes([item], path)
            return self.send_json(200, item)
        if isinstance(obj, dict) and obj.get("op") == "move" and isinstance(obj.get("id"), str):
            pass
        elif not isinstance(obj, dict) or not isinstance(obj.get("id"), str) or not isinstance(obj.get("rev"), int):
            return self.send_error(400, "need id and rev")
        if obj.get("op") == "move":
            try:
                code = changelog.move_item(str(obj.get("id")), obj.get("before"), str(path),
                                            obj["under"] if "under" in obj else changelog.KEEP)
            except RuntimeError:
                return self.send_error(503, "changelog is locked")
            if code != 200:
                return self.send_error(code)
            return self.send_json(200, {"ok": True})
        fields = {k: obj[k] for k in ("edited", "hidden", "highlight", "area", "fix", "parent", "collapsed") if k in obj}
        try:
            if obj.get("op") == "delete":
                code, item = changelog.delete_group(obj["id"], obj["rev"], str(path))
            else:
                code, item = changelog.update_item(obj["id"], fields, obj["rev"], str(path))
        except ValueError as e:
            return self.send_error(400, str(e))
        except RuntimeError:
            return self.send_error(503, "changelog is locked")
        if code in (400, 404):
            return self.send_error(code)
        changelog.mark_changes([item], path)
        self.send_json(code, item)

    def do_PUT(self):
        path = self.pad()
        if not path:
            return self.send_error(404)
        if not self.headers.get("X-Maps-Run"):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return self.send_error(400)
        if size > PAD_MAX:
            return self.send_error(413)
        try:
            obj = json.loads(self.rfile.read(size).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return self.send_error(400, "not JSON")
        if not isinstance(obj, dict) or not isinstance(obj.get("text"), str) or not isinstance(obj.get("version"), int):
            return self.send_error(400, "need text and version")
        if len(obj["text"].encode("utf-8")) > PAD_MAX:
            return self.send_error(413)
        if self.path.split("?")[0].endswith("/_roadmap"):
            try:
                json.loads(obj["text"])
            except ValueError:
                return self.send_error(400, "the roadmap is not JSON")
        with PAD_LOCK:
            cur = pad_state(path)
            if cur["version"] != obj["version"]:
                return self.send_json(409, cur)
            self.send_json(200, pad_write(path, obj["text"]))

    def do_POST(self):
        parts = urllib.parse.urlsplit(self.path).path.split("/")
        if len(parts) == 3 and parts[2] == "_ask" and parts[1] in HELPERS:
            if not self.headers.get("X-Maps-Run"):
                return self.send_error(403)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 65536:
                    return self.send_error(413)
                request = json.loads(self.rfile.read(size))
            except ValueError:
                return self.send_error(400)
            try:
                reply = ask(parts[1], request)
            except (OSError, ValueError):
                return self.send_json(502, {"error": "Helper stopped. Try again."})
            return self.send_json(200, reply)
        if len(parts) == 3 and parts[2] == "_paste" and parts[1] in PASTES:
            return self.post_paste(parts[1])
        found = self.changelog()
        if found:
            return self.post_changelog(found[0])
        path = self.messages()
        if path:
            return self.post_messages(path)
        box = self.inbox()
        if box:
            return self.post_inbox(*box)
        key = self.action()
        if key not in ACTIONS:
            return self.send_error(404)
        if not self.headers.get("X-Maps-Run"):
            return self.send_error(403)
        with RUNS_LOCK:
            run = RUNS.get(key)
            if not run or run["code"] is not None:
                proc = subprocess.Popen(
                    [sys.executable, "-u", str(HERE / ACTIONS[key])], cwd=HERE,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                    text=True, encoding="utf-8", errors="replace",
                    # no console window on her screen: restart_serve.py starts this server detached
                    creationflags=0x08000000 if os.name == "nt" else 0)
                run = RUNS[key] = {"proc": proc, "line": "starting", "code": None}
                threading.Thread(target=follow, args=(run,), daemon=True).start()
            state = self.run_state(key)
        self.send_json(202, state)

    def do_GET(self):
        if urllib.parse.urlsplit(self.path).path == "/":
            return self.send_front_page(True)
        if self.image():
            return
        found = self.changelog()
        if found:
            sys.path.insert(0, str(HERE / "trainworld" / "tools"))
            import changelog
            return self.send_json(200, {**changelog.state(str(found[0])), "lists": found[1]})
        path = self.pad()
        if path:
            with PAD_LOCK:
                state = pad_state(path)
            return self.send_json(200, state)
        path = self.messages()
        if path:
            tools_dir = str(HERE / "trainworld" / "tools")
            if tools_dir not in sys.path:
                sys.path.insert(0, tools_dir)
            import tell
            with MESSAGES_LOCK:
                state = tell.state(path)
            return self.send_json(200, state)
        box = self.inbox()
        if box:
            with INBOX_LOCK:
                state = inbox_state(box[1])
            return self.send_json(200, state)
        key = self.action()
        if key in ACTIONS:
            with RUNS_LOCK:
                state = self.run_state(key)
            return self.send_json(200, state)
        rng = self.headers.get("Range")
        if rng and self.serve_range(rng):
            return
        super().do_GET()

    def serve_range(self, rng):
        m = RANGE.match(rng.strip())
        if not m:
            return False
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            return False
        size = os.path.getsize(path)
        lo, hi = m.group(1), m.group(2)
        if lo == "" and hi == "":
            return False
        if lo == "":                       # bytes=-N, the last N bytes
            start, end = max(0, size - int(hi)), size - 1
        else:
            start = int(lo)
            end = min(int(hi), size - 1) if hi else size - 1
        if start > end or start >= size:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return True
        with open(path, "rb") as f:
            f.seek(start)
            body = f.read(end - start + 1)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return True

    def end_headers(self):
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):
        pass


def follow(run):
    """Keep the latest output line of a started script, then its exit code."""
    for line in run["proc"].stdout:
        if line.strip():
            run["line"] = line.strip()
    code = run["proc"].wait()
    with RUNS_LOCK:
        run["code"] = code


HISTORY_SCRIPT = HERE / "trainworld" / "board" / "history.py"
WATCH_SCRIPT = HERE / "trainworld" / "board" / "watch.py"


def script_loop(script, args, every, timeout):
    """Run a trainworld script every `every` seconds with no window; a failure or timeout waits for the next run.
    history.py record counts the board's open tasks (T-3504); watch.py tick is the board watch (T-6038)."""
    while True:
        if script.exists():
            try:
                subprocess.run([sys.executable, str(script), *args], cwd=str(HERE), timeout=timeout,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except (OSError, subprocess.SubprocessError):
                pass
        time.sleep(every)


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    # Windows refuses (not delays) connections past a full backlog; the default 5 lost 60% of
    # a 200-connection burst, as when a game opens many packs and tiles at once (trainworld T-490).
    request_queue_size = 128
    # On Windows SO_REUSEADDR lets a second serve.py bind 8800 beside the first, and requests
    # then go to either one at random; without it the second exits with "port is taken".
    allow_reuse_address = sys.platform != "win32"

    def handle_error(self, request, client_address):
        # The browser drops tile requests it no longer needs whenever the map moves;
        # on Windows each one would otherwise print a ConnectionAbortedError traceback.
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def cmd_list():
    maps = load()
    if not maps:
        print("nothing registered")
    for name, folder, about in maps:
        print(f"{name:16} {folder:24} {about}")


def cmd_add(name, folder, about=""):
    if not NAME.match(name):
        sys.exit(f"name {name!r}: lowercase letters, digits, - and _ only")
    folder = folder.replace("\\", "/").strip("/")
    if not (HERE / folder / "index.html").is_file():
        sys.exit(f"no index.html in {HERE / folder}")
    with Locked():
        maps = [m for m in load() if m[0] != name]
        maps.append((name, folder, about))
        save(maps)
    print(f"registered {name} -> {folder}  (http://localhost:{PORT}/{name}/)")


def cmd_remove(name):
    with Locked():
        maps = load()
        kept = [m for m in maps if m[0] != name]
        if len(kept) == len(maps):
            sys.exit(f"{name} is not registered")
        save(kept)
    print(f"removed {name}")


def cmd_hide(name, hide=True):
    with Locked():
        maps = load()
        if name not in {m[0] for m in maps}:
            sys.exit(f"{name} is not registered")
        hidden = hidden_names()
        hidden = hidden | {name} if hide else hidden - {name}
        save(maps, hidden)
    print(f"{name} {'left off' if hide else 'back on'} the front page (still served)")


def serve(port):
    try:
        httpd = Server(("127.0.0.1", port), Handler)
    except OSError as e:
        sys.exit(f"port {port} is taken ({e.strerror}); is serve.py already running? "
                 f"Or pick another: python serve.py {port + 1}")
    global PORT
    PORT = port
    threading.Thread(target=script_loop, args=(HISTORY_SCRIPT, ["record"], 300, 120), daemon=True).start()
    if port == 8800:  # one board watch: a second server on another port never sends twice
        threading.Thread(target=script_loop, args=(WATCH_SCRIPT, ["tick"], 60, 1800), daemon=True).start()
    for name in INBOX_ANNOUNCE:
        try:
            ann = inbox_announcer(name)
            if ann is not None:
                ann.started()
        except Exception as e:  # noqa: BLE001 (a broken trainworld import must never stop the maps server)
            print(f"inbox start announce failed for {name} ({type(e).__name__}: {e})", flush=True)
    with httpd:
        print(f"maps at http://localhost:{port}/  (ctrl-c to stop)", flush=True)
        for name, _, _ in load():
            print(f"  http://localhost:{port}/{name}/", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    args = sys.argv[1:]
    if not args:
        return serve(PORT)
    if args[0].isdigit() and len(args) == 1:
        return serve(int(args[0]))
    if args[0] == "list" and len(args) == 1:
        return cmd_list()
    if args[0] == "add" and len(args) in (3, 4):
        return cmd_add(*args[1:])
    if args[0] == "remove" and len(args) == 2:
        return cmd_remove(args[1])
    if args[0] in ("hide", "show") and len(args) == 2:
        return cmd_hide(args[1], args[0] == "hide")
    sys.exit(__doc__)


if __name__ == "__main__":
    main()
