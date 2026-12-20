"""Scan a drive and write data.js for the diskmap treemap page (index.html).

    python diskmap/scan.py            # scans C:\
    python diskmap/scan.py D:\        # another drive or folder

Sizes are actual bytes on disk (using GetCompressedFileSizeW for sparse and compressed
files, falling back to logical st_size). Hard-linked files are counted once by (st_dev,
st_ino) in the first folder the scan meets them; later links add nothing to size and are
accumulated in each folder's "sh" (shared with other folders) byte total. Junctions and
symlinks are not followed, so nothing is counted twice through them. OneDrive files that
live only in the cloud take no disk and are left out of the boxes (their total is reported
separately). Folders Windows will not let us read show up as the "not readable" gap
between the drive's used space and the scan.
"""
import ctypes
from ctypes import wintypes
import heapq
import json
import msvcrt
import os
import shutil
import stat
import sys
import time

KEEP_BYTES = 150 * 2**20   # a folder or file smaller than this is folded into "smaller items"
TOP_FILES = 300

REPARSE = stat.FILE_ATTRIBUTE_REPARSE_POINT
CLOUD_ONLY = 0x00400000 | 0x00040000 | 0x00001000  # recall on data access / on open, offline
SPARSE_OR_COMPRESSED = (
    getattr(stat, "FILE_ATTRIBUTE_SPARSE_FILE", 0x200)
    | getattr(stat, "FILE_ATTRIBUTE_COMPRESSED", 0x800)
)

HERE = os.path.dirname(os.path.abspath(__file__))

if os.name == "nt":
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _GetCompressedFileSizeW = _kernel32.GetCompressedFileSizeW
    _GetCompressedFileSizeW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
    _GetCompressedFileSizeW.restype = wintypes.DWORD
    _INVALID_FILE_SIZE = 0xFFFFFFFF
else:
    _GetCompressedFileSizeW = None


def disk_size(path, fallback):
    """Return actual bytes on disk via GetCompressedFileSizeW, falling back to fallback."""
    if _GetCompressedFileSizeW is None:
        return fallback
    hi = wintypes.DWORD(0)
    ctypes.set_last_error(0)
    lo = _GetCompressedFileSizeW(path, ctypes.byref(hi))
    if lo == _INVALID_FILE_SIZE and ctypes.get_last_error() != 0:
        return fallback
    return (hi.value << 32) | lo


class Scan:
    def __init__(self):
        self.dirs = 0
        self.files = 0
        self.denied = 0
        self.cloud_bytes = 0
        self.shared_bytes = 0
        self.shared_links = 0
        self.seen = {}  # (st_dev, st_ino) -> on-disk size for hard-linked files
        self.big = []  # min-heap of (size, path, mtime)
        self.t0 = time.time()
        self.last = 0

    def walk(self, path, name):
        """Return node dict {n, s, f, m, a, sh?, c?} for a directory.

        m is the newest change anywhere inside; a is the size-weighted average change time,
        so a folder of old data with one fresh file still reads as old. sh (omitted when 0)
        is bytes of hard links whose first copy was already counted elsewhere.
        """
        self.dirs += 1
        now = time.time()
        if now - self.last > 5:
            self.last = now
            print(f"  {now - self.t0:5.0f}s  {self.dirs:,} folders  {self.files:,} files  {path[:90]}",
                  flush=True)
        size = 0
        nfiles = 0
        shared = 0
        newest = 0.0
        wsum = 0.0  # sum of size * mtime
        kids = []
        small_s = 0
        small_f = 0
        small_n = 0
        small_w = 0.0
        small_sh = 0
        try:
            it = os.scandir(path)
        except OSError:
            self.denied += 1
            return {"n": name, "s": 0, "f": 0, "m": 0, "a": 0, "x": 1}
        with it:
            for e in it:
                try:
                    st = e.stat(follow_symlinks=False)
                except OSError:
                    continue
                attrs = getattr(st, "st_file_attributes", 0)
                if attrs & REPARSE:
                    continue  # junction, symlink, or other reparse point: don't follow or count
                if stat.S_ISDIR(st.st_mode):
                    child = self.walk(e.path, e.name)
                    size += child["s"]
                    nfiles += child["f"]
                    child_sh = child.get("sh", 0)
                    shared += child_sh
                    newest = max(newest, child["m"])
                    wsum += child["s"] * child["a"]
                    if child["s"] >= KEEP_BYTES:
                        kids.append(child)
                    else:
                        small_s += child["s"]
                        small_f += child["f"]
                        small_w += child["s"] * child["a"]
                        small_sh += child_sh
                        small_n += 1
                else:
                    if attrs & CLOUD_ONLY:
                        self.cloud_bytes += st.st_size
                        continue
                    try:
                        lst = os.lstat(e.path)
                    except OSError:
                        lst = st
                    fid = (lst.st_dev, lst.st_ino) if lst.st_ino else None
                    if fid is not None and fid in self.seen:
                        s = self.seen[fid]
                        self.shared_links += 1
                        self.shared_bytes += s
                        shared += s
                        continue
                    s = (disk_size(e.path, st.st_size)
                         if (st.st_size and (attrs & SPARSE_OR_COMPRESSED)) else st.st_size)
                    if fid is not None and lst.st_nlink != 1:
                        self.seen[fid] = s
                    self.files += 1
                    size += s
                    nfiles += 1
                    newest = max(newest, st.st_mtime)
                    wsum += s * st.st_mtime
                    if len(self.big) < TOP_FILES:
                        heapq.heappush(self.big, (s, e.path, st.st_mtime))
                    elif s > self.big[0][0]:
                        heapq.heapreplace(self.big, (s, e.path, st.st_mtime))
                    if s >= KEEP_BYTES:
                        kids.append({"n": e.name, "s": s, "f": 1, "m": int(st.st_mtime),
                                     "a": int(st.st_mtime), "file": 1})
                    else:
                        small_s += s
                        small_f += 1
                        small_w += s * st.st_mtime
                        small_n += 1
        if kids and small_s:
            rest = {"n": f"{small_n:,} smaller items", "s": small_s, "f": small_f,
                    "m": 0, "a": int(small_w / small_s), "rest": 1}
            if small_sh:
                rest["sh"] = small_sh
            kids.append(rest)
        node = {"n": name, "s": size, "f": nfiles, "m": int(newest),
                "a": int(wsum / size) if size else 0}
        if shared:
            node["sh"] = shared
        if kids:
            node["c"] = sorted(kids, key=lambda k: -k["s"])
        return node


def lock_or_exit():
    """Hold an OS lock on scan.lock for the life of the process (dropped when it dies).

    Two scans writing data.js at once once left a file with a character missing, which
    broke the page, so a second scan refuses to start.
    """
    f = open(os.path.join(HERE, "scan.lock"), "a+")
    try:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        sys.exit("Another scan is already running (diskmap/scan.lock is held); not starting a second one.")
    return f


def main():
    lockfile = lock_or_exit()  # noqa: F841  (kept open on purpose)
    root = sys.argv[1] if len(sys.argv) > 1 else "C:\\"
    root = os.path.abspath(root)
    sys.setrecursionlimit(20000)
    print(f"Scanning {root} ...", flush=True)
    sc = Scan()
    tree = sc.walk(root, root)
    du = shutil.disk_usage(root)
    scanned_bytes = tree["s"]
    gap = du.used - scanned_bytes
    if gap > KEEP_BYTES:
        tree.setdefault("c", []).append(
            {"n": "not readable (system, other users)", "s": gap, "f": 0, "m": 0, "a": 0, "gap": 1})
        tree["c"].sort(key=lambda k: -k["s"])
        tree["s"] += gap
    out = {
        "root": root,
        "scanned": int(time.time()),
        "seconds": round(time.time() - sc.t0),
        "disk": {"total": du.total, "used": du.used, "free": du.free},
        "scannedBytes": scanned_bytes,
        "sharedBytes": sc.shared_bytes,
        "sharedLinks": sc.shared_links,
        "cloudOnly": sc.cloud_bytes,
        "denied": sc.denied,
        "files": sc.files,
        "dirs": sc.dirs,
        "tree": tree,
        "big": [{"p": p, "s": s, "m": int(m)} for s, p, m in sorted(sc.big, reverse=True)],
    }
    dest = os.path.join(HERE, "data.js")
    tmp = f"{dest}.{os.getpid()}.tmp"  # own name, so no other writer can share it
    prefix = "window.DISK = "
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(prefix)
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        f.write(";\n")
    # read it back before it replaces the good file: a bad write must never reach the page
    try:
        with open(tmp, encoding="utf-8") as f:
            text = f.read()
        assert text.startswith(prefix) and text.endswith(";\n")
        if json.loads(text[len(prefix):-2]) != out:
            raise ValueError("read-back differs from what was scanned")
    except Exception:
        os.remove(tmp)
        raise
    os.replace(tmp, dest)
    gb = 2**30
    print(f"Done in {out['seconds']}s: {sc.files:,} files, {sc.dirs:,} folders, "
          f"{tree['s'] / gb:.1f} GB in the diagram, {gap / gb:.1f} GB not readable, "
          f"{sc.shared_bytes / gb:.1f} GB shared links ({sc.shared_links:,}), "
          f"{sc.cloud_bytes / gb:.1f} GB cloud-only, {sc.denied:,} folders refused. Wrote {dest}")


if __name__ == "__main__":
    main()
