"""Where the shared folders are (T-5715). Every tool asks here at the moment of use and keeps no answer in a module
global, so a test's own root reaches every tool whatever imported it first.

    twpaths.maps()   the main checkout's maps root, also from a worktree or .tw-snap: cores.json, venv, artifacts, trees
    twpaths.main()   maps()/trainworld, the main tree: TASKS.md, notes/, the queue, the board
    twpaths.data()   main()/data, the shared data folder
    twpaths.tree()   the trainworld/ of the checkout this file is in (a worker's own tree)

One override: TW_TEST_ROOT=<a maps-shaped folder> stands in for the maps root, in child processes too (testroot.make()
sets it). Without it, Refused is raised instead of handing out the real tree
  - while a test runs (testroot.make() was called, or the process is a unittest or pytest run): every path;
  - in a worker run (TW_WORKER_RUN, set by the runners): main() and data(). A worker's tools use its own tree; the
    ledger, venv and artifacts under maps() are shared by design.

The write guard (T-5727): every start of the venv's Python, -I too, loads the main tree's copy of this file through
tw_write_guard.pth in the venv's site-packages and calls guard(), an audit hook refusing (PermissionError) a delete,
rename, link, truncate or write-open outside writable(). Python only:
node, git and cmd are not checked. The same hook starts scratch and planning scripts at idle priority (lower_probe).
TW_WORKER_RUN and TW_WORKER_TREE are read at import and stay set (worker_run()).

    venv/Scripts/python.exe trainworld/tools/twpaths.py install    writes the .pth (once per venv)

Standard library only (cores.py imports it, and it loads before any package).
"""
import _thread
import os
import sys
from pathlib import Path

OVERRIDE = "TW_TEST_ROOT"
_TESTING = False   # testroot.make() was called in this process: never the real tree again, even if the env var goes
WORKER_TREE = "TW_WORKER_TREE"   # the runners set it beside TW_WORKER_RUN: the worker's tree, the only one it may write
SANDBOXED_RUN = "TW_SANDBOXED_RUN"   # set by codex_agent.py so cores.py#Locked can name the fix on sandbox EACCES
WORKER_QUESTION = "TW_WORKER_QUESTION"
WORKER_DIAGNOSIS = "TW_WORKER_DIAGNOSIS"
WORKER_REVIEW = "TW_WORKER_REVIEW_PENDING"
WORKER_DELIVERED = "TW_WORKER_DELIVERED"
WORKER_FLAGS = ("TW_WORKER_WARNED", WORKER_QUESTION, WORKER_DELIVERED)   # files the runner names for the worker's tools to write
# Latched at import like _TESTING (T-5743): a worker's Python that clears the variables stays a worker run.
_WORKER_RUN = os.environ.get("TW_WORKER_RUN", "")
_WORKER_TREE = os.environ.get(WORKER_TREE, "")
_WORKER_DIAGNOSIS = os.environ.get(WORKER_DIAGNOSIS)
# Edited in the main tree only (the orchestrator lands them), and the agents' settings folders (gemini_agent.PROTECTED).
BOOKKEEPING_FILES = (
    "trainworld/TASKS.md", "trainworld/DECISIONS.md", "trainworld/ARCHIVE.md", "trainworld/ARCHIVE-to-2026-10-19.md",
    "trainworld/LINES.md", "trainworld/GOALS.md", "trainworld/TODO.md", "trainworld/notes/handoff.md", "trainworld/notes/asks.json",
    "trainworld/CLAUDE.md", "CLAUDE.md", "GEMINI.md",
)
BOOKKEEPING = (*BOOKKEEPING_FILES, ".agents", ".claude", ".codex", ".git")
# What a worker's Python writes in its tree's git dir (agent_cargo.py): never config.worktree, hooks or the index, which
# git would act on in the orchestrator's own runs.
GIT_DIR_FILES = ("tw-sim-tested", "tw-sim-checked", "tw-test-record.jsonl")


class Refused(RuntimeError):
    pass


def _real_tree():
    return Path(os.path.realpath(__file__)).parents[1]


def git_dir(checkout):
    try:   # a worktree's .git is a file: "gitdir: <maps>/.git/worktrees/<name>"
        line = next(l for l in (checkout / ".git").read_text(encoding="utf-8").splitlines() if l.startswith("gitdir:"))
        return Path(os.path.abspath(line[7:].strip()))
    except (OSError, StopIteration):
        return checkout / ".git"


def _real_maps():
    tree = _real_tree().parent
    git = git_dir(tree)
    return git.parents[2] if git.parent.name == "worktrees" else tree


def in_test():
    # python -m unittest runs <Lib>/unittest/__main__.py as __main__ (argv[0] that path, or "python -m unittest" once
    # unittest.main rewrites it); "unittest" in sys.modules would not do: matplotlib imports it in world_plan.py
    argv0 = sys.argv[0] if sys.argv else ""
    spec = getattr(sys.modules.get("__main__"), "__spec__", None)
    return (_TESTING or "pytest" in sys.modules or os.path.basename(argv0).startswith("test_") or "unittest" in argv0
            or getattr(spec, "name", "").startswith("unittest"))


def mark_test(root):
    """testroot.make(): root (a maps-shaped folder) stands in for the maps root here and in every child process."""
    global _TESTING
    _TESTING = True
    os.environ[OVERRIDE] = str(Path(os.path.abspath(root)))


def _over(what):
    over = os.environ.get(OVERRIDE)
    if over:
        return Path(os.path.abspath(over))
    if in_test():
        raise Refused(f"a test asked for the real {what}: call testroot.make(self) in its setUp")
    return None


def worker_run():
    """The worker run this process is part of (TW_WORKER_RUN, latched), or ""."""
    return _WORKER_RUN or os.environ.get("TW_WORKER_RUN", "")


def worker_diagnosis():
    return bool(_WORKER_DIAGNOSIS or os.environ.get(WORKER_DIAGNOSIS))


def worker_tree():
    """The worker's own tree (TW_WORKER_TREE, latched), or ""."""
    return _WORKER_TREE or os.environ.get(WORKER_TREE, "")


def _root(what, worker_ok):
    over = _over(what)
    if over:
        return over
    if not worker_ok and worker_run():
        raise Refused(f"a worker run asked for the main tree's {what}: a worker's tools use its own tree")
    return _real_maps()


def maps():
    return _root("maps root", worker_ok=True)


def wasm_store():
    return maps() / ".tw-snap-target" / "wasm-store"


def main():
    return _root("trainworld folder", worker_ok=False) / "trainworld"


def data():
    return _root("data folder", worker_ok=False) / "trainworld" / "data"


def tree():
    over = _over("tree")
    return over / "trainworld" if over else _real_tree()


def is_main(path):
    """True when path is the real main tree's trainworld/ (refuses nothing: a comparison hands out no path)."""
    return os.path.normcase(os.path.abspath(path)) == os.path.normcase(str(_real_maps() / "trainworld"))


def dedupe_path(env, *prepend):
    """Deduplicate PATH in env (case- and slash-insensitive, first copy kept) so nested shells stay under cmd's limit."""
    seen = {}
    for raw in filter(None, (*prepend, *(env.pop(k) for k in list(env) if k.upper() == "PATH"))):
        for e in raw.split(os.pathsep):
            if e:
                seen.setdefault(e.replace("\\", "/").rstrip("/").lower(), e)
    env["PATH"] = os.pathsep.join(seen.values())
    return env


def ledgers():
    """The shared core records: the ledger and its waiting list (cores.py), and the cores that checks and
    builds of trees from before T-7931 pinned themselves to (their tools still write it)."""
    m = maps()
    return {"cores": m / "cores.json", "waiting": m / "cores-waiting.json",
            "pins": m / "artifacts" / "trainworld" / "check-cores.json"}


SCRATCH = "artifacts/trainworld/scratch/"


def scratch(tree):
    """A worker's folder for the files it writes: artifacts/trainworld/scratch/<tree name>."""
    return maps() / SCRATCH / Path(tree).name


def lower_probe(script):
    """A scratch or notes/ script claims no cores, so it and all it starts run at idle priority, under the claimed builds."""
    path = os.path.abspath(script).replace("\\", "/").lower()
    if os.name == "nt" and ("/" + SCRATCH in path or "/trainworld/notes/" in path):
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x40)   # this process, IDLE_PRIORITY_CLASS


def _prefix(path, folder=True):
    p = os.path.normcase(os.path.realpath(path))
    return p.rstrip(os.sep) + os.sep if folder else p


def _tempdir():
    """tempfile.gettempdir(), worked out here the same way: the first candidate a probe file can be written in. The
    guard's hook may run inside gettempdir()'s own first call, which writes that probe while holding a lock, so asking
    tempfile (or importing it) from the hook deadlocks."""
    t = sys.modules.get("tempfile")
    if t is not None and getattr(t, "tempdir", None) is not None:   # settled, or set by the program
        return os.fsdecode(t.tempdir)
    dirs = [d for d in map(os.environ.get, ("TMPDIR", "TEMP", "TMP")) if d]
    if os.name == "nt":
        dirs += [os.path.expanduser(r"~\AppData\Local\Temp"), os.environ.get("SYSTEMROOT", "%SYSTEMROOT%") + r"\Temp",
                 r"c:\temp", r"c:\tmp", r"\temp", r"\tmp"]
    else:
        dirs += ["/tmp", "/var/tmp", "/usr/tmp"]
    try:
        dirs.append(os.getcwd())
    except OSError:
        dirs.append(os.curdir)
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL
    for name in ("O_NOFOLLOW", "O_NOINHERIT", "O_BINARY"):
        flags |= getattr(os, name, 0)
    for d in dirs:
        d = d if d == os.curdir else os.path.abspath(d)
        for _ in range(100):
            probe = os.path.join(d, "tw" + os.urandom(4).hex())
            try:
                fd = os.open(probe, flags, 0o600)
                try:
                    os.write(fd, b"blat")
                finally:
                    os.close(fd)
                    os.unlink(probe)
                return d
            except FileExistsError:
                pass
            except PermissionError:   # on Windows also a folder by that name
                if os.name == "nt" and os.path.isdir(d) and os.access(d, os.W_OK):
                    continue
                break
            except OSError:
                break
    raise FileNotFoundError(f"no usable temporary folder in {dirs}")


def writable():
    """Where this process may delete, rename or write, links resolved, as prefixes: a folder's ends in a separator, a
    file's does not, so the .tmp and .lock beside it pass too. None for anywhere.
      - a test process (in_test(), or a test root set, which children inherit): the temp folder only;
      - a worker run: the temp folder, its tree and agent_cargo's files in the tree's git dir, its scratch folder, the runner's flag files, the
        cores ledger, WASM store and the warm seed's lock and reader marks (agent_cargo.py);
      - anything else (the orchestrator, the pipeline, the board): None."""
    if os.environ.get(OVERRIDE) or in_test():
        return [_prefix(_tempdir())]
    if not worker_run():
        return None
    temp = [_prefix(_tempdir())]
    seed = maps() / ".tw-trees" / "_seed"
    files = [*ledgers().values(), seed / "seed.lock", *filter(None, map(os.environ.get, WORKER_FLAGS))]
    out = temp + [_prefix(f, folder=False) for f in files] + [_prefix(seed / "readers"), _prefix(wasm_store())]
    tree = worker_tree()
    if tree:
        out += [_prefix(tree), _prefix(scratch(tree))] + [_prefix(git_dir(Path(tree)) / f, folder=False) for f in GIT_DIR_FILES]
    return out


# os.replace reports as os.rename; a link's new name is its second argument
_ENTRY_EVENTS = ("os.remove", "os.rmdir", "os.rename", "shutil.rmtree", "os.link", "os.symlink")
_EVENTS = _ENTRY_EVENTS + ("os.truncate",)
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC


WRITE_REFUSED = "outside the folders this process may change"


def refusal(event, args, roots):
    """Why roots refuse this audit event, or None. A removed or renamed path is judged by its folder with
    links resolved and its own name kept, so removing a link in an own folder passes, while a written file is judged
    where its content lands."""
    if event == "open":
        if not args[2] & _WRITE_FLAGS:
            return None
        paths, entry = args[:1], False
    elif event == "os.truncate":
        paths, entry = args[:1], False
    elif event in _ENTRY_EVENTS:
        paths, entry = {"os.rename": args[:2], "os.link": args[1:2], "os.symlink": args[1:2]}.get(event, args[:1]), True
    else:
        return None
    for p in paths:
        if isinstance(p, int) or os.fsdecode(p) == os.devnull:   # an open file descriptor; subprocess's DEVNULL
            continue
        p = os.path.abspath(os.fsdecode(p))
        where = os.path.join(_prefix(os.path.dirname(p)), os.path.normcase(os.path.basename(p))) if entry \
            else _prefix(p, folder=False)
        if os.path.basename(os.path.dirname(where)) == "__pycache__":
            continue
        if not any(where.startswith(r) for r in roots):
            return f"{event} of {p}: {WRITE_REFUSED} (twpaths.writable(), T-5727)"
    return None


def safe_output(stream):
    # Redirected Windows logs can be cp1252 even when wasm-pack prints emoji.
    if getattr(stream, "errors", None) == "strict" and hasattr(stream, "reconfigure"):
        stream.reconfigure(errors="backslashreplace")


def guard():
    """Installs the audit hook; it asks writable() again only when the test or worker state changes. The hook imports
    nothing and takes no lock (it can run inside an import or inside tempfile), so writable() must not either."""
    safe_output(sys.stdout)
    seen = {"key": None, "roots": None, "busy": set()}   # busy: threads inside writable(), whose own writes pass

    def hook(event, args):
        if event == "cpython.run_file":   # before the script's first line, so no import or tempfile call is under way
            try:
                lower_probe(args[0])
            except Exception:   # an error here would stop the script, and the priority is only a courtesy
                pass
            return
        tid = _thread.get_ident()
        if tid in seen["busy"] or (not args[2] & _WRITE_FLAGS if event == "open"
                                                   else event not in _EVENTS):
            return
        key = (os.environ.get(OVERRIDE), worker_run(), worker_tree(), in_test())
        if key != seen["key"]:
            seen["busy"].add(tid)   # writable() probes the temp folder itself
            try:
                seen["roots"], seen["key"] = writable(), key
            finally:
                seen["busy"].discard(tid)
        why = seen["roots"] is not None and refusal(event, args, seen["roots"])
        if why:
            raise PermissionError(why)

    if not getattr(sys, "tw_write_guard", False):   # site.py on 3.9 venvs runs a .pth twice; a second hook would deadlock tempfile
        sys.tw_write_guard = True
        sys.addaudithook(hook)


def pth_line(src):
    """The .pth line loading src as its own module (a worker's tools still import their tree's twpaths) and calling
    guard(). Not importlib.util: it pulls in typing, 20 ms on every start."""
    return ("import types; m = types.ModuleType('tw_write_guard'); m.__file__ = %r; "
            "exec(compile(open(m.__file__, encoding='utf-8').read(), m.__file__, 'exec'), m.__dict__); m.guard()" % str(src))


def install():
    """tw_write_guard.pth in the running venv's site-packages: each start loads the main tree's copy of this file."""
    import sysconfig
    src = _real_maps() / "trainworld" / "tools" / "twpaths.py"
    pth = Path(sysconfig.get_paths()["purelib"]) / "tw_write_guard.pth"
    pth.write_text(pth_line(src) + "\n", encoding="utf-8")
    print(f"wrote {pth}: every start of {sys.executable} loads the write guard from {src}")


if __name__ == "__main__" and sys.argv[1:] == ["install"]:
    install()
