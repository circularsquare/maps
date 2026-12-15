"""Keep step code separate from the live, scratch or staged tree it writes."""
import ast
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import sys
from pathlib import Path, PurePath

import built_dirs
from run_commit import OUTPUTS

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
REAL = HERE.parent


def _norm(p):
    return os.path.normcase(os.path.normpath(str(p)))


def run_main(modname, args):
    """A pipeline script's `if __name__ == "__main__":` block, run in its already imported (and,
    with --root, redirected) module, with sys.argv as the script would see it."""
    spec = importlib.util.find_spec(modname)
    if not spec or not spec.origin:
        raise SystemExit(f"{modname}: no script")
    tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8-sig"))  # market_drives.py starts with a BOM
    blocks = [n for n in tree.body if isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
              and isinstance(n.test.left, ast.Name) and n.test.left.id == "__name__"]
    if not blocks:
        raise SystemExit(f"{modname}: no __main__ block")
    # An unguarded script can write on import, so refuse it before loading it.
    m = importlib.import_module(modname)
    sys.argv = [m.__file__] + list(args)
    exec(compile(ast.Module(body=blocks[-1].body, type_ignores=[]), m.__file__, "exec"), m.__dict__)


class Redirect:
    """Rewrite module constants and function defaults so runtime joins and tracked outputs use the selected tree."""
    KEEP = {("osm_units", "PACKS")}  # the real packs, which a new outline is cut along

    def __init__(self, root):
        self.root = os.path.normpath(str(root))
        self.rootn = _norm(root)
        r = os.path.normpath(str(REAL))
        self.real = _norm(r)
        self.prefixes = [(_norm(os.path.join(r, *p.split("/"))), os.path.join(self.root, *p.split("/")))
                         for p in ("data/packs", "data/work", built_dirs.RES9, built_dirs.PAIRS,
                                   "app", *OUTPUTS)]
        # A cached tree has live sibling links, but its parent is a cache, not the maps checkout.
        self.maps = (REAL / "tools").resolve().parents[1]
        self.parent = _norm(REAL.parent)
        self.artifacts = _norm(REAL.parent / "artifacts")
        self.code = [_norm(HERE), _norm(REAL / "checks")]

    def value(self, v):
        if isinstance(v, (str, PurePath)) and len(str(v)) >= len(self.parent):
            o = os.path.normpath(str(v))
            s = os.path.normcase(o)
            new = None
            if s == self.rootn or s.startswith(self.rootn + os.sep):
                return v  # already in the scratch tree (a scratch tree inside data/work, say)
            if s in (self.parent, self.artifacts) or s.startswith(self.artifacts + os.sep):
                new = str(self.maps) + o[len(self.parent):]
            elif s == self.real:
                new = self.root
            else:
                for src, dst in self.prefixes:
                    if s == src or s.startswith(src + os.sep):
                        new = dst + o[len(src):]
                        break
            if new is not None:
                return type(v)(new) if isinstance(v, PurePath) else new
        elif isinstance(v, tuple):
            return tuple(self.value(x) for x in v)
        return v

    def module(self, m):
        for k, v in list(vars(m).items()):
            if k.startswith("__") or (m.__name__, k) in self.KEEP:
                continue
            if callable(v) and getattr(v, "__module__", None) == m.__name__ and hasattr(v, "__defaults__"):
                if v.__defaults__:
                    v.__defaults__ = self.value(v.__defaults__)
                if v.__kwdefaults__:
                    v.__kwdefaults__ = {a: self.value(x) for a, x in v.__kwdefaults__.items()}
                continue
            nv = self.value(v)
            if nv is not v:
                setattr(m, k, nv)
        if m.__name__ == "intercity" and isinstance(getattr(m, "REGISTRY", None), dict):
            m.REGISTRY = json.loads((Path(self.root) / "app/src/game/registry.json").read_text(encoding="utf-8"))

    def ours(self, origin):
        o = _norm(origin)
        return any(o.startswith(c + os.sep) for c in self.code)

    def install(self):
        red = self

        class Finder(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path, target=None):
                spec = importlib.machinery.PathFinder.find_spec(name, path)
                if spec is None or not spec.origin or not red.ours(spec.origin) or spec.loader is None:
                    return None
                run = spec.loader.exec_module

                def exec_module(module, run=run):
                    run(module)
                    red.module(module)
                spec.loader.exec_module = exec_module
                return spec
        sys.meta_path.insert(0, Finder())
        for name, m in list(sys.modules.items()):
            if name != "__main__" and getattr(m, "__file__", None) and self.ours(m.__file__):
                self.module(m)
