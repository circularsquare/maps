"""Disposable results shared across joins. Replace files because solve stages can hard-link them."""
import hashlib
import os
import pickle
from pathlib import Path

import numpy as np
import pyogrio
import pyproj
import scipy
import shapely

import shared_lock


def code_version(*files):
    versions = (shapely.__version__, shapely.geos_version, np.__version__, scipy.__version__,
                pyproj.__version__, pyogrio.__version__, pyogrio.__gdal_version__)
    h = hashlib.sha256(repr(versions).encode())
    for path in files:
        h.update(Path(path).read_bytes())
    return h.hexdigest()


def file_stamp(path):
    st = os.stat(path)
    return f"{st.st_size}-{st.st_mtime_ns}"


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=4)
    shared_lock.replace_atomic(tmp, path)


def undump(path):
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def load_stamped(path, stamp, key):
    cache = undump(path)
    if not isinstance(cache, dict) or not isinstance(cache.get(key), dict):
        return None
    if cache.get("stamp") != stamp:
        return None
    return cache[key]
