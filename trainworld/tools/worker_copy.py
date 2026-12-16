"""Copy a file or folder to a new name in an existing folder with the worker's guarded Python."""
import argparse
import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path

import twpaths
import worker_allowlist


def copy(source, destination):
    if not (getattr(sys, "tw_write_guard", False) and twpaths.worker_run() and twpaths.worker_tree()):
        raise PermissionError("run worker_copy.py as a worker with the guarded venv Python")
    tree = Path(twpaths.worker_tree()).resolve(strict=True)
    temp = Path(tempfile.gettempdir()).resolve(strict=True)
    roots = (tree, twpaths.scratch(tree), temp)
    resolved_source = source.resolve(strict=True)
    if not resolved_source.is_relative_to(twpaths.maps().resolve(strict=True)) and not resolved_source.is_relative_to(temp):
        raise PermissionError(f"source outside maps and temp: {source}")

    def check(path):
        # Windows can interpret a new name as a stream on an existing file or a device.
        if ":" in path.name or path.is_reserved() or path.name.endswith((" ", ".")):
            raise ValueError(f"expected a regular destination name: {path}")
        if path.is_relative_to(tree) and worker_allowlist.protected_path(str(path.relative_to(tree))):
            raise PermissionError(f"protected worker path: {path}")
        if not any(root in path.parents for root in roots):
            raise PermissionError(f"outside your tree, scratch and temp: {path}")

    def create(src, dst):
        # The audit hook doesn't check mkdir and allows some shared files for other tools.
        check(dst)
        info = src.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"cannot copy a link or junction: {src}")
        if stat.S_ISDIR(info.st_mode):
            dst.mkdir()
            for child in src.iterdir():
                create(child, dst / child.name)
        elif stat.S_ISREG(info.st_mode):
            with src.open("rb") as reader, dst.open("xb") as writer:
                shutil.copyfileobj(reader, writer)
        else:
            raise ValueError(f"expected a regular file or folder: {src}")

    # Check the spelling too, so even the route through the shared artifacts junction is refused.
    destination = Path(os.path.abspath(destination))
    check(destination)
    target = destination.parent.resolve(strict=True) / destination.name
    if resolved_source in target.parents:
        raise ValueError("destination is inside the source folder")
    create(source, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("new_dest", type=Path)
    args = parser.parse_args()
    try:
        copy(args.source, args.new_dest)
    except (OSError, ValueError) as error:
        parser.error(str(error))
