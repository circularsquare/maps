"""T-5883: a gated row's record of its ship verdict, so a row is gated once whatever ends a run later. A gate that ships
a pack sets its plan row `gated` with the verdict's time (`run.gated`), its warnings and the sha256 of the pack's .json
and .bin. The row is gated again only once those files change."""
import hashlib
from pathlib import Path

import shared_lock


def pack_sha(packs, cid):
    """The sha256 of a pack's .json and .bin; None for a file missing."""
    return {f"{ext}_sha256": hashlib.sha256(shared_lock.read_bytes(p)).hexdigest() if p.exists() else None
            for ext in ("json", "bin") for p in [Path(packs) / f"{cid}.{ext}"]}


def built_ok(packs, cid):
    return all((Path(packs) / f"{cid}{x}").exists() for x in (".json", ".bin", ".boundary.geojson", ".places.json"))


def built_record(packs, row, keep=False):
    """T-5931: the pack hash and build-input stamp of a built or parked row (`keep`: keep existing stamps if present)."""
    import simbin
    cid, run = row["id"], row.get("run") or {}
    sha = (run.get("built_sha") if keep else None) or (pack_sha(packs, cid) if built_ok(packs, cid) else None)
    on = (run.get("built_on") if keep else None) or (simbin.row_inputs(row) if sha else None)
    return {"built_sha": sha, "built_on": on}


def needs_build(row, packs):
    """Whether `row` must build (and download/read extracts) rather than go straight to the gate (T-5931): planned,
    pack missing on disk, built_sha missing (on a parked row), or build inputs changed since built_on. A pack whose
    bytes changed on disk (regate_changed, merge_cells --through --force) goes straight to the gate to be judged."""
    import simbin
    st, cid, run = row["status"], row["id"], row.get("run") or {}
    if st in ("gated", "shipped", "held"):
        return False
    if st == "planned" or not built_ok(packs, cid):
        return True
    on = run.get("built_on")
    if st == "parked":
        return not run.get("built_sha") or on != simbin.row_inputs(row)
    return bool(on) and on != simbin.row_inputs(row)


def record(packs, cid, when, warns):
    """The run-record fields of a ship verdict given at `when`."""
    return {"gated": when, "gate": {"warn": warns}, "gate_sha": pack_sha(packs, cid)}


def changed(rows, packs, ids):
    """Of these gated rows (`rows`: {id: plan row}), those whose pack is not the one their verdict judged (no hash
    recorded counts as changed)."""
    return [i for i in ids if (rows[i].get("run") or {}).get("gate_sha") != pack_sha(packs, i)]
