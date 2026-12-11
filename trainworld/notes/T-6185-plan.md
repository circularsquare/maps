# T-6185 plan: a data file swap never waits on a reader

Design round, 2026-12-11 (agent t6185). Kind: tooling. No code changed; reading, plus small scratch tests in
`artifacts/trainworld/scratch/t6185/` on their own files (nothing against 8800 or data/packs except read-only queries).

## The invariant

**A writer's swap of a file in data/ succeeds whatever readers are doing.** Readers that are mid-read keep the old
file to the end of their read; every open after the swap gets the new one (the Unix rename model). No retry length
and no lock decides it.

## What the tests showed (this machine, Windows 11, NTFS)

`replace_test.py`, `pipe_leak.mjs`, `delete_open_test.py` in the scratch folder; each ran once, results below.

| Holder of the old file | `os.replace` (MoveFileEx) | POSIX rename (FileRenameInfoEx, REPLACE_IF_EXISTS + POSIX_SEMANTICS) |
|---|---|---|
| Node (libuv shares read, write, delete) on the target name | **refused, WinError 5** | works; the holder keeps reading the old file |
| Python `open()` (no FILE_SHARE_DELETE) on the target name | refused, WinError 5 | refused, error 32 |
| Node or Python on **another hard link** of the same file | works | works |

- So the brief's premise is half wrong. A hold on another link (8800's dist, a freeze, `pre-T*`) never blocks a
  swap in data/packs. And sharing delete is **not** enough for `os.replace`: Windows refuses to rename over any
  open name. Only a POSIX-semantics rename gets past a reader that shares delete.
- Node's `createReadStream(file).pipe(res)` keeps the file open for good when the client goes away mid-download;
  `stream.pipeline(...)` closes it (`pipe_leak.mjs`: rename refused after `.pipe`, worked after `pipeline`).
- Deleting one hard link (even with the delete mark set and its handle held) does not stop Python or Node opening
  another link (`delete_open_test.py`). So notes/T-4823-th-fault-diag.md's explanation of the 10:14 gate fault
  (8800's trash delete blocked the gate's read) does not hold; that fault's cause is still unknown.

## Q1: who opens data/packs files, and for how long

Read-only holder query (`holders.py`: Restart Manager and FileProcessIdsUsingFileInformation), after 15:30:

- **pid 26676**, `node trainworld/checks/dev-nowatch.mjs 5202` (started 15:13:11): holds `market-drives.bin`,
  `nyc.bin`, `nyc.json`. The 15:20 failure's holder (still holding at the second query, minutes later).
- **pid 22668**, `vite.js --port 6158 --strictPort` (started **12-07 23:26**): holds `nyc.bin`. Four days on: a leak.

Every opener, by kind:

| Process | File and function | Opens | How long |
|---|---|---|---|
| Vite dev servers (dev-nowatch.mjs, play.mjs games, `npm run dev`) | app/vite.config.ts `packs()` middleware: `/packs`, `/packs/market-drives.bin`, `terrain-world`, `outlines`, `real`, `world.water` (5 copies of `createReadStream(...).pipe(res)`) | **live data/packs names** (unless TW_PACKS) | the transfer; **forever** if the client aborts (verified leak) or stalls |
| 8800, serve.py | `SimpleHTTPRequestHandler.copyfile` and `serve_range` (Python `open`) | dist links (.tw-snap/.../dist/packs) | the transfer, unbounded if the client stalls. Can't block a data/packs swap; does block deleting the dist link (snapbuild's trash) |
| snapbuild / `vite build` | vite.config.ts `writeBundle` `put()` (linkSync, copyFileSync) | live names | a moment |
| freeze.py | `_freeze` (os.link), `pack_fit`, `build` (corridor_file.mjs on the freeze's drives) | live names to link; then links | a moment |
| rebuildq.py | `backup` (os.link into data/work/pre-<task>) | live names | a moment |
| nightly_backup (rclone, Go) | `rclone sync` of data/frozen/<stamp> (links), **data/built and data/work (live names)** | both | a file's copy |
| Node tools | tools/corridor_file.mjs, checks/lib.mjs (readFileSync of market-drives.bin) | live names | one read |
| Python pipeline | pack_gate `pack_hashes`, shared_lock `read_bytes`/`read_json`, pack_integrity `drive_ids`, merge_cells copyfile, world_run `pack_sha`, market_drives rows and packs | live names | one read (ms to a second) |
| deploy.py, packzip.py | publish | dist | the upload |

## Q2: the 15:08 holder

The swap was tried 15:08:20-15:08:40 (join.drives.log, written 15:08:40). Only openers of the **name**
`data/packs/market-drives.bin` can refuse it, so 8800, the freezes, `pre-T4823` and the rclone backup are ruled
out. The T-6177 landing's pipeline tests ran 15:06:5x-15:08:3x but on temp roots only (finish-t6177 log). What is
left: a Vite dev server on data/packs that was streaming or had leaked the file (the 18 MB file is fetched whole at
every game load, and a page closed or reloaded mid-load leaks it), or a one-read tool. pid 26676 started 15:13, so it
was not that one; a dev server stopped between 15:08 and 15:13 (perhaps the earlier server on port 5202) fits, but
nothing on disk names it. A browser download through 8800 cannot have done it.

## Q3: the simplest model that makes it impossible

**One swap, done the POSIX way.** `shared_lock.replace_atomic` renames with FileRenameInfoEx
(REPLACE_IF_EXISTS | POSIX_SEMANTICS), falling back to `os.replace` only where the volume refuses the flag. Every
writer into data/ goes through it (`shared_lock.staged` / `write_atomic` / `replace_atomic`), and gates.mjs refuses a
raw swap in changed pipeline/, tools/ and checks/ Python, its error naming the helper. A folder is never swapped
over a live name: a folder appears only under a name nothing holds yet (`shared_lock.publish_dir`), since Windows
refuses to rename a folder while any file under it is open, whatever the flags.

Scope: NTFS only (data/ is on NTFS here). Elsewhere the helper falls back to the plain rename, which a reader can
refuse as today. A reader that memory-maps the target also refuses it; nothing maps a data/packs file now (only
market_drives' own data/built work files, by the process that writes them).

With that, a server, a leaked stream, a stalled tab, a freeze link, a backup or a game check can't hold a swap up:
Node, Rust and the servers all read with delete shared (or hold other links), and keep the old bytes they started
with. The only opener left that can refuse is a Python `open()` of the same name, which lasts one read; the existing
20 s retry stays for that, and no long-lived Python process reads a live data/packs name (serve.py reads dist links).

Cost: 2 or 3 landings in this task (stages 1-2 below), no game change, no figures move. One helper changes and one
is added; the writer conversion is mechanical. The stream fix in app/vite.config.ts is handed to the trainworld
orchestrator (last section).

**Why not repair after the fact.** A longer retry only moves the limit (a leaked fd lives as long as the dev server:
four days today). Finding and killing the holder breaks someone's game or check and needs a handle query in every
run. Re-running after a failure costs the run again (36 minutes for Vietnam's, the drive step alone 7.5). All three treat the holder
as an accident; it is normal (servers hold files), so the writer has to stop caring.

**Other models weighed.**
- Readers share delete: not enough on its own (`os.replace` refused even with a Node holder) and Python readers
  can't be made to without wrapping every `open`.
- Long readers read links, never live names (dev servers on a per-server link snapshot, like the freezes): works for
  Node and Go alike, but every dev server needs a snapshot and sees stale packs until it is redone. More moving parts
  for the same result.
- One owner for the swap (a daemon queue), or versioned file names with a pointer file: both bigger, and the game
  would read through the pointer.

## Stages

1. **The swap** (pipeline/shared_lock.py), one landing. This alone fixes market-drives.bin, as market_drives.py
   already writes through `write_atomic`.
   - `replace_atomic(part, path)`, files only (a folder raises, naming `publish_dir`). On Windows: open `part` with
     DELETE access (0x00010000) and all three share flags; `SetFileInformationByHandle` class 22 (FileRenameInfoEx)
     with flags 0x1 | 0x2, the target as `os.path.abspath(path)` in UTF-16, FileNameLength in bytes (the ctypes
     struct pads 4 bytes after Flags on x64); close the handle in a `finally` before any retry or fallback, or it
     blocks them.
   - Errors: 1 (ERROR_INVALID_FUNCTION), 50 (ERROR_NOT_SUPPORTED) and 87 (ERROR_INVALID_PARAMETER) mean the volume
     lacks the flag: fall back to `os.replace`, the plain rename. 5 and 32 (a Python reader of the same name) retry
     the POSIX rename for up to 20 s as now, never falling back. Not Windows: `os.replace`.
   - Docstring: the rule, NTFS only, a memory-mapped target still refuses.
   - `publish_dir(part, dest)`: `os.replace` of a finished folder onto a name that must not exist yet (raises if it
     does). Nothing can hold files under a name that does not exist, so nothing can refuse it.
   - A unit test in pipeline/test_atomic_writes.py: a Node child holds the target open, the swap succeeds, the child
     still reads the old bytes (the invariant's own test); and a folder passed to `replace_atomic` raises.
2. **Every writer through it**, one landing, maybe two by size.
   - Scope converted now: every swap whose target is in data/packs, data/terrain, data/terrain-world-v2 or
     data/built (what games, builds, freezes and runs read). Swaps in data/raw, data/sources, data/work and download
     caches move only when their file next changes (the gates ratchet below): a reader rarely holds those, and the
     failure there is a rerun of a download.
   - Files: packio.py (every pack's .bin/.json), build_city.py (3), places.py (2), market_zones.py (2),
     zone_outlines.py (2), realgraph.py (2), realnet.py (2), merge_cells.py (3), world_water.py, world_terrain.py (2),
     terrain_fine.py (the data/built writes), real_extra.py (2), realauto.py, tier0.py, zone_water.py, intercity.py,
     pair_files.py, parts_run.py, tools/aws/land.py `place()` (into data/packs and data/work).
   - real_extra.py also rewrites data/packs/real/extra.json in place (`write_text`, twice): both become
     `shared_lock.write_atomic`.
   - Folder publishes become `publish_dir`: tools/rebuildq.py `backup` (packs.part to a new pre-<task>/packs),
     freeze.py (a new data/frozen/<stamp>), simbin.py (a new cache entry), tools/aws/land.py (a new results folder).
     All already go to a fresh name.
   - place_index.py swaps a live folder (`os.replace(OUT, old)`, then tmp to OUT), which a dev server holding one
     shard can refuse: it becomes per-file swaps into data/packs/place-index/ with index.json last, then stale shards
     removed. Its docstring says a reader may meet new shards under the old index.json for that moment; the
     builder checks how the search reads them (not read in this round) and, if a mix can mislead, writes shards
     under new names so an index only ever names shards of its own build.
   - The gates.mjs check, beside "no raw shape ops", with a test in checks/gates.test.mjs: in changed .py files under
     pipeline/, tools/ and checks/, refuse `os.replace(`, `os.rename(`, `shutil.move(`, and a Path's one-argument
     `.replace(x)` / `.rename(x)` (str.replace always takes two, so one argument is a Path). Exempt:
     pipeline/shared_lock.py and test_*.py. The error names `shared_lock.replace_atomic` / `write_atomic` /
     `publish_dir`. checks/ is in because checks/pack_gate.py writes data/work files (water points, stations,
     verdicts); pack_gate's three swaps convert in this stage too.

Not in the plan: serve.py also holds dist links while streaming, which blocks snapbuild's trash delete of those
links; the trash delete already runs detached and its next build retries. The nightly backup reads live data/built
and data/work names through rclone; whether rclone shares delete is unverified (`rclone` was not run). If it does not,
a swap in data/built during the 04:00 backup still waits on it: then the backup copies from a link snapshot like
the freezes. A follow-up only if a 04:00 failure shows up.

## Handed off: close streams in app/vite.config.ts (the trainworld orchestrator builds it)

One `sendFile(file, res, range?)` with `stream.pipeline` in place of the five `createReadStream(...).pipe(res)` copies
in `packs()`, so an aborted request closes its file (`pipe_leak.mjs`: `.pipe` keeps it open, `pipeline` closes it).
Not needed for the invariant once stage 1 lands, but a leaked handle also keeps a replaced 18 MB file on disk until
the dev server stops and blocks deleting folders (trees, trash). Typecheck only; the build path is untouched.

## Docs and notes to change at landing

- pipeline/shared_lock.py's docstring and `replace_atomic`'s line: the swap rule (POSIX rename; who can still refuse;
  NTFS only; folders through `publish_dir`). place_index.py's docstring (per-file swaps).
- docs/world-run.md line 22 (writers replace, never rewrite in place): "then `os.replace`" becomes "then
  `shared_lock.replace_atomic`, the one swap, which no reader can hold up"; the rest of the rule stays.
- notes/T-4823-th-fault-diag.md: its cause line is disproved (deleting a link does not block reading another);
  the 10:14 cause is open.
- app/vite.config.ts's TW_LINK_PACKS comment stays true (writers still replace, never rewrite in place).

VERDICT: simplest
