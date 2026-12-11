# t4823-th run fault 2026-12-11 10:12: Errno 13 on mza.boundary.geojson (read-only diagnosis)

**Cause below disproved (T-6185, 12-11):** deleting one hard link does not block reading another, so the 8800 swap
was not it; the real cause is unknown. Since T-6185, swaps into data/packs no longer fail on a reader, and reads
retry 10 s (shared_lock.read_bytes).

- **Premise the run assumed:** a pack file nobody is writing can always be opened for reading, so the gate's
  "other packs changed?" pass (pack_gate.py `other_packs_changed` -> `pack_hashes`) reads ~4,000 packs with plain `open()`.
- **The step:** a *read*, not a write or os.replace. region1.5's gate (10:11:21, crashed at +81 s, about 10:12:42) hashed
  every registered pack outside its 10 rows; `pack_hashes` line 1329 `open(<city>.boundary.geojson, "rb")` raised.
  mza is Manzanillo (Mexico, shipped), **not one of this run's rows**. Its file is untouched: written 11-28 17:58,
  ACL normal, it opens fine now.
- **Observation:** `fsutil hardlink list` shows that file has 23 hard links, one of them
  `.tw-snap\trainworld\app\dist\packs\mza.boundary.geojson`. An 8800 rebuild (snap8800 at c04e6439, on freeze
  20261211-090028) ran right then: dist-new created 10:11:27, packs linked 10:11:32-10:12:23, swapped about 10:12:34; then
  snapbuild.cmd line 27 renames the old dist to dist-trash-N and deletes it in the background (`rmdir /s /q`). That deleted
  a hard link of every pack, mza's included. The `.tw-snap\trainworld\app` folder's last write is 10:12:58, when the trash
  folder went. The crash at about 10:12:42 falls inside that 24 s window.
- **Cause (by timing and mechanism, no handle trace):** deleting a link opens the file with DELETE access. Python's
  `open()` does not share delete, so while any link of the file is being deleted, a read through another name gets a
  sharing violation, which the C runtime reports as Errno 13. The other candidates don't fit: serve.py, the board watch,
  the indexer and Defender all read with sharing (and a listing opens nothing). The t6160 and t6161 tests use temp or
  testroot fixtures. The run's workers never touch a Mexican pack.
- **Not a repeat:** there is no "Permission denied" or "WinError 32" in any rebuildq or world_run log, and nothing in
  notes/repeats.md. Same exposure elsewhere: the `pack_gate snapshot` step, and every other deleter of pack links
  (freeze keep-3 prune, pre-T* and perfbench dist cleanup).
- **The two "park location coverage below 85%" errors (log lines 2075, 4317) are unrelated and harmless here.** They are
  stored park reasons for lel (Les Iles-de-la-Madeleine, Canada) and scd (Solola, Guatemala) in the run's whole-plan
  status listing, from earlier runs (their tier0.py line numbers differ).
- **Rerun:** `rebuildq.py again t4823-th` is safe now. No snapbuild.lock, no dist-trash left. The job keeps
  `--rebuild T-4823`, so rows built for T-4823 with their packs intact keep their status (docs/world-run.md "Rebuilding
  shipped rows", T-5889/T-5931): mnl..mgx and the other built rows (status "built" in world_plan.json) are gated
  without a rebuild, the 40 gated rows go on to the join. Only a concurrent 8800 swap could hit it again.
- **Retry helper:** `pipeline/shared_lock.py` has `read_json` (retries PermissionError 40 x 0.25 s) and `replace_atomic`
  for writes, but no byte reader. `pack_hashes` opens .json, .bin and .boundary.geojson with bare `open()`, so it skips the retry.
- **Change first:** add a retrying byte reader to `pipeline/shared_lock.py` (beside `read_json`) and read all three files
  of `checks/pack_gate.py` `pack_hashes` through it. Fixing the reader covers every link deleter at once; fixing
  snapbuild.cmd's trash delete would cover only this one.
