# T-5705 stage 3: plan check (read-only, 12-07)
## Simplest model
A freeze stays what it is today: the working state, whose game json is the commit's. It adds one stored record
of the zones it holds on the side. Pending ids (classify's first list, already computed) go into manifest
`carried` {id: name, country, status, since}. Their five zone files are hard-linked into `<part>/carried/` from the
newest freeze's `packs/` or `carried/`. Their registry, market-rows, names and aliases entries go into
`carried/entries.json`. Nothing is rebuilt or derived, and no carried file enters a build (A1: `publishable` already
refuses a freeze with `carried`). Commits already pass pending ids (S1). The freeze then passes, and snap8800 finds
a freeze whose game json matches the commit, so 8800 moves too.
Invariant: every baseline id is registered, carried, or successor-named (lost refuses, as now).
Today: 83 pending, 0 lost; all 83 have all five files in the 11-30 freeze.

## Cuts from the plan's S3
- A2 (write a successor entry at freeze time when the old boundary overlaps by >1 km2): leave it out of the freeze. A
  freeze that writes a tracked file under the registry lock does a second job, and the overlap appears at replan time,
  so the plan splice or retire is where a successor gets written. File it as a follow-up (or fold it into T-5712).
- `freeze.py carry` dry run: not needed; `freeze.py shipped` already lists pending ids.
- "Refuse a pending id whose files are in no recent freeze": carry it as a record only (`files: false`). It was never
  in a freeze, so nothing published names it, and refusing would block freezes again. Not hit today.
- baseline(): add the newest freeze's `carried` rows (one line), so the memory holds without a commit in between.
- T-5736's "RESULT pending" branch goes (freeze.py:344, world_run.freeze's note path, test_run_done's two freeze_refused
  tests): Run.end already catches a run's own parked rows. The freeze line prints "carried N (oldest D days)".

## T-5712: S3 goes first; T-5712 does not replace it
- It covers rebuilds only: the PH/AU retires (chains to unbuilt rows, about 36 of the 83) stay pending.
- Cost: all seven build steps (build_city, pack_gate, places, routes, merge_cells, everyday_rates, coarse_zones), the
  gate, join, seams and market each write data/packs/<id>.* by id. Staging under other names plus a swap at the gate
  is several landings inside world_run.py (2215 lines, threaded). S3 is one landing of about 60 lines.
- Once T-5712 lands, the carried list only shrinks (to parked new rows and retire chains). S3's code stays valid.
  Keep T-5712 at P2 as the lasting fix ("never unregister until the gate", which would also allow publishes mid-rebuild).
world_run.py:22 and world-run.md:69 say "the old pack serves until the new one gates"; untrue (builds overwrite in
place): S3 rewords both. Out of scope: world_run.freeze still skips while another batch is live.

## Files for one ~90-minute landing (no overlap)
pipeline/freeze.py (_freeze carry, baseline, list, RESULT branch removed); pipeline/world_run.py
(freeze(): pending branch to carried line; docstring :22); pipeline/test_freeze_carry.py (+3); pipeline/test_run_done.py
(2 tests removed); docs/world-run.md (Freeze, Run commit, Zones removed, :69); docs/architecture.md:848 if wording
moves; notes/T-5705.md S3 section. None of these are touched by platform-walk (sim/src/track), worker-flow (tools/agent_cargo,
claude_agent, gemini_agent, twpaths, worker_allowlist), overlap-check (tools/tasks.py, checks/agent-tree.mjs, overlap.mjs,
board/watch.py), purpose-delete (notes only so far), or any other tree (checked every worktree, committed and dirty).

## Build brief
Task T-5705 S3, kind tooling, Sonnet (design settled). Read notes/T-5705.md "S1 built", "S2 built", and this file.
Rule: a freeze holds the working state plus manifest `carried` and `carried/` (hard links and entries.json) for
classify's pending ids; it refuses only lost ids or missing files; a carried freeze is never publishable (unchanged).
Do: the edits in "Files" above, with the cuts above. Proof on a scratch root (test_freeze_carry.py): (1) a parked row is carried
across two freezes, and its files survive rotating out the freeze they came from (same inode); (2) a carried freeze
is not publishable, and `freeze.build` refuses it; (3) snap8800.unlike finds no difference between a carried freeze
and its commit. All existing tests pass. No data run, no real freeze (the orchestrator's, after landing, packs lock free).
