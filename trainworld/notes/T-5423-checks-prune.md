# T-5423: prune dead checks (2026-12-05, agent prune-dead-checks)

This carries out T-3457 Stage 2's deletions (notes/T-3457.md 1-2). Each file was grepped across the whole repo (trainworld/
including docs, tools, checks, board, pipeline, mcp, app, sim, plus .claude/; notes, ARCHIVE, TASKS and research are
history and don't count). Not one is in smoke.mjs, or imported or run by a gate, tool or other check.
The 5 broken/obsolete rows of INDEX.md that T-3457 already flagged are gone with them.

## Deletes

`checks/old/` (72 tracked files, 9,076 text lines plus 2 saves): retired checks that nothing runs or imports
(T-3457 1). The INDEX "Retired (in old/)" section and checks_index.py's `RETIRED`/old-walk went with them. From now on a
retired check is deleted, not moved (git history keeps it).

Active checks/ (30 files, 2,449 lines; 29 had INDEX rows):
- `mark_taking.py`: BROKEN, replaced by `tools/tasks.py start` (writes TASKS.md without tasks.lock).
- `t2169-shots.mjs`: BROKEN, renders the output of t2169-water.mjs, which no longer exists.
- Screenshot or WAV scripts with no assertions (always exit 0): `t1881-shade.mjs`, `t1965-jz.mjs`, `t1966-pics.mjs`,
  `t2444-money-plot.mjs`, `t2462-bus-speed.mjs`, `t3055-green-hint.mjs`, `t3068-transit-shots.mjs`, `t3491-outlines.mjs`,
  `t3171-look.mjs` and `t3205-look.mjs` (near-duplicates: an unused `check()` helper and `process.exit(0)`).
- One-off timing, survey or JSON dumps with no assertions (edit speed is now `tools/edit_bench.mjs`'s job):
  `t1779-branch-ghost.mjs`, `t1965-perf.mjs`, `t1966-perf.mjs`, `t1966-cross.mjs`, `t1966-layout.mjs` (a helper only
  t1966-cross/-pics imported; dropped from checks_index.py `HELPERS`), `t2185-merge.mjs`, `t2185-real.mjs`,
  `t2213_interior.py`, `t2227-roads-lag.mjs`, `t2403-follow.mjs`, `t2763-edit-lag.mjs`, `t2983-bus-switch.mjs`,
  `t2986-real-ends.mjs`, `t3053-terminal-stop.mjs`, `t3064-vehicle-words.mjs` (t3067-tram-words.mjs asserts the wording),
  `t3495-snap-survey.mjs`, `t3495-graph-compare.py`.
- `_tmp_t5222.mjs`: untracked-style scratch committed by a Gemini run that writes to a hard-coded Gemini brain folder.

## Kept, on purpose
- `t1413-render.mjs`: app/src/map/buildVoices.ts names it (app/src is not this agent's).
- `t761-plain-net.mjs`: sim/src/demand/intercity tests (t761_market_bench, t2216.rs) take its output.
- `tools/restructure_tasks.py`, `tools/split_track.py`: dead (docs/code-map.md calls them "finished one-off
  migrations"; nothing imports or runs them), but deleting under tools/ was denied in this run. Delete in the main tree,
  and drop docs/code-map.md:522.
- line-limit.mjs's and board/linecounts.py's `checks/old/` skip, and t5411-line-limit.mjs's path examples: a gate the
  brief says not to touch; the rule is now a no-op.

## Other edits
- checks/INDEX.md: 29 rows, the Retired section and the old/ header note removed by hand (the generator run needed
  approval this run cannot give); next `tools/checks_index.py` run rewrites it the same way.
- tools/checks_index.py: no old/ walk, `RETIRED` gone, `BROKEN` empty, stale list says delete.
- docs/code-map.md, docs/code-tour.md, docs/ui-inspectors.md, ruff.toml, tools/code_health.py,
  tools/opensource/export.py: checks/old and mark_taking.py mentions removed. t2125-edit-note.mjs usage path fixed.

## Left for the main tree
- .claude/settings.json: 4 allow lines for `trainworld/checks/mark_taking.py` (denied to this agent).
- app/src/diagram/names.ts:8 and sim/src/bin/lanes_parity.rs:8 still name retired checks (other agents' code).
