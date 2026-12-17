# T-6801 plan: the edit bench times live 0.4.7 on master's clicks

Written 12-17 against master a81b4d295 and tag v0.4.7.4 (443cd7b69, the same commit as tree t5900's tw/t5900). Paths are
under `trainworld/`. Nothing here was run.

## Simplest model and invariant
- **Invariant: every build the edit bench times carries T-6758's names on `window.tw`, each bound to that build's own
  function of that name; where the build has no such feature, a stand-in that says what the build really does or throws
  naming the missing feature.** The harness keeps its one code path (notes/T-6758-plan.md), and master's files don't change,
  so master's numbers are measured exactly as today.
- So: one local commit on top of tag v0.4.7.4 that adds the names to 0.4.7.4's `window.tw` (main.ts only), kept as the
  local tag `bench/v0.4.7.4`, built with `perf_bench.mjs build bench/v0.4.7.4`. It is never published or pushed.
- What 0.4.7.4 has (`git grep` at the tag) and what stands in:

  | name | 0.4.7.4 | name | 0.4.7.4 |
  |---|---|---|---|
  | tool | game/ui.ts:314 | pendingVersion | game/pending.ts:103 |
  | pointAlong | map/stationSnap.ts:234 | bpPicked, clearBpPicked | game/blueprintPick.ts:51, :53 |
  | trackAt, SLOP_PX | map/pick.ts:344, :25 | startup | game/loading.ts:60 |
  | edit | game/world.ts:144 (same first two params) | today | game/today.ts:261 |
  | kindIn, lineCountry | game/holidays.ts:49, :52 | lineSeconds | game/clock.ts:27 |

  Stand-ins (0.4.7.4 has no such function):
  - `slotLines: (pts, e) => e.tracks === 1 ? [pts] : missing("slotLines")`: 0.4.7.4 has no per-rail geometry (T-3956,
    T-4847 came later) and draws a one-track piece on its centre line. The bench only aims with no slot, so trackPoint
    calls it only for one-track pieces (reads.mjs:379-380).
  - `trackUnder`, `addTrackPieces`: `missing(name)`, throwing "0.4.7.4 has no <name>". trackUnder is read only with a
    slot (reads.mjs:392); addTrackPieces is Add a track (3c62751b7, after 0.4.7), where 0.4.7.4 has Double up.
  - `legacyPromptPending: signal(false)`, `loadChanges: signal([])`: 0.4.7.4 asks no legacy question and shows no
    load-changes card (both came with 659a1d0db and a404df26b).
  - `invariants: () => []`: 0.4.7.4 has no invariant banners. `noticeLog` stays absent (reads.mjs:221 reads `?? []`).
- **Why nothing simpler works.**
  - A compat layer in the harness (b): a bundle hides module bindings, so for a build without the names the harness can
    only skip or swap: no `pendingVersion` hook (panel and bus-layer shows never counted), `tw.client.edit` for `edit`
    (skips world.ts's undo and click bookkeeping). Those are the quiet fallbacks T-6758 deleted because a dist run then
    timed other code; they would come back as a build-age branch in master's path.
  - The 12-12 run on v0.4.7.2 (edit ledger, label t6320-belgrade-v0472): Belgrade stop and burst only, on the
    pre-T-6758 harness. Not NYC, not today's actions.
  - The live site by URL: its `window.tw` lacks the same names.
  - Putting the hook in tree t5900: no tag needed, but that tree is the 0.4.7.4 hotfix line, and a later hotfix would
    ship a commit nobody reviewed for release. A tag on a child of v0.4.7.4 costs the same.
  - Adding only the names edit_bench calls: the full group costs three more lines and makes any harness read on this
    build fail by name.

## Base build: v0.4.7.4, not v0.4.7.2
- 0.4.7.4 is live (handoff: "live game 0.4.7.4"), and her 12-16 ask compares master with "live (0.4.7)".
- Between them, apart from start-menu and settings text, only sim changed, and on the timed paths: stop edits recompute
  `line_stop_ways` through the new `two_way_stop_ways` (wasm/lines.rs, T-4817), and `set_station` lost T-3348's
  `way_stops` scan on station removal (net/stations.rs, T-4714). So v0.4.7.2 times stop and station code no player runs now.
- Cost: T-6345's goal and this task's title say v0.4.7.2; the orchestrator rewrites them to v0.4.7.4. The 12-12 rows
  stay as history. dist/v0.4.7.2 is left for `perf_bench prune`.

## Changes
- **On `bench/v0.4.7.4` only, app/src/main.ts, the `window.tw` object (0.4.7.4 :1031):** one commented group, as master's
  :1145-1148, with the names and stand-ins above, and a local `missing(name)` that throws.
  - Imports: add to the lines already there: world :33 (`edit`), pending :35 (`pendingVersion`), pick :62 (`trackAt`,
    `SLOP_PX`), loading :128 (`startup`), clock :19 (`lineSeconds`), @preact/signals :17 (`signal`). New import lines:
    map/stationSnap (`pointAlong`), game/today (`today`), game/holidays (`kindIn`, `lineCountry`). `tool`,
    `bpPicked` and `clearBpPicked` are imported already (:23, :82).
- **Master:** no file changes. The orchestrator adds one line to notes/T-4139.md (edit_bench's how-to): "To time
  0.4.7.4: `perf_bench.mjs build bench/v0.4.7.4`; leave out pieces, doubleprice and deleteTracks."

## Readers, from a search (unchanged; they now find the names on the 0.4.7.4 build)
- tools/edit_bench.mjs:207 `tw.pendingVersion.subscribe`, :616 `window.tw.edit(op, true)`, :684
  `window.tw.clearBpPicked()`, :1197 `!!window.tw.slotLines`.
- checks/lib.mjs:144 `{ startup, legacyPromptPending, loadChanges } = window.tw`.
- checks/lib/reads.mjs:221 `noticeLog ?? []`, :245 `window.tw.invariants()`, :326 `bpPicked.peek()`, :367
  `{ slotLines, pointAlong, trackAt, SLOP_PX, trackUnder, tool }`, :410 `{ slotLines, pointAlong }`, :533
  `{ today, kindIn, lineCountry, lineSeconds }`, :613-614 `bpPicked`, `addTrackPieces`.
- Not readers: the 74 standalone checks that import `/src` run only on Vite, never on this build.

## Deletes
- None: master is untouched, and the release commit only adds.

## What the player will see
Nothing. It's a tool: the commit is never published, live 0.4.7.4 is unchanged, and `window.tw` is set only with
`?debug=1`. No player text, no changelog item.

## Edit time and derived state
- Edit time: nothing added; the names are read only when the harness calls them.
- Derived state: none. The names point at 0.4.7.4's own module bindings; the stand-ins hold constants.

## Production files
- trainworld/app/src/main.ts#tw (on `bench/v0.4.7.4` only: the `window.tw` object and imports)
- Test files: none. The 0.4.7.4 dist run below is the check.

## Branch: how it is made and kept (orchestrator)
1. `node trainworld/checks/agent-tree.mjs new t6801r v0.4.7.4` (it copies master's uncommitted game JSON in; leave it).
2. The worker edits main.ts in .tw-trees/t6801r. Never `finish`, `land` or `rebase` this tree: each would put 0.4.7
   onto master.
3. The orchestrator commits main.ts alone on tw/t6801r, then `git tag bench/v0.4.7.4 tw/t6801r` in the main tree, then
   `agent-tree.mjs remove t6801r --force` (the branch goes; the tag keeps the commit). Not `v*`, which stays for
   releases. Plain `git push` sends no tags (push.followTags is unset); never push the tag without her word.

## Done command, tests, budget
- **Worker (in t6801r):** `npm run check --prefix trainworld/app` (allowed for gemini and claude by
  worker_allowlist.py). The tree typechecks 0.4.7.4 against master's shared node_modules, so judge only errors on the
  lines it touched and report the count of others. No gates: gates.mjs diffs against the merge base with master
  (6692949a3), so it would judge all of 0.4.7.2-0.4.7.4; nothing lands. edit_bench, perf_bench build and git tag are
  refused to workers.
- **Bench builder (orchestrator starts it; core hold):**
  - `node trainworld/tools/perf_bench.mjs build bench/v0.4.7.4 --label v0474-bench` (about 5.5 min; v0.4.7.2 took 323 s),
    and master's dist with `build <master sha> --label m-<sha8>` unless dist/m-<sha8> exists.
  - `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/edit_bench.mjs --dist artifacts/trainworld/perfbench/dist/m-<sha8> --save nyc --only ghost,track,station,construct,stop,undo,order,groups,bus,ferry,clickrun,delete,constructAll,burst"`,
    then the same with `dist/v0474-bench` and `--compare <master's run id>`. Main-tree default `--runs 3`: a single
    sample's spread can pass 20%.
  - Left out: pieces (its Double up sample posts `addTrack`, which 0.4.7.4 refuses, and its undo then takes back the
    edit before it, so the later piece edits run on other track), doubleprice (Add a track) and deleteTracks (T-4871).
    Rows only master has (leave Edit stops: 0.4.7.4 has no `finalizeLineCrossovers`) print "no line" in the compare.
- **Stop rule:** the 0.4.7.4 run prints its places line and rows for stop, burst and track, with no "predates T-6758".
  If NYC doesn't load on the 0.4.7.4 dist (it carries today's packs and master's game JSON, "+main-json"), stop and
  report; don't patch.
- Budget row: Tooling (typecheck only) plus the two dist runs above.

## Estimate and builder
Astra (tooling). Similar Astra tooling runs: T-6758 4.4 min (99 lines, 4 files), T-6653 3.0, T-6699 7.2
(agent-tokens.jsonl). This is about 25 lines in one file and a typecheck in an old tree: **about 10 min**. The
orchestrator's tree, commit and tag about 5 min. The bench builder (b6758: 9.2 min for one build and one short run):
two builds and two NYC runs of 14 actions, **about 60 min**.

VERDICT: simplest
