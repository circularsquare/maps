# T-7858 plan: a line that leaves the network for a moment keeps its intercity riders

**At the top**
- One landing, TypeScript in the demand worker only. No Rust, no WASM build, no strings. Nothing in it needs Anita.
- Settled after the plan check (12-25): kept figures are held per period and never written into; what is kept of a network, and for how long; step 2 is counted.
- Two steps. Step 1 is the bug she hit. Step 2 is a second hole found on the way; it can be left out without hurting step 1.
- A prototype of both ran in the real demand worker (not typechecked, not run in the game):
  `artifacts/trainworld/scratch/t7858/`: `make_proto.py` (every edit, as code), `proto/`, `replay.mjs`, `replay-now.log`, `replay-proto.log`,
  `one_stop.mjs`, `one_stop.log`, `hops.mjs`, `hops.json` (step 2's count). After the check's changes, four of the replay's eight cases were run again
  (`replay-proto-some.log`: hers, city line deleted and undone, last stop dropped and back, ordinary new stop), all right.

## 1. Cause (shown)

A city edit ends at its local result with the market (all intercity trips) frozen (T-2188). The frozen riders sit on route nodes, one
per line and stop. `remapKept` carries them from each network to the **next** one. A line missing from any network in between maps to
nothing, so its riders are gone for good, though the market was never solved without it. When the line comes back, the edit is compared with
the network the market last **solved** on, which has the line. It looks like one stop changed: a city edit, so no whole solve. The line
shows no intercity riders until the idle refresh, 2 minutes after the last edit.

Her diagnostics (53), live 0.5.1.1, line 282 (read from her save: Indochina, 63 stops, 2,590 km):

| Time | What |
|---|---|
| 19:24:27 | whole solve at load, 282 in it |
| 19:28:33 | blueprint station put on 282, so the line stops running |
| 19:28:35 | network without 282 sent. Local result 19:28:37.7; its whole solve waits 8 s |
| 19:28:36 | she constructs the line |
| 19:28:39 | network with 282 back sent, before that whole solve started. Ends 19:28:44 as a city edit |
| 19:31:08 | idle refresh starts; final 19:31:18, riders are there |

The same steps in the real worker (Boston, Philadelphia, their market; intercity boardings on the long line, 1,932 is right):

| Edits | Now | Prototype | After the refresh |
|---|---|---|---|
| line leaves, back with one more stop, before the whole solve (hers) | **0** | 1,932 | 1,932 |
| line leaves, back unchanged, before the whole solve | **0** | 1,932 | 1,932 |
| line leaves, whole solve lands, line back | 1,932 | 1,932 | |
| city line deleted, then undone (its long-trip riders) | **0** | 852 | 852 |
| city line loses its last stop, then gets it back | **588** | 852 | 852 |

**Who hits it**: any edit that takes a line or stop out and puts it back before the market is solved again.
- Long lines: a blueprint station on a running line then construct, or delete and undo, inside the local solve + 8 s.
- City lines: the same edits, any time until the next whole solve or idle refresh, for the long trips they carry.
- Not hit: building a wholly new long line. That is an intercity edit and gets its whole solve.

**Since when**: the carrying is T-1733 (10-28); it lasts since city edits end locally, T-2188 (11-24). In 0.5.0.2 and live 0.5.1.1.

## 2. Step 1: read kept figures through one map

**Rule: what a solve left on route nodes is kept as made, with the network it was made on, and read through the one map from that
network to the one in hand, never through the networks between.** It holds for every edit, so no edit gets a case of its own.

- `demandWorkerNet.ts`
  - New `class Kept<K, T>`: per key **one figure for each period**, each with the network it was made on. A figure is never written into;
    `set(key, value, period)` replaces it. `get(key)` gives the periods' figures on the network in hand, moved on first read in a solve.
    `same(from, to)` lets a second key share them.
  - `marketOn` (one figure, so `get(p)?.[0]`), `sharedMkt`, `sharedTrail`, `capRatio` become `Kept` (all four were carried the same way). They move here
    from `demandWorkerState.ts`, with `keepCapRatio`.
  - New `mapFrom(net)`: `nodeMap(net, lastNet)`, made once per solve.
  - `remapKept` shrinks to: set `lastNet` and `netBefore`, forget the maps and moved copies, drop the ratios nothing uses, clear all when either network has no ids.
- `demandWorkerPlan.ts`: the three `nodeMap(base, lastNet!)` become `mapFrom(base)`; `marketOn.get(part)?.[0]`; the capacity ratio's move to a new signature uses `same`.
- `demandWorkerSolve.ts`: the same `same` in `runEditLocal`; `finishJob` sets `sharedMkt` and `sharedTrail` per period; the import at the top.
- `demandWorkerTools.ts`, `demandWorkerMarket.ts`: imports only.

**Why per period (the check's first point: true).** `keepCapRatio` took the whole list, wrote one period into it and stored the list as made on the network in
hand. A solve of some periods only (the idle refresh) then marks the others as made there too, so they have gone through a network in between; and
after `same` the write shows under both keys. `finishJob` wrote `sharedMkt` and `sharedTrail` the same way. No wrong figure from it was seen: a period
kept while a line is gone is one where that line runs no trains. Held per period, the case cannot arise.

**Cost**: no extra solving. City edits still end locally, 0.62-0.74 s in the replay against 0.61-0.78 s now. The map is one the edit's
classing already makes.

**Memory, at most, in each solving worker**
- Of a network, only what `nodeMap` reads (`lines`, `stations`, `lineN`, `stops`), never `tph` or `times`: about 0.1 MB on her save (worked out from its 3,400 stations).
  Networks with the same lines and stops share one.
- `marketOn`, `sharedMkt`, `sharedTrail`: one network for each market part held solved, until its next solve or until it is closed (`disturbed`), as now.
- `capRatio`: 32 clusters, kept to on every path (`set` and `same`). At each solve's start, ratios of clusters no population holds and the last solve did not have go,
  and their networks with them. So in practice one to three networks; 32 (about 3 MB on her save) is the ceiling.
- Moved copies: one of each table read, only while its network differs, dropped as the next solve starts.

## 3. Step 2: one far stop counts as far

The rule in the docs: an edit that adds or drops a stop on a run of 20 minutes or more is an intercity edit. `editedStations` measures
only from the first changed stop to the last, so **one** stop always measures 0 minutes. `one_stop.log`: a stop added after a 60-minute
hop is 0 minutes now, 60 with the fix. In the replay with the edit classed as a city edit (as master would), dropping Philadelphia from the long line left 962 intercity riders showing where 0 is right.

Fix, in `run` inside `editedStations` (so the window's reach, `minutes`, takes it too; a city edit opens no window either way): measure from the unchanged stop before to the unchanged stop after, inside the line:
`for (let k = Math.max(o[l], i - 1); k < Math.min(o[l] + n.lineN[l] - 1, j + 1); k++)` (`i`, `j` count over all lines' stops, so the line's `o[l]` bounds them).

**Counted** (`hops.mjs`, stop times read from the saves, nothing solved): 83 players' saves, 3,816 running lines, 77,246 stops.

| Stops whose edit becomes an intercity one | hops either side summed | one hop of 20 minutes beside it |
|---|---|---|
| all 83 saves | **1.43%** | **0.69%** |
| the median save / the 90th percentile | 0.4% / 2.9% | 0% / 1.6% |
| typical save | 1.28% | 0.85% |
| big save | 0.86% | 0.52% |
| her save (day 678) | 6.79% | 2.69% |

Another 0.72% count as intercity today (a station the line stops at twice). 40 of the 123 saves are not counted: nearly all are the larger files (over 0.24 MB), whose loads
alone can take over a minute, and hers suggests big long-distance networks sit higher.

**Decision: the sum**, as it takes in under 2% of stops, and it is how two or more stops are measured today. If it ever costs too much, the longest single hop is
the same line with `Math.max` over the hops beside the changed stops.

**Cost**: those edits get the whole solve, as two such stops already do. On her save that was 11-18 s against about 2-5 s for a city edit; the
local result still shows first, and a newer edit stops it.

## 4. Tests

- Extend `checks/t3925-restart-solve.mjs` with a line over both cities and three cases from `replay.mjs`: hers; a city line deleted and
  undone; one far stop dropped. The first two compare market boardings with a refresh of the same network, the third checks the edit goes whole.
  Its `IDS` constant has to become per network. Cite `docs/demand-runtime.md`, "Solving clusters", the paragraph "A city edit ends at its local result".
  About 25 s more on a check that takes 4 minutes (today, on a busy machine). On master the check as it is passes, 40 of 40; of the new cases master fails the first two
  (`replay-now.log`), and the third should fail too (`one_stop.log`; not run there).
- Typecheck, then that check once. No `edit-work.mjs`: it counts the track model's work and never runs the demand worker, so it cannot see this change; the
  replay's times (section 2) and the count (section 3) are the cost.
- One game run on her save (`scratch/t7858/trainsworld-asianita-day-678.save`): blueprint station on line 282 (Indochina), construct at once, read the line's
  riders at the final. If it can't be brought about in 2 runs, stop and report what happened; the extended check is then the proof.
- Changelog: one raw item.

## 5. Docs

`docs/demand-runtime.md`, "A city edit ends at its local result": the market is read through the map from the network it last solved on; the 20
minutes are measured between the unchanged stops either side.

## 6. Not covered

- A stop added by a city edit has no intercity riders of its own until the idle refresh (T-2188's accepted lie).
- "calculating trips" on a line ends at the local result even when a whole solve follows (`linesSettled` in `demandClientPublish.ts`), so an
  intercity edit shows a gap of 8 s plus the whole solve with no label on the line. By design since T-1733; changing it also holds the clock's speed cap longer.

**Minutes**: about 70 to build, 15 of checks.

## Production files
- trainworld/app/src/workers/demandWorkerNet.ts
- trainworld/app/src/workers/demandWorkerState.ts
- trainworld/app/src/workers/demandWorkerPlan.ts
- trainworld/app/src/workers/demandWorkerSolve.ts#runEditLocal#finishJob (and its imports)
- trainworld/app/src/workers/demandWorkerTools.ts
- trainworld/app/src/workers/demandWorkerMarket.ts
- trainworld/checks/t3925-restart-solve.mjs
- trainworld/docs/demand-runtime.md
- trainworld/changelog/next.json
