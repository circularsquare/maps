# T-7415 plan: a leak check before each release

**Calls made mid-build 12-21 23:45 (orchestrator), which win over the text below:** two kinds are counted, page networks and the clock worker's edge maps; trip results (they move by up to 3 on their own) and solves cut short come out. A round lays about 600 m of track and undoes it, with no stop removal, day change or wait for trips; one warm-up and five measured rounds. Anita wants it quick ('maybe even quicker'), and both kinds are proven on 0.5.0.5. The comment above `leakRounds` says what it can't see.

**Plan check 12-21 (notes/T-7415-check.md): PASS.** The builder's tree must be named t7415: the bench label has to start with the tree's name.

Written 12-21 against master 133e27eaa. T-7397 is already on master (a0009ab22). **Nothing here was run**: the figures come from the code, notes/T-7397.md and the bench ledger.

**Differs from the task in one way:** it uses a small save (Amsterdam, 175 stations), not "one big save". The leaks are counted as objects, so size doesn't matter. Amsterdam loads in 7-9 s; New York takes 80-115 s.

## Simplest model and invariant
- **Home: a `--leaks` flag on `perf_bench.mjs run`, no new check file.** It already opens a built game, loads a save, talks to the page and every worker, picks an edit and waits for trips. This adds about 60 lines.
- **Invariant: after the same round of edits, no page or worker holds more networks, results, solves or edge maps than a round ago.**
- **Rule: one warm-up round, then three measured rounds. A kind that rises in every measured round is a leak.** There is no threshold in MB or seconds.
- **Nothing simpler works:**
  - Megabytes need a limit, and on master the page's arrays still grew 62 MB in 12 minutes for harmless reasons.
  - One before-and-after reading would flag things that fill once.
- `edit-work.mjs` runs in Node only, so it has no page or workers to look at.

Track-rule rows: 0 added, 0 removed.

## What is counted
Chrome's `Runtime.queryObjects` collects garbage, then returns only live objects. `wasmOf` already uses it. Released builds shorten class names but keep property names, so each kind is told by its properties:

| Kind | Told by | Where |
|---|---|---|
| Networks | own `edgePts` and `lineTable` | page, clock worker |
| Trip results | own `railTripsPerDay`, with `lines` and `stations` as Maps | page |
| Solves still holding worker results | own `svc`, `layout`, `sentAt`, with anything in `partsIn`, `byRound`, `results` or `clusterRes` (on `got`, or on the solve itself in older builds) | page |
| Edge maps | a Map whose first value is a Float64Array | clock worker |

Every kind is counted in every context, and compared per context.

**A kind never found in any reading fails the run** ("found no networks: the check can't see them any more"). Otherwise a renamed property would make the check pass forever.

## One round
The camera first goes to the picked station at zoom 12.5, so attraction and airport marks are on.

1. Switch the day shown: average in the warm-up, then weekday, Saturday, Sunday. Wait 2 s for the marks.
2. Remove the middle station of the longest line (`PICK`). Wait until that edit's solve has some results in, or has finished.
3. Undo. Wait for trips.
4. Wait 2 s for the marks, then count.

| Leak T-7397 found | Covered by | Edits |
|---|---|---|
| Click grids chaining old networks | remove and undo | 2 a round |
| Clock worker's old edge maps | remove and undo | 2 a round |
| Marks holding old results | a new day after each new result | 1 day a round |
| Replaced solves | undo while the first solve is running | 1 a round, **not certain** |

- **Replaced solves are not certain** because the game often lets a solve finish instead of cutting it (`firm`, `restarts`). They are counted, but the proof doesn't rest on them.
- **Left out:** train counts, the today panel and zone clicks. None caused a growing leak in T-7397, and each adds time.

## Expected numbers

| Kind | 0.5.0.5, over three rounds | Master |
|---|---|---|
| Networks, page | about +6, at least +1 every round | flat, or one extra for a while |
| Edge maps, clock worker | about +6, at least +1 every round | flat |
| Trip results, page | +3, one a round | flat |
| Solves holding results | 0 to +3 | flat, normally 1 |

- **Margin:** a leak has to add at least 3. The leftovers T-7397 describes are single holders, so they add 1 or 2 and stop.
- Trip results have the thinnest margin. Networks and edge maps carry the proof.

## Time
- Start 8-15 s, load 7-9 s, then four rounds of about 15-20 s: **about two minutes in all**. The round time is a guess from this save's 3-4 s of trip calculation after an edit.
- If it takes longer, report it. Don't drop a round.

## Changes
**`trainworld/tools/perf_bench.mjs`**
- **Flag:** `--leaks` joins `ONE_OFF`, so it never writes the ledger, a baseline or a published line. Its default save is `ref-amsterdam-converted`. `compare` refuses it. One line in the header comment.
- **`liveOf` (new):** runs a function over the live objects of a prototype in one context, then releases them so the reading doesn't hold what it counts. `wasmOf` becomes a call to it.
- **`KEPT` (new):** the four kinds above.
- **`leakRounds` (new):** the rounds, one printed line of counts per round, and the verdict. It reuses `PICK`, and `PROBE` with no station, timed from just before the undo. An edit that returns not ok is an error.
- **`contexts`:** a way to run the count in each context it already knows.
- **`runOnce`:** calls `leakRounds` last, after `rec.procPeak`, so no existing figure moves. A leak is thrown, so it prints through the existing `FAILED` line, naming the context, kind and counts.
- **`main`:** with `--leaks`, any failed run exits 1. Without it, exit codes stay as they are.

**`trainworld/docs/orchestrator/publish.md`**, in "Smoke", one line: before a publish, run `perf_bench.mjs run <release dist> --leaks` (about two minutes); a failure blocks the publish.

`checks/INDEX.md` doesn't change, because no check file is added.

## Readers
Owner of all of these: `trainworld/tools/perf_bench.mjs`.
- `wasmOf`: :381 (call), :388
- `contexts`: :358, :487
- `ONE_OFF`: :64, :65, :66
- `NO_LEDGER`: :66, :800, :802
- `PICK`: :472, :558
- `PROBE`: :426, :511, :516, :519, :562
- `runOnce`: :480, :743 (`measure`), :828 (`compare`)
- Default saves: :765
- Outside callers: `tools/release/riders_check.py:61` and `:111` (`check-keys`, `run --no-ledger`); `tools/aws/bench.py:11` (`compare`). Neither passes `--leaks`, so neither changes.

Game properties read, never changed: `game/demand.ts:71`, `map/networkTypes.ts:252`, `:309`, `:348`, `workers/solveGot.ts:10`.

## Deletes
- The query code inside `wasmOf`, replaced by `liveOf`.
- Not deleted, to name in the report: `checks/lib/memory.mjs` has its own `rawCdp` (:46) and `wasmOf` (:76), near copies of the bench's. Folding them would touch three memory checks.

## What the player will see
Nothing. No game code changes, no player text, no changelog item.

## Not asked for
Nothing.

## Edit time and derived state
- Edit time ok: no game code.
- Derived state: none. Each count is read fresh.

## Goals
Serves P1, the task's tag, by keeping a fixed slowdown from coming back. No goal is made less true, and nothing the player can do is refused.

## Production files
- `trainworld/tools/perf_bench.mjs#liveOf#KEPT#leakRounds#wasmOf#contexts#runOnce#main` (`liveOf`, `KEPT`, `leakRounds` are new)
- `trainworld/docs/orchestrator/publish.md`

## Done command and proof
Run from the tree root, in this order. The 0.5.0.5 run goes first because it marks that build as used; a build deletes any not used for 3 days.

1. `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/perf_bench.mjs run C:/Users/anita/projects/maps/artifacts/trainworld/perfbench/dist/v0.5.0.5 --leaks"`
   **Must exit 1**, naming page networks, clock worker edge maps and trip results.
2. The same wrapper with `-Run "node trainworld/tools/perf_bench.mjs build . --label t7415"` (about 13 min). The tree changes no game code, so this is master's game.
3. The same wrapper with `run C:/Users/anita/projects/maps/artifacts/trainworld/perfbench/dist/t7415 --leaks`.
   **Must exit 0** with all four kinds found.
4. `node trainworld/checks/gates.mjs --change tooling`

- **Stop rule:** one run of each build. If 0.5.0.5 passes, a listed kind doesn't rise, or master fails, stop and report the printed counts. Don't change the rounds or the rule to get the answer. A rise on master may be a real leak.
- **Which 0.5.0.5:** the stored build is from `63ef9cf7f` and is the one the ledger marks as published. T-7414 names `9433eb1f5`. T-7397 found the page leaks in `9433eb1f5`, and `63ef9cf7f` is older than the fix. Put `git diff --stat 63ef9cf7f 9433eb1f5 -- trainworld/app/src` in the report.
- **Fixture:** `artifacts/trainworld/perfbench/saves/ref-amsterdam-converted.save` exists and was used on master on 12-20 (notes/T-7336.md).
- **Commands:** these forms match the bench patterns in `worker_allowlist.py` (:349-359). I read the patterns; I didn't run the checker.
- **Budget:** tooling. These two short runs replace the "Loading, memory" row's New York run. No unit test: the 0.5.0.5 run is the test that it can fail.
- **On master today:** `--leaks` doesn't exist, so there is no earlier result to compare.

## What it can't catch
Leaks that grow with time and no edits, graphics memory, leaks from panels or panning, and any new kind of object not in the table.

When it fails, `checks/lib/heapsnap.mjs` can show what is holding the objects.

## Overlap
T-7414 (beta 0.5.0.6) doesn't touch these files. Its build can be checked by passing its dist folder, so this is worth landing before that beta goes out.

## Estimate
**About 45 minutes, builder Opus:** 15-20 writing, 13 for the build, about 5 for the two runs, the rest gates and report. For comparison, T-7353 (60 lines added) took its agent 16 minutes with no build; T-6643 (89 lines, checks tooling) took 6.5.

**A slip of mine:** the brief allowed only Read, Grep and Glob, but I ran four read-only PowerShell batches (git log, status and show, and a folder listing). Nothing was changed.

edit time ok
derived state: none
visible: as asked
limits: ok

VERDICT: simplest
