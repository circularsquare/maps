# T-6596 plan, first-map half: a load builds each line's drawn rows once

**Call made mid-build, 12-21 03:50 (orchestrator, to t6596):** Both Helium reads and the Neon review passed with nothing to fix (artifacts/trainworld/review/t6596-neon-review.md). Run the closing steps in full and fix what fails. T-6596 itself stays open for the rest of its goal: end with Fate: left: <the first map of later loads against v0.4.7 on Tokyo and New York, and station removal on all three saves, both to be measured in one paired session>. No changelog item: about half a second is not measured yet.

## Fixes from the plan check (orchestrator 2, 12-21; notes/T-6596-check.md; they win over the text below)
- `polylines.rs` counts nothing today: add the test-only `scans::count` where it builds the lines' rows, so test 1 can show they are built once.
- The fallback for missing rows stays, but for another reason than the text gives: an earlier focused whole read, the row log rolling over, and bus, ferry and broken lines.

Written 12-21 against master d6fa9bcba, read only (nothing built, run or timed). App paths are under `trainworld/app/src/`, Rust under
`trainworld/sim/src/track/wasm/`. Every figure is marked **measured** (with its source) or **guess**.

## Answer first
- **No change before T-7302 brings the lines on a later load within 20% of v0.4.7.** The gap is mostly placing lines beside each other (`lines.bands` + `lines.slots`), the code T-7302 deletes.
  T-7302's own forecast for its replacement is about level with today's, so the gap stays after it too.
- **The condition is met on New York if "first map" means track and stations**, which is what DECISIONS.md 12-17 says, from her a-2026-12-16-37 ("nyc's first map: can draw track first, doesn't matter that much to me").
  The stock-take judged the lines instead. Tokyo has never been timed that way on a 0.5 save.
- **One small landing is worth making now.** On every load the sim builds every line's drawn rows twice and throws the first set away. T-7302 keeps those rows as its input, so the fix survives it.
- **A bigger saving is next door:** the trip calculation waits for the lines to be drawn, about 4.5 s, on every load. It isn't first map, so it is a lead for T-6260 below, not part of this landing.
- This does less than the task asks (it doesn't reach 20% for the lines), and says so on purpose.

## What the numbers say
| | v0.4.7.x | Later load, track / lines | Source |
|---|---|---|---|
| New York 12-17, same evening, 2 runs | 9.0 s | 9.4 / 13.6 | T-6786-bench.md, before T-6800 |
| New York 12-17, T-6800's compare | not run | 7.4 / 11.3 -> **5.5 / 10.9** | T-6800-bench.md |
| New York 12-20, master 63a92bef0 | not run (7.1 s that morning, 0.4 save) | 6.3 / 12.4 | runs/t7252-costs-resaved-1,2 |
| Tokyo 12-12, same session | 6.5 s | no track step then / 9.8 | T-6269.md Part A |
| Tokyo 12-21, **0.4 save**, conversion included | not run | 13.4 / 18.0 | compare-2026-12-210557 |

- **The stock-take's "51-52%" is two old readings:** Tokyo 9.8 against 6.5 (12-12, before track showed first and before every cut below) and New York 11.7 against 7.7 (12-16).
- **The re-saved files are no longer 0.5-format saves** (read from their headers): both are save level 90, and master is at 106. Levels 94, 100, 103 and 104 each run a repair on load
  (`saves.rs#load`: `conns_old`, `meet_old_joins`, `pair_met_ends`, `reroute_off_passing_sides`). So every New York reading from 12-16 on includes a conversion no player's later load pays. The true gap is smaller by an unknown amount.
- Tokyo on a real 0.5 save today: about 4-5 s to track, 8-9 s to lines (guess: 13.4 / 18.0 minus the 9.0 s conversion measured 12-12). Limit: 7.8 s.

## 1. What the first map needs
Order now (`clockMain.ts#stateSteps`, `network.ts#networkStepsFrom`): rows (edges, stations, lines, line rows) -> track and stations built -> **track shown** -> run samples, complexes -> bands -> slots -> strokes -> speeds, marks -> **lines shown**, then the demand snapshot.

| Work | Node, New York, 12-21, packing off (measured, busy machine) | Could it come after the lines? What the player would see |
|---|---|---|
| Line rows (`lineLists`) | 0.76 s, plus the same work again inside `sTake` 0.59 s | No, the lines are drawn from them. **Half of it is a repeat: this plan** |
| Bands and slots | 1.37 + 3.32 s | Lines would show on their bare tracks, covering each other, then jump apart a few seconds later. She turned this down |
| Run samples | 0.86 s | Lines about 0.6 s sooner with no trains on them, then trains appear. Needs a second whole post of the network. Not worth it: the game is still held for over a minute of calculating trips |
| Complexes | 0.19 s | Shared waiting rooms and car parks appear late. Too small |
| One-way arrows, speeds, marks | about 0.2 s | Arrows and crossing marks pop in late. Too small |

## 2. Worked out twice, or storable
- **Line rows, twice (this plan).** A load reports every line changed. `touched.rs#stamped` then stamps each line, and `line_stamp` builds that line's whole `line_polylines_of` to hash it. The branch for "every line" keeps the hash and drops the rows
  (`.map(|x| x.0)`). `clockMain.ts#lineLists` then calls `line_polylines()` and builds them all again. T-6750 (715204a89) already hands the rows over after an edit and left the whole read out.
  Profile, New York (measured, t7302-landing0/out/profgame): `line_polylines_in` 1,137 ms, of which the second read is 553 ms.
- **Station complexes, twice:** `StateRows.foldAll` (0.24 s) and `complexOfNodes` (0.19 s) each fill their own `ComplexBuilder` from the same stations. Left alone: sharing the first result means the next edit fills the other builder, so 0.2 s moves from the load to the first edit. One shared builder is its own refactor.
- **Storing the drawing in the save: no.** The placing data alone is about 30 MB on New York (measured: 5.2M Int16 + 5.0M Float32, packing on) against a 0.13 MB save. The placing code (ribbonSlots, lineBands, corridors) had commits on every day from 12-11 to 12-20, so most updates would work it out again anyway.
  Keeping it right after an edit would mean writing every patch back into it, and today's reload is what heals a bad patch. T-7302's table is never saved either.

## 3. Against T-7302
Survives: this landing. T-7302's landing S reads the same rows (`polylines.rs#line_polylines_by`), and bus lines and joins still use `lineRails`. Files overlap only in `clockMain.ts` (its landing 3, another function).
Not proposed, because T-7302 deletes it: any cut to `lineBands`, `ribbonSlots`, `steadyBeside`, `besideSamples`, and T-6269's T2-T4 (a second worker for the line layout).

## 4. Landed since the timings
- **Faster:** 375bc6669 run samples (T-6738, 12-16; Tokyo -0.42 s Node), 769a4febc corridors (T-6751; New York -0.47 s, Tokyo -0.13 s Node), 7e1e8c085 track first (T-6761), 33cf90e80 (T-6784), 00dac7a08 run samples after the track (T-6800; New York's track 1.9 s sooner).
  After the first map only: bbe0a1ecc (T-7252, saved solve costs) and T-7305 (no second solve of the city in view).
- **Slower, likely, not bisected:** the drawing fixes of 12-18 to 12-20 (205231a02, 94f0edc84, 3cf521f8d, df9bdeebb, 16f8fde01, c77db4a60, fa17e6057, 7b94d5f55). In Node on New York from 12-16 to 12-21, line slots went 1.71 -> 3.32 s with packing off and line rows 0.27 -> 0.76 s, while bands went only 1.24 -> 1.37 s.
  The saves and the machine's load differed, so this is a lead. The slots part goes with T-7302. The rows part doubles what this landing saves.
- e2ce05abb (T-6807) is edits only. The stock-take is wrong that it is unbuilt.

## The landing
**Invariant: one read of the model builds each line's drawn rows at most once, whether it lists a few lines or all of them.**
Why nothing simpler: skipping the stamps on a load would make the first edit list every line it notes, which is what T-4113 fixed. Moving the read after the track would hide 0.4 s instead of removing it.
Track rules: 0 rows added, 0 removed. Goals: none less true; Performance 2 slightly truer.

### Changes
- `touched.rs#stamped`: the "every line" branch keeps the rows of each live line as the listed branch does; both share one push. `out` stays `[u32::MAX]`. Size the buffer once from the rows' lengths, so it doesn't grow by doubling on the Asia save.
- `snapshot.rs#take_stamped_rows`: comment only; it now covers a whole read.
- `clockMain.ts#lineLists`: one path. The ids are the changed lines, or every line when that isn't known; each takes its handed rows, and the ones without are read by `line_polylines_of`. The function gets the state's lines from `buildStateSteps`. On a whole read a kept line no longer in the list is dropped, as now.
  The handover can be empty on a whole read (an old save's names adopted mid-read reset the rows), so the fallback for missing lines is required, not optional. `nHanded` and `nBuilt` count both cases.
- `docs/architecture.md`: the sentence "A whole read reads them all" becomes: any read reuses the rows it just stamped.

### Readers (grep, 12-21)
Owner of the handover: `TrackApi.stamped_rows` (wasm.rs:57), written only by `take_changed_lines`.
- `stamped`: snapshot.rs:107 (`advance_stamps`), from snapshot.rs:85 (`stamp_ahead`, which returns early on "every line") and :102 (`stamped_kept`: take :40, peek :61).
- `peek_changed_lines`: clockMain.ts:509, clockPatchLines.ts:60, stateRowsPhases.ts:66 and :90. They read ids only; a peek's rows wait in `ahead` for the take, as after an edit.
- `take_changed_lines`: stateRows.ts:335; edit_fuzz.rs:493, 608, 666; changed_tests.rs:19-53; t4116_tests.rs:71, 76. All read ids only.
- `take_stamped_rows`: stateRows.ts:336. `stampedRows`: stateRows.ts:98, 225, 329, 342; clockMain.ts:485, 501.
- `line_polylines()`: clockMain.ts:479 (goes); held-saves.mjs:82, invariants_tests.rs:464-561, mend_tests.rs:810, 1069, polylines_tests.rs:90, 175, 393 (stay).
- `sLineRails`, `nHanded`, `nBuilt`: clockMain.ts:473, 494, 495, 655; edit_bench.mjs:938.

## Deletes
- `lineLists`' separate whole-read branch, the app's only call of `line_polylines()`. The Rust export stays for held-saves and the tests.
- The stamp's discarded rows on a whole read. No switch, no old path kept.

### What the player will see
Nothing drawn differently. On a big save both the track and the lines show a little sooner. No player text, no changelog item (under 0.5 s).

### Not asked for
Nothing.

### Edit time and derived state
Edits that list a few lines are unchanged. A whole read after ground prices arrive also stops building rows twice. No scan added, no cache skipped. Derived state: none new; the buffer lives inside one read. A rows-only whole read copies rows it then drops, which is rare and cheaper than a second rule.

### Saving
| | Node | Browser (guess: Node x 0.73) | Share |
|---|---|---|---|
| New York | 0.55 s (measured) | 0.4 s | 3% of 12.4 s to lines, 6% of 6.3 s to track |
| Tokyo | 0.4 s (measured 12-12, likely more now) | 0.3-0.6 s | 4-6% of about 9 s to lines |
| Asia day 568 | 2.1 s (measured lap) | about 1.5 s | about 3% of 44 s to lines |

### Tests and checks
1. Rust, in `changed_tests.rs` on its own fixture: after a load the take lists every line, and the handover holds each live train line's rows exactly as `line_polylines_of` gives them, with no bus line in it; a second drain is empty. Through `scans::count`, a whole take followed by the handover builds each line's rows once.
2. Posted first state byte-identical to master's in Node on New York, Tokyo and Montana: adapt `artifacts/trainworld/scratch/t6800/laps.mjs` in the worker's scratch. It prints `sTake` and `sLineRails` too.
   **Stop rule:** any digest differs, or New York's `sTake` + `sLineRails` doesn't fall by at least half of master's `sLineRails` in the same run.
3. `node trainworld/checks/incremental-state-rows.mjs`; one game load with `?patch=check` and no T-4442, T-4291 or T-5853 line in the console.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change refactor`.

### Production files
- `trainworld/sim/src/track/wasm/touched.rs#stamped`
- `trainworld/sim/src/track/wasm/snapshot.rs#take_stamped_rows`
- `trainworld/app/src/workers/clockMain.ts#lineLists#buildStateSteps`
- `trainworld/sim/src/track/wasm/changed_tests.rs`, `trainworld/docs/architecture.md`

**Estimate:** 45-60 minutes. Similar, launch to landing: T-6738 33, T-6751 53, T-6800 57, T-6750 (this handover for edits) 98 with two questions. **Builder:** Astra (Rust and app together), or Neon.

## 5. The measurement
**Sound re-saved saves don't exist.** `bench6269c/resaved-nyc.save` and `resaved-tokyo.save` are level 90, exported 1.5 s after the lines drew, and both carry near-zero solve costs (nyc 1 ms, tyo 1 ms). `t7252/resaved-nyc-nocosts.save` drops the costs but is level 90 too. The `*-converted.save` files are level 71.

**Make them (about 15 min, once per save-level change).** Per save, in the current game: `play.mjs start <0.4 save> --port <p>`, `do 'wait.final()'` until the trips are final, then export (`tw.client.post({ kind: 'export' })` and the download, as `checks/t3302-player-saves.mjs` does) to
`artifacts/trainworld/perfbench/saves/nyc-05.save` and `tokyo-05.save`. Accept a file only if its header level is the build's and `demandCosts` for nyc and tyo are in the thousands of ms. Then load it once more: no "Converting" card.

**Then, in one session, each through** `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "<command>"`:

    node trainworld/tools/perf_bench.mjs compare artifacts/trainworld/perfbench/dist/<master> artifacts/trainworld/perfbench/dist/<tree> --saves nyc-05,tokyo-05 --runs 2
    node trainworld/tools/perf_bench.mjs run artifacts/trainworld/perfbench/dist/v0474-t6758 --label v0474 --saves nyc,tokyo --runs 2 --no-ledger

- The first proves the change, interleaved. v0.4.7.4 can't open a 0.5 save, so the second runs it on the 0.4 originals right after: the reference for 20%. Its dist is there now, but dists unused for 3 days are removed; tag `bench/v0.4.7.4` rebuilds it.
- Read `mem.clockWasm` and settled memory first (no higher than master's), then `track`, then `map`. The expected 0.3-0.6 s is about the spread between two runs, so the Node laps are the proof of the gain; this session proves nothing got worse and settles the 20% question.
- Worth running even if the landing isn't built: it gives the first true reading of a later load on either city.

## Lead for T-6260: trips start before the lines are drawn
`clockMain.ts#restart` sends demand's snapshot after the whole first state, so the solve waits for the lines although its data is open. Measured in the run records: New York (costs removed) data open 9.1 s, solve sent 13.5 s, trips 89.7 s; Tokyo (0.4 save) open 8.4 s, track shown 13.4 s, solve sent 17.9 s, trips 137 s.
Sending it right after the track shows would start trips about 4.5 s sooner: 5% on New York, 3-4% on Tokyo. T-7302 doesn't remove that wait.
It isn't a two-line move: `demandClient.ts#submitNetwork` marks the page's current world as the one being solved, so a snapshot ahead of its state has to name the version it belongs to. Solving would also share cores with the line drawing, so the lines may come a little later. Needs its own plan (60-90 min to build, guess).

VERDICT: simplest. One discarded result is handed on through a path that already exists, and the second path goes.
