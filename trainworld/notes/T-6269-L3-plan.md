# T-6269 L3 plan: line slots do no packing work while packing is off, and each ribbon's lines are looked up once

**Check folded in (notes/T-6269-L3-check.md, Neon, PASS WITH FIXES; it proved cuts A and C change no output), build these too:**
1. Cut B: the shape memo fills `ribOf` lazily, keyed by the pool slice `(a, b)`, inside `snapshot()`; never for the whole
   shape at once, since with packing on one shape's tracks can split into different pools at different samples.
2. Cut B: tighten the whole-track coverage test by 1e-9 at both ends so it can't disagree with `covers`' 1e-6; a line
   with no entry for a track passes on that track.
3. Step 0: `t6269_laps.mjs` already uses `argv[3]`, so read the packing flag from `argv[4]`.

Written 12-14 against master 7bb6b0ac9. Nothing in the game was run. Paths are under `trainworld/app/src/` unless they
start with `trainworld/` or `artifacts/`. Evidence: the two saved NYC CPU profiles in `artifacts/trainworld/scratch/t6269/`
(`CPU.20261213.090431...` before L1, `CPU.20261213.132516...` before L2), read again by call tree and by source line, and
the laps in both workers' logs (`artifacts/trainworld/codex/agents/t6269-*/`).

## Where the first build's time goes
Node laps on the L2 tree (two runs, ms). The Node build runs with packing off, as a published game does
(`PACK_LINES` in lineBands.ts is on only in a dev build or on port 8800; the profiles show `fitGroups` running).

| Pass | NYC | Tokyo | In v0.4.7.2 |
| --- | --- | --- | --- |
| whole first state | 6526-7022 | 5105-5135 | |
| `lines.slots` | **2343-2447 (35%)** | **1224-1270 (24%)** | no |
| `b.beside` + `b.steady` | 1400-1569 (22%) | 760-787 (15%) | `beside` only |
| rows (`state`) | 1682-1809 (26%) | 1995-2035 (39%) | yes, smaller |

`lines.slots` is the largest single pass on both saves. Rows are larger on Tokyo in total, but are made of five parts
of 0.2-0.75 s each.

**Why L2 moved nothing on NYC.** The slot pass grew between L1's profile and L2's, when T-6403 and T-6404 landed. Unchanged
code (the rows) reads 11% slower in the second profile, so discount that much:

| Under `lineSlots`, NYC profile, ms | before T-6403 | after | |
| --- | --- | --- | --- |
| total (garbage collection not counted) | 1559 | 2538 | |
| looking up each sample's ribbon (`valAt`, `placeAt`, the bands' walk) | 1091 | 1379 | |
| chains (`easeChain`, `sweepKnots`) | 341 | 1040 | |
| of which the knot thinning's pitch test (`line` + `offset`) | 0 | 459 | new |
| of which `mix` | 73 | 206 | |
| of which `straight`, all L2 could touch | 76 | 100 | |

T-6403 made a line's place a function of zoom, which only packing uses. With packing off the result is thrown away, but
the work is still done on every load. f315026cd (after L2, not profiled) raised the thinning's pitches from 4 to 6, so
master is probably slower again.

## The waste, from the code
- **A. A test that cannot fail.** `sweepKnots`' `line` compares three curves at six zoom pitches (`thinPitches`), for the knot
  and again for every knot dropped before it. It is reached only where the mixes match (`sameMix`), so the curves' slots are
  equal, and after the metres test (within `M_STEP`, about 0.001 m). Without bends a curve is slot x pitch + metres, so the six
  tests repeat the metres test with a looser limit (0.1 m). With packing off no curve ever has bends (`placeAt` adds them
  only under `read.pack`). About 390 ms of the 459 goes.
- **B. The same ribbon looked up at every sample.** `placeAt` works out, every 25 m and again from each track of the ribbon, which
  lines are there, their stretch keys, the walk number (a joined string) and the recipe (`ribOf`, another joined string).
  Those are the same all along a ribbon shape unless a stroke ends inside one of its pieces. Only the metres
  differ. At most about 410 ms.
- **C. The middle worked out twice.** With packing off, `mix` gathers the middle from `runs` through the `weights` map, then
  overwrites it from the `legacy` windows. The contact it gathers is always 0, its bends are none, and its scale is read only
  by A's test. `easeChain` also copies every piece's samples to build `runs`. About 100-150 ms.
- Garbage collection after `lineSlots` samples was another 342 ms; A to C should take part of it.

How sure: A and C are certain from the code and measured on NYC. B's cost is measured, but how many shapes
qualify is not known (step 0 counts them). **There is no Tokyo profile**, so Tokyo's share of each is a guess.

## Can a pass wait until after the first map?
No, for this one. Drawn without slots, lines lie on top of each other, then jump apart a second or two later on every load,
and the first edit would queue behind the pass. The Traffic table (`tableOf`) is small (`ribbonSlots`' own time is 20 ms).
Trains' bend points (`run_bends`, about 0.56 s of NYC's profile) could wait without moving a line, but v0.4.7.2 paid
for them too and it needs a second post. See "After L3".

## Simplest model and invariant
**The posted state is byte for byte master's, with packing off and on. A zoom test is asked only of curves with bends; who
runs in a ribbon is worked out once per ribbon shape per call; a chain's middle has one source, the pack's runs or the
published fit's windows.**
Nothing simpler works: deleting the packing path is Anita's call (DECISIONS T-6163), and only skipping A leaves half the
waste. Nothing is kept past a call, so nothing has to be repaired after an edit.

## Steps (one landing, all in map/ribbonSlots.ts)
**0. Measure first, before any edit.** Copy `artifacts/trainworld/scratch/t6269/t6269_laps.mjs` to the worker's scratch, with
`TREE` set to its tree and a third argument `pack` that sets `location.port` to `'8800'` before `loadApp`.
   - Two runs each of `nyc` and `tokyo` (packing off), one each with `pack`. Keep all digests. Packing on and off must give
     different digests, or the argument isn't reaching the switch: stop and say so.
   - **One CPU profile of Tokyo** (packing off, `--cpu-prof`, about 10 s), read with `profileL2.mjs` plus `buildState`,
     `drawnLine`, `drawnBack` and `nodes` in its name list. Write its table into notes/T-6269.md.
   - In the `pack` off runs, count (temporary lines, removed before landing): places worked out, places in a shape whose
     pieces are all covered end to end (B's test), and distinct such shapes.
   - **What it decides:** A and C go in whatever it says. B goes in by shape if most places are in covered shapes. If most
     are not, key B by the walk instead (`RibbonPlace` gains the walk's number from `lineBands.ts#bands`' `place`), which
     saves only the repeats between tracks. If NYC and Tokyo disagree, go by NYC, the larger pass.
**1. A, `sweepKnots`' `line`:** after the contact and metres tests, true at once when none of the three curves has bends.
**2. C, `easeChain`, `SweepIn`, `sweepKnots`' `mix`:** `runs` and `legacy` become one either-or field, so a chain carries one of
   them. Without packing no `runs` are built and `mix` takes the middle from the windows alone. `sampleAt` is unchanged.
   Run the laps and digests here.
**3. B, `context`:** a memo by shape beside `places`, living as long as it does. It holds the members, their keys, which tracks each
   is on, the walk number, the scale and the recipe per pool. `placeAt` reads it when the place is a whole sample (`cache`) and
   every line's window on every track of the shape covers all that track's sample centres, with the tolerance `covers` uses.
   Otherwise it works the place out as now, through the same function that fills the memo. Metres are summed per asking track
   in today's order, so the rounding stays the same. Walk and recipe numbers are given at first meeting, as now.
   Run the laps and digests again.

**Stop rules (all against master in the same session):**
- Any digest differs, packing on or off: stop at the first one and report it.
- `lines.slots`, mean of two, is below master's on both saves after step 2, or stop and report the profile.
- Step 3 stays only if it lowers the lap again on NYC and doesn't raise it on Tokyo; else take it out and land A and C.

## What the player will see
A saved game's map shows up a little sooner on every load, and edits on shared track do slightly less work. Nothing drawn
changes. No new text. No changelog item until the final held run confirms the total.

## Not asked for
None.

## Expected share of the first map's wait
Node laps are taken at 0.73x for the browser (the probe's buffers, 4.1 s against 5.7 s).
- **NYC: about 6-7%, 0.55-0.7 s of 9.5 s.** A and C are about two thirds of it. Part of this is T-6403's cost
  coming off again, which landed after the 2.3 s gap was measured.
- **Tokyo: about 2-4%, 0.2-0.35 s of 9.8 s**, a guess until step 0.
- **This doesn't reach v0.4.7.2 by itself.** About 1.5-2 s stays on NYC and about 2.5 s on Tokyo, whose extra is mostly rows.
  Say so in the task's `--left` goal.
- On 8800 (packing on) less: A helps only lines alone on their track, C nothing, B in full.

## After L3 (for the next planner, from step 0's Tokyo profile and the same laps)
- If `run_bends` is the largest call under Tokyo's `buildState`, as on NYC (564 of 1958 ms): L4 is
  `sim/src/track/service/bends.rs`, which finds the position from scratch 4 to 32 times per 50 m. Walk the run's
  segments once. Rust, so not this landing.
- If not, and `b.beside` + `b.steady` is still the largest pass on NYC: L4 is steadying per track chain, the fallback in
  T-6269-fix-plan.md. It changes T-6079's hold rule slightly and needs a look check.
- Seen on the way, small: every station's complexes are built twice on a load (`stateRows.ts#foldAll` and
  `clockDemand.ts#complexOfNodes`), about 0.2 s each on NYC in Node. v0.4.7.2 also built them in `complexOfNodes`.

## Edit time
No scan added, no cache skipped, no whole-save work per edit. `context` is made per call, so an edit's memo holds only the
shapes its lines touch. A and C shorten an edit's slot pass too; no figure is claimed.

## Derived state
None. The memo ends with the call, as `places` does. `?patch=check` builds its own `context`.

## Readers, from a search (owner: ribbonSlots.ts, nothing outside it reads any of these)
- `thinPitches` :83, :937. `offset` :720, :938-939. `line` in `sweepKnots`, read in the same loop.
- `runs` :566, :577-580, :615, :693, :737, :743, :845. `weights` :826, :837, :845, :858.
- `legacy` :563, :588-589, :615, :693, :737, :743, :768-770, :859.
- `sampleAt` :703, :778, :858, :861, :865.
- `placeAt` :291, :373. `valAt` :372, :430. `covers` :280, :312. `ribOf` :268, :329, :374, :406. `walks` :287, :322-323.
- `read.ids` :296, `read.place` :296, `read.at` :294 (made by lineBands.ts:1226). Tests read them at
  ribbonSlots.test.ts:143-144, :257, :662-664, :688-689, :845.
- `ribbonSlots`: networkLines.ts:1121 is the only production caller.

## Deletes
- The six pitch comparisons for curves with no bends.
- `runs` and the `weights` gathering while packing is off; `SweepIn`'s two side-by-side fields for one thing.
- The member, key, walk and recipe lookup per sample and per asking track, for covered shapes.
- No switch, tool or file goes.

## Production files
- `trainworld/app/src/map/ribbonSlots.ts#context#lineSlots#sweepKnots`
- `trainworld/app/src/map/lineBands.ts#bands` only if step 0 sends B to the walk key
- `trainworld/notes/T-6269.md` (Tokyo profile, counts, laps)
- No docs: no rule changes. No new test (below).
- Nothing else holds this file: no tree has uncommitted or unlanded changes to ribbonSlots.ts, lineBands.ts or
  corridors.ts (checked 12-14). T-6432 (slots where a line reverses) will; land this first or rebase it.

## Done command, tests, fixture
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` (the harness loads the tree's WASM).
- The laps script before and after, as above. Fixtures: `artifacts/trainworld/scratch/bench6269c/resaved-nyc.save` and
  `resaved-tokyo.save`.
- `npm run test:ts --prefix trainworld/app -- src/map/ribbonSlots.test.ts`: passes unchanged. It runs as a dev build, so it
  covers packing on only; the packing-off digest is what covers the published path.
- `node trainworld/checks/t4153-net.mjs 2 12 nyc` (kept against whole after edits; L2 stopped before running it).
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change refactor`.
- No new unit test: the digests on two real saves, packing on and off, check "identical" better than a made-up shape.
- The orchestrator's bench after landing: the held steps script (v0472 on the original saves, a master dist from before L1,
  and the head, both on the re-saved ones, NYC and Tokyo, ABBA, 2 runs, about 25 min). L1 and L2 never had it.

## Estimate and builder
Astra, 50-65 minutes: step 0 about 15, A and C about 15, B about 20, checks about 10. L1 and L2 took about 12-15
minutes a round plus a short review round each; this has one more cut, a third profile and the packing-on digests.

Ask Anita: none.

VERDICT: simplest. It removes work whose result is thrown away or repeated, with no new state and no change to what is drawn.
