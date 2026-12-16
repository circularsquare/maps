# T-6269 L4 plan: a train path's points are each worked out once per call

**Call made mid-build, 12-16 12:27 (orchestrator, to t6738):** Opus review: VERDICT land (artifacts/trainworld/claude-reviews/t6738-code.md), no findings to fix. Carry on with the plan's checks: WASM build, the bit-for-bit hash of every line's runs and the posted-state digest on resaved NYC and Tokyo against your step 0 values (any difference stops the build), the timing against master in the same session, agent_cargo.py test (full), npm run check, gates.mjs --change fix, and record the figures in notes/T-6269.md. General rule: fix your own code and carry on; stop and ask only before you change a test's expected result, loosen or skip a check, or change a rule.

Written 12-16 against master 94f309358. Nothing was run. Read with T-6269-L3-plan.md "After L3" and notes/T-6269.md.

**Orchestrator calls from the plan check (notes/T-6269-L4-check.md, PASS WITH FIXES), 12-16:**
- Step 0 gate: if master's `run_samples` is under 0.5 s in Node on both resaved NYC and Tokyo, stop after step 0 and report the profile (largest calls under buildState on each), building nothing.
- The JS hash script passes `0xffffffff` for `MAX`, as clockMain.ts does.
- Test callers of `run_samples` (answer_tests.rs, t4116_tests.rs) need no change; output and signature stay the same.

## What changed since L3 named this cut
L3's figures (`run_bends`, 523 ms under Tokyo's `buildState`, 564 of 1958 ms on NYC) are from before T-6480 and T-6201's first
landing (1e6f1d577 12-14, 587b96469 12-15). `run_bends` and `run_polyline` are gone. The clock worker now makes one call per
run, `TrackApi::run_samples` (wasm/service.rs), from `readRun` (clockMain.ts), reached on a load through `drawnLine` and
`drawnBack`. It works on the rails, not the centre line: `run_sampler` builds every entry's lead-moved rail (and partner) once per
call, then `RunSampler::sample_with_heading` answers each distance. So master's cost is not known. Step 0 measures it.

Where the work repeats today, per 50 m interval (`bends::bends_sided_in` plus the sample loop in `run_samples`):
- **The sample points twice.** `run_samples` samples every point `k0..=k1` for its output. Then `bends_sided_in` asks again for
  each interval's end (`pos(d0 + h)`) and the first start. With `d0 = k*step`, `d0 + h` equals `((k+1)*step).min(len)` bit for bit
  (the subtraction is exact, Sterbenz, since both lie within a factor 2; at k = 0, d0 is 0). So that's the same point, worked out twice.
  That makes 5 calls per straight interval where 4 are new (the end and 3 quarters), and 33 where 32 are new on a cut one.
- **A paired double's centre twice, and each rail's offset twice.** In `sample_with_heading`'s partner branch, `entry.rail.pos_at`
  and `partner.pos_at` each find the piece's centre point (`geom::pos_at`, a piece search plus sin and cos), `k_at` (a cosh in the
  Mercator frame) and the rail's `off_at`. Then `side` calls `off_at` on both rails again. The partner is the other track of the
  same piece (`paired_partner` reads `tr.partner` on `tr.piece`), so the centre, `k` and the heading's sin and cos are the same
  numbers. On NYC's paired subway that is most calls.
- **The entry looked up from scratch.** Each call does a binary search over `seg_off`. The calls arrive in order within an
  interval, and interval by interval, so stepping from the last entry finds it. This is the smallest of the three.

## Simplest model and invariant
**`run_samples` returns master's numbers bit for bit, whole and ranged. In one call each distinct distance along the run is
worked out once: the sample points are shared by the output and the bend test. At each distance a paired piece's centre and
each rail's offset are found once. The entry is found by stepping from the last one.**
Nothing simpler removes the repeats. Waiting with bends until after the first map moves no line but needs a second post, and
v0.4.7.2 paid for its bends too (L3). Skipping the quarter test on intervals known to be straight is a larger cut, but it needs a
second path whose agreement rests on a proof (Not in this landing). Nothing is kept past a call, so nothing needs repair after an edit.
Track rules: none touched; 0 rows added, 0 removed.

## Steps (one landing; sim/ plus scratch)
**0. Measure master first, before any edit.** Build the tree's WASM (`agent_cargo.py wasm`) and copy `sim_bg.wasm` and `sim.js`
to the worker's scratch as master's. Write a scratch script on the model of
`artifacts/trainworld/scratch/t6269/t6269_laps.mjs` (its load lines, its WASM path made an argument). On a loaded save it calls
`run_samples(l, r, 50, 0.25, 0, MAX)` for every line and both runs. It also makes one ranged call per run with `k0` at the run's middle
sample and `k1 = k0 + 3`. It prints a SHA-256 over every returned array's bytes, the call count and the total ms, over 3 passes.
   - Run it on `resaved-nyc.save` and `resaved-tokyo.save` (bench6269c) with master's WASM, twice each. Keep the hashes and times.
   - Run `t6269_laps.mjs` (TREE set to the worker's tree) once per save for the posted-state digest, and take one NYC CPU profile
     (`--cpu-prof`) read with `profileL3.mjs`, adding `run_samples`, `readRun`, `drawnLine` and `drawnBack` to its name list.
     Write run_samples' inclusive ms and its share of `buildState` into notes/T-6269.md.
**1. Sample points once.** `run_samples` samples `b0..=b1` once into a list. It writes `k0..=k1` of it to the output and hands
   the list to `bends_sided_in`. That function takes the run's sample points for `from..=to` and calls `pos` only for the quarters and
   fine points. Its tests build their sample points with `pos` in a test helper. Run the hash script: equal or stop.
**2. A pair's centre and offsets once.** In drawn.rs, `Rail::pos_at` splits into finding the centre at a clamped chainage
   (point, heading, `k`, the heading's sin and cos) and placing a rail at an offset from it. `pos_at` keeps its signature and is
   those two parts in a row, so its other readers see no change. `sample_with_heading` clamps once. It finds the centre once,
   each rail's `off_at` once, places both rails from them, and takes `side` from the same two offsets. It shares the centre only
   when `partner.e == entry.rail.e`; otherwise it calls each rail's `pos_at` as now. Run the hash script: equal or stop.
**3. The entry by stepping.** `RunSampler` keeps the last entry index in a `Cell`, starting at `seg_lo`. `sample_with_heading`
   steps forward while the next `seg_off` is at or before `s`, and back while its own is after `s`. Then it clamps to
   `seg_lo..=seg_hi` as now. This gives the last index whose offset is at or before `s`, the same index as the
   `partition_point` today, including on zero-length entries. `sample(&self)` keeps its signature. Run the hash script again and time it.
   Keep step 3 only if the hash script's mean time is below step 2's on NYC, else take it out.

**Stop rules (all against master's WASM in the same session):**
- Any `run_samples` hash differs, or a posted-state digest differs, on either save: stop at the first one and report it.
- After step 2, the hash script's mean `run_samples` time is below master's on both saves, or stop and report the profile.
- Bench builder (the orchestrator starts it after the worker hands back; Sonnet, `builder.py new`): from the maps root,
  `node trainworld/tools/perf_bench.mjs build <master commit> --label t6269-l4-base`, `... build .tw-trees/<tree> --label t6269-l4`,
  then `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/perf_bench.mjs compare <base dist> <head dist> --saves nyc,tokyo --runs 2"`.
  Read `wall.firstMap`: head's mean is not above base's in the same compare. If it is, report both runs and their spread, as L1
  did. Report every figure the compare prints. The task's still-open browser check against v0.4.7.2 (the held steps script, about
  25 min) can go to the same builder after this lands.

## What the player will see
A saved game's map shows up a little sooner on every load. Trains are drawn exactly where they are now. A station or
track edit redraws its lines' trains a little sooner too. No new text, no changelog item until the held run confirms the total.

## Not asked for
None. An idea for later, not in this build: an interval that lies on one straight piece of one entry, with both rails at a fixed
offset, needs no quarter test. It cannot be cut, so 3 of its 4 points could go. Worth a look only if step 0's profile still
shows `run_samples` large after this landing.

## The small item (complexes built twice on a load)
Its own task, not this landing. It is app TypeScript in two other workers' passes (`stateRows.ts#foldAll`,
`clockDemand.ts#complexOfNodes`), with a choice of which one owns the complexes. It is measured by other laps, and mixing it in
would blur this landing's bit-for-bit hash and its timing.

## Edit time
No scan added, no cache skipped, no whole-save work per edit. The edit path's ranged `run_samples` (`clockMain.ts` `readRun`
with `k0, k1`) gets the same saving per call.

## Derived state
None. The shared sample list and the entry cursor live for one call, as `RunSampler`'s `pairs` already do.

## Readers, from a search (owner: wasm/service.rs, except `Rail::pos_at` in drawn.rs)
- `bends_sided_in`: wasm/service.rs:190, :211; bends.rs:138, :203 (tests). No other caller.
- `RunSampler::sample` / `sample_with_heading`: wasm/service.rs:203, :208, :211, :798-799; changed_tests.rs:508, :510.
- `run_sampler`: wasm/service.rs:203, :741; changed_tests.rs:508.
- `run_samples`: clockMain.ts:97 (the only app caller); edit_fuzz.rs:524; changed_tests.rs:163, :232, :253, :505, :600, :655,
  :668, :675, :706, :718, :725; ferry_tests.rs:391, :394; t4116_tests.rs:16, :20.
- `Rail::pos_at` (signature kept): drawn.rs:95, :176, :404; invariants.rs:280; wasm/service.rs:815, :818.
- `Rail::off_at` (unchanged; read once more per call less): wasm/service.rs:820 among its many readers.

## Deletes
- The second sampling of every sample point inside `bends_sided_in`.
- The partner's second centre lookup and both rails' second `off_at` per paired point.
- The per-point binary search over `seg_off` in `sample_with_heading` (if step 3 stays).
- No switch, tool or file goes.

## Production files
- `trainworld/sim/src/track/service/bends.rs#bends_sided_in#tests`
- `trainworld/sim/src/track/wasm/service.rs#run_samples#run_sampler#RunSampler#sample_with_heading`
- `trainworld/sim/src/track/drawn.rs#pos_at` (and the two parts it is split into)
- `trainworld/notes/T-6269.md` (master's run_samples time, hashes, laps)
- No docs (no rule changes); no app code.
- Overlap: no tree holds these three files changed (checked 12-16; t5900's old branch differs on service.rs and is not live work).
  T-6477 (landing 2 of notes/T-6201-design.md) will change `run_samples` to extend the path past line ends; land this first or rebase it.

## Done command, tests, fixture
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`: changed_tests.rs's `run_samples_own_lies_on_live_rails`
  (the sampler against `run_samples` bit for bit), the ranged-equals-whole splices and `run_samples_reader_stays_within_half_metre`
  pass unchanged; bends.rs's five tests pass with only their sample-point helper added.
- `agent_cargo.py wasm`, then the hash script and `t6269_laps.mjs` as above. Fixtures: `artifacts/trainworld/scratch/bench6269c/resaved-nyc.save`
  and `resaved-tokyo.save`.
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change refactor`.
- No new unit test: the byte hash of every run on two real saves, whole and ranged, checks "identical" better than a made-up shape.
- Budget row "Loading, memory": one perf_bench NYC compare, by the bench builder (Tokyo added since it is the cut's target).

## Figures
None move. `run_samples` feeds only where trains are drawn. No trip, capacity or route figure reads it, so there is no figure diff.

## Estimate and builder
Gemini Neon (gemini-4-neon-medium), 45-60 minutes: step 0 about 15 (one WASM build, script, two saves, one profile), steps 1-2
about 20, step 3 and checks about 15, plus WASM queue time. L1-L3's workers took 12-20 minutes a round with their scripts in hand.
Expected share: the repeats are about 40-55% of `run_samples` on paired track, about 20% on single. If master's `run_samples` is
still about 0.5-0.6 s of NYC's Node build, that is about 0.2-0.25 s of NYC's 9.5 s first map in the browser (2-3%), and about the
same on Tokyo. Step 0 replaces the guess.

Ask Anita: none.

VERDICT: simplest. It removes work done twice at the same distance, with no new state, no rule change and the same bytes out.
