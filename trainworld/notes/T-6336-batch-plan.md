**T-6398's plan.** **Mid-build call (orchestrator 4, 12-13, from artifacts/trainworld/claude-reviews/t6398-review.md, PLAN CHANGE):** lines on an exact daily schedule are left out of the load lowering: they report their daily fleet, not the counts the batch writes, so with repeated rounds they would never stop being over cap; their departures decide what runs, so lowering their counts did nothing for them on master either. No "stop when a round lowers nothing" guard (it would hide this cause). Also from the review: an undo must not drop the whole load batch; filter inside the batch (history.rs) and check counts in the test. **Check findings taken (orchestrator 4, from notes/T-6398-check.md, Neon, PASS WITH FIXES):** (1) `set_train_counts_unrecorded` returns early on an empty id slice, and its ops go into one flat `Op::Batch` (no batch nested in a batch: `make_again` descends only one level). (2) The TS side passes `Uint32Array`s, as wasm-bindgen binds `&[u32]`. No open tree changes schedule.rs or capLoad.ts.

# Load cap lowering in rounds: every over-cap line in one edit, repeated until none is over (plan)

Written 12-13 against master c5b762c91 for ask a-2026-12-13-17, option B. Read only; nothing run. Paths are under `trainworld/`.
Inputs: notes/T-6336-diag3.md, notes/T-5505-p2-design.md (design B), artifacts/trainworld/scratch/t6336b/master-trace/steps.txt
(master Osaka: 17 lowerings, 56.4 s -> 130.4 s on the worker clock, 74 s of a 140 s load) and native-line30.log (one lowering of
line 30, [7,6,1] -> [6,6,1]: 3.0 s, `services_settle` 2.75 s with 33 settle rounds, scope 68 of 171 lines).
Its own task (diag3 suggests reopening T-5505 Part 2); T-6336 lands after it.

## Simplest model and invariant
- **Invariant: a load makes one off-history edit per round.** The round reads every line once, lowers each eligible line
  that is over its cap (the same eligibility and the same `loweredCounts` as today) to the cap it read, and sends them all as
  one edit, so one settle over the union of their sharing closures. Rounds repeat until a read finds no line over. Counts
  only fall, so it ends without a pass limit: each round lowers at least one count and raises none.
- Today's cost is the number of commits, not the reads: 17 commits on master Osaka (24 with T-6336's mend), each a full
  edit through `services_after` (history.rs:1124) whose `sharing_closure` (settle.rs:271, seeded at history.rs:1278-1280) is
  most of Osaka. A round costs about one such settle; a pass of reads costs about 0.3 s (master trace: about 170 `line_held`
  reads of 0.5-3 ms each).
- **Why nothing simpler works:**
  - *Write the counts with no settle.* Weekday rates would mostly stay (the cap is the trains that fit plus one), but weekend
    counts follow the weekday counts by their share and move weekend rates, and the settle is path dependent
    (T-5505-p2 section 2.4). A commit is needed.
  - *Set the counts at load, before the load's own settle (`resettle`, world/load.rs:130-182).* The cap needs the built round
    trip (`svc.update_all`, :149) and `line_held`'s limits, which read every co-user's settled rate times occupancy. Before
    the settle the rates are the save's, or none where a pack carries none (save/decode.rs:1377). A save with pacing keeps
    its saved rates and never settles counts (`settle_unpaced`, load.rs:152-158), so counts lowered there would never be
    settled in. That needs a second path inside every load, and caps read at unsettled rates can be wrong both ways, so
    the check after the load is still needed. It saves at most one round. Not simpler.
  - *One round, no repeat.* Three lines shorter, but a line whose cap fell because of the round stays over, and the next load
    lowers it again (today's one-at-a-time result has the same fault, T-5505-p2 section 2). The repeat costs one read pass,
    plus a commit only when something is still over.
  - *The loop in Rust (design B as written).* It needs a second copy of `trainCap` (types.ts:425), which the inspector
    keeps (schedule.tsx:167, :221), and saves only the JS-WASM boundary (tens of ms). The loop stays in TS; Rust gets one
    entry point that takes many lines.
  - *Packs shipped already lowered (T-6338).* No player pays it on a real-network start, but old saves still need the
    lowering. It complements this plan and doesn't replace it.

## Changes
- **sim/src/track/wasm/schedule.rs**
  - `set_train_counts_unrecorded` takes `ids: &[u32]` and `counts: &[u32]` (three per id, high, medium, low), builds one
    op per line and sends them as one `Op::Batch` through `run_off_history(.., true)` (wasm/edits.rs:247). Returns 0 or the
    refusal like today. Lengths that don't match: `debug_assert`.
  - The op one line gets (`Op::TrainCounts`, `Op::AutoTrains`, and the four- and five-row wrap in `high_rows`) moves out of
    `train_counts` (:53-61) into one helper that both use, so the player's `set_train_counts` (:45) builds the same op as before.
- **sim/src/track/wasm/t1071_tests.rs** `an_unrecorded_count_change_stays_off_the_undo_history_and_lowers_for_free` (:466):
  the existing asserts go through the slice form, unchanged in meaning. Add a two-line case: one call lowers both lines,
  the undo depth and the redo history stay as they were, cash and fleet don't change. The fixture: two hand-set lines on
  one model (copy the shape of `line_api`'s line; any existing two-line scene in wasm/tests/scenes.rs will do).
- **app/src/game/capLoad.ts** `lowerOverCap` (:30-45): a loop of rounds. Each round reads `lines_info` once and, per line,
  the same skips (:37) and `loweredCounts` (:14, unchanged) as today. It collects the lowered lines, stops when there are
  none, sends them in one `set_train_counts_unrecorded` call, and stops (keeping what earlier rounds did) if that call is
  refused. It returns whether any round lowered something, so `saves.loadLowered` means what it does today. `CapApi` (:26)
  takes the new signature. The header comment (:1-6) says rounds.
- **app/src/game/capLoad.test.ts.** `fakeApi` (:38-58) applies what is set to its `lines_info`, or the loop never ends, and
  records each call's ids. The tests must show:
  - two lines over their caps go out in one call, and a second read finds nothing, so there is exactly one call;
  - a fake whose line 2 cap tightens after line 1 is lowered makes two calls, the second with line 2 alone, and no count rises;
  - a refused call stops the loop, so `lowerOverCap` returns false with no second call;
  - lines with rows and headway lines are left alone (the existing case, :65-66).
- **app/src/workers/protocolEdits.ts:271, clockEdits.ts:506:** drop `unrecorded` (see Deletes).
- **docs/track-and-service.md:2007:** "a count past it is lowered when a game loads" becomes "every count past it is lowered
  together when a game loads, again until none is past its cap". **DECISIONS.md:494** is replaced by a dated entry for her
  answer, with the lie: a line can end one train lower than one at a time would give.

## Readers, from a search
- `set_train_counts_unrecorded`: schedule.rs:50 (definition); capLoad.ts:26, :42; capLoad.test.ts:55; clockEdits.ts:506;
  t1071_tests.rs:474, :479, :486, :489. Nothing in checks/ or tools/. Owner: the load's cap lowering, `lowerOverCap`.
- `train_counts` (Rust): schedule.rs:46, :51. Owner: schedule.rs; the op helper is shared, the player's path is unchanged.
- `lowerOverCap`: clockMain.ts:29 (import), :771 (`restart`, skipped for "rebuilt"); capLoad.test.ts:4, :61, :66.
  checks/load-invariants.mjs:31 watches the file by path only. Owner: capLoad.ts.
- `setTrainCount`'s `unrecorded`: protocolEdits.ts:271 (type), clockEdits.ts:506 (branch). No sender: no `unrecorded: true`
  anywhere since T-5433 moved the lowering into the worker. Owner: none, so it goes.
- `saves.loadLowered`, unchanged in meaning: clockMain.ts:771-772; slots.ts:96, :243, :264, :456, :733. Owner: slots.ts.
- `loweredCounts` and `trainCap`, unchanged: capLoad.ts:41; capLoad.test.ts:25-33; schedule.tsx:167, :221. Owner: types.ts.
- `Op::Batch` of count ops in the commit: `ahead` looks for an `AutoTrains` inside a batch to spot a switch (history.rs:1054-1063).
  The lowering never sends one: a line with `line_auto` set is skipped (capLoad.ts:37; `line_auto` is all three levels or
  empty, schedule.rs:538-541), so every op is `TrainCounts` and nothing switches.

## Deletes
- The one-commit-per-line loop in `lowerOverCap`.
- The single-line `set_train_counts_unrecorded(id, high, medium, low)` signature (the slice form replaces it, same name).
- `unrecorded?: true` on `setTrainCount` (protocolEdits.ts:271) and its branch in clockEdits.ts:506.
- DECISIONS.md:494 (2026-12-06, exact one by one), replaced as above.
- The native count probe (below) stays in the builder's scratchpad and is removed before the full suite.

## What the player will see
Games that load with many over-full lines load faster: today that is master's Osaka real-network start (74 of 140 s spent
lowering) and, once T-6336 lands, more lines on Osaka and the other packs it mends. How much faster isn't measured: each round
costs about one big settle, likely near the slowest single lowering today (12 s for line 147 on master Osaka in the browser),
times one to three rounds. Most lines end with the same counts. A line can end one train lower than one at a time gives
where it shares busy track with another over-full line whose lowering would have freed track for it first, or where a headway
line sits between them; it also ends lower where today's order leaves it still over its cap, which the next load lowers
anyway. Through the settle's path dependence a line could rarely end one train higher, never above its cap at the end.
The worst shape is a dense real network where most lines share track (Osaka; Tokyo's stand-in lowers 39 lines). No new
text. Changelog: one item, loading area ("Games with many over-full lines load faster").

## Edit time and derived state
- **Edit time ok.** Ordinary edits don't change: `set_train_counts` builds the same op through the shared helper; no
  change to commit, settle, scope or retime. Only the load's lowering changes, and it makes fewer commits.
- **Derived state: none.** Counts are stored; the lowered counts are saved as today (`saves.dirty ||= saves.loadLowered`).

## Production files
- `trainworld/sim/src/track/wasm/schedule.rs#set_train_counts_unrecorded#train_counts#set_train_counts`
- `trainworld/sim/src/track/wasm/t1071_tests.rs#an_unrecorded_count_change_stays_off_the_undo_history_and_lowers_for_free`
- `trainworld/app/src/game/capLoad.ts#lowerOverCap#CapApi`
- `trainworld/app/src/game/capLoad.test.ts#fakeApi`
- `trainworld/app/src/workers/protocolEdits.ts`, `trainworld/app/src/workers/clockEdits.ts` (the `setTrainCount` case)
- `trainworld/docs/track-and-service.md`, `trainworld/DECISIONS.md`
- Read only: world/history.rs, world/settle.rs, world/load.rs, app/src/game/types.ts, app/src/workers/clockMain.ts.
- Before launch, check the open trees' file lists for schedule.rs, capLoad.ts, clockEdits.ts and protocolEdits.ts.

## Done command, tests, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `npm run test:ts --prefix trainworld/app -- src/game/capLoad.test.ts`
- `npm run check --prefix trainworld/app`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/boot-smoke.mjs --city nyc`
- `node trainworld/checks/gates.mjs --change fix`
- **Native count probe (scratch, about 10 min):** an ignored test included for one run, as T-6336's probe.rs was. It loads
  `artifacts/trainworld/scratch/t6336/packs/osa.save` and `artifacts/trainworld/perfbench/saves/t3939-standin-13zones.save`
  twice each with `load_real`, lowers one at a time (a reference loop in the probe, with its own copy of the cap rule) and in
  rounds, and prints the lines whose counts differ (id, one at a time -> rounds), the number of rounds and the seconds.
  It is removed before the full suite. Report the list; it is what goes to her.
- **Bench (the orchestrator's builder, budget row "Loading"):** copy osa.save to `artifacts/trainworld/perfbench/saves/osa.save`,
  then `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/perf_bench.mjs compare <master dist> <tree dist> --saves osa,tokyo --runs 1"`.
- **Stop rule:** in that one compare run, if the tree's Osaka load is not shorter than master's, stop: report both loads and
  the round count, with no tuning. Same for Tokyo. Otherwise report every number the compare prints.
- Strings: none. Benchmark runs: one compare (two saves); game checks: one boot-smoke.

## Estimate
- About 40 lines added and 35 removed, in Rust and TS. Similar landings, launch to landing (launches.jsonl, landings.jsonl):
  T-6346 37 min (+40/-15), T-6353 39 (+70/-54), T-6331 49 (+55/-46), T-6389 80 (+68/-45), T-6276 82 (+91/-58), T-6332 89
  (+50/-17), T-5815 96 (+93/-73, Rust and TS with a parity test). Median about 80.
- **Builder: Astra, about 60-80 min** including the WASM build and the probe, plus about 15 min for the bench builder's
  compare (two Osaka loads near 140 s and two Tokyo loads). One landing.
- If it runs long, split at the boundary: L1 is the Rust slice entry with t1071 (about 25 min, nothing calls it in rounds
  yet, so the one-line call in capLoad.ts passes one id); L2 is the TS rounds, the TS test, the probe and the bench.

VERDICT: simplest
edit time ok
derived state: none
visible: faster loads where many lines are over full; a few lines may end one train lower than one at a time gives (the probe lists them on Osaka and Tokyo)
gaps: none in this plan. Packs shipped already lowered (T-6338) is the remaining step for real-network starts
