# T-7653 plan: the wait at a line's end is what its trains need by themselves

Written 12-24, second version after notes/T-7653-check.md (Opus, read-only: no code changed, nothing built).
Background: notes/T-7653.md. Counted in Node on master's track model (app/src/wasm/track) and seven saves. What a changed
build would do is simulated from those trains, not run, and says so.

**Rule:** a line set by headway stands, at each end and in each period, the smallest number of whole gaps with which every
train makes its next trip on its own timetable.

**Exceptions** (both exist today, both kept):
- A train whose next trip is in another period of the day doesn't count. The number of trains changes there anyway.
- A train that was moved (by the player, or by the 90 second rule) doesn't count (T-5536), so moving one never buys a train.

Not in here: the 1 in 4 rule, and count lines at junctions (T-7655).

## What is wrong today

1. **The stored wait changes what it was counted from. Traced.** `retime_with` (sim/src/track/world/load.rs:621) counts,
   stores, and times once more. The pass that keeps trains 90 s apart lets a train move as far as its stand at the end
   allows, and the stored wait makes that stand longer. So it moves other trains (on the A 173 before, 180 after), and the
   number no longer fits: counted again, the A needs 7 at Marble Hill, not 10.
2. **Trains share timetables.** 16 at most per direction and period (`MAX_VARS`, timing.rs:32). Past that, two merge into
   one with the longer wait of each at every station (`cluster`, timing.rs:1055). The A has 47 different ones toward Marble
   Hill in the rush, and 32 the other way (simulated).

## The model

**A. The 90 s pass doesn't see the stored wait.** It already asks for each line's trips by itself (`line_trips_plain`, no other
caller). Those trips end without the stored wait: `trip_len` in place of `trip_len_var` where `plain` is set
(`run_deps_with`, service.rs:1264). That changes both the room and which departure a train is paired with, so both have to
come from there; taking the wait off `room` at gap_pass.rs:780 alone would still pair by it. A train stays safe: its real next
departure is later than the one it is paired with, and a line's trains keep their order.

**B. A trip's number says which train it is, and the table says where its row is.** Today one number does both, which is
why every line has 170 rows.
- The number keeps its form, with room for 256 timetables per direction and period in place of 17. It is only a name, so it costs nothing.
- The table starts with one entry per line: its first row, and how many timetables its fullest period has. Then the rows,
  only as many as the line needs. One function finds a row: `metaAt(meta, p)` in app/src/map/profiles.ts, and the same in the shader.
- `MAX_VARS` becomes 255, what `var` (one byte) holds. **So it isn't "no limit at all":** a period with over 255 different
  timetables would still share. The most found is 47 on headway lines, and T-3931 saw 50 to 80 on count lines. `cluster` stays for that case.

## Does A close the loop?

- **Through the 90 s pass, yes.** Nothing it reads has the wait in it any more.
- **Two smaller ways stay.** (1) `floor` (timing.rs) lets a moved train keep its own timetable if its stand is long enough, wait
  included, and a faster line timed behind that train follows it. That goes from slower to faster lines only, so it can't go
  around. In the saves the lines it could reach (Northeast Regional, Cranford, Hikari) kept their numbers in a second count.
  (2) A count line's own wait changes how often it runs. No line in these saves has one; T-7655 brings them, so its plan has
  to count headway lines after count lines have settled.
- **Not run on a changed build.** The new test below checks it, and so does one more forced count on the seven saves.
- **The cost:** 13 more pairs of about 13,600 stay under 90 s (New York 0, Belgrade 11, sandbox 1, Asia 1). A player moving
  a train could meet the existing refusal "too close to a train that can't move aside" a little more often.

**Space trains evenly keeps the wait as room.** On 12-20 Anita said yes to letting it "use the same slack, so it can even out
lines with long waits at the ends" (a-2026-12-19-49 b, T-7212). It uses the same range as the 90 s pass, so leaving the wait out
there would undo that. So a line with it on is read as today: one condition, `plain && !net.autospace(l)`. Such a line can
still get a number that is a little off, as now. No line in the seven saves has it on. Dropping the condition is simpler,
but needs her word.

## What it gives

| | Today | A alone | A and B, this rule | 1 in 4 rule |
|---|---|---|---|---|
| Lines with a wait, 7 different saves | 38 | 37 | 37 | 19 |
| Gaps, all their rows | 144 | 143 | 134 | 60 |
| Extra rush trains, New York day 511 | 41 | 41 | 32 | 20 |
| The A in the rush, Marble Hill and Battery Pl | 10 and 2 | 10 and 2 | 2 and 1 | 2 and 1 |
| The A's trains in the rush | 37 | 37 | 28 | 28 |
| The A in the evening | 1 and 2 | the same | the same | 0 and 1 |
| Cranford, rush and evening | 1 at each end | the same | the same | none |
| The 1 in the rush | 6 and 4 | the same | the same | 5 and 4 |

- **A alone is measured** and lowers almost nothing: the stored numbers were counted without the wait, and now the trains run
  that way too. It makes them true. Counting in a loop, the first version, gave 37 extra trains here in place of 41 (the A 3
  fewer, Main Line X 1), and 136 gaps in all. With B the A ends at 2 and 1 either way, so the loop's gain is 1 train here.
- My counter also finds a few waits of one gap that the game's search doesn't store: the 1 at night (New York days 506 and 511),
  Belgrade's 14, and a copy of Chuo in Asia at night. I haven't found out why. They are left out of this table.
- **B is simulated, and only the A is certain.** Its waits come out within half a second a stop where no timetable is
  shared, for every spacing tried. Main Line DT and X may lose one each. The 1 has 16 to 20 timetables of its own, so it loses
  nothing. Cranford has 15 in the rush and 5 in the evening.
- The 1 in 4 column is counted on today's timetables. The 55 saves with copies were not counted again.

## The table: size, readers, and what an edit costs

| | Lines | Now | New, today's timetables | New, if every full period had 48 |
|---|---|---|---|---|
| New York day 511 | 93 | 247 KB | 51 KB | 90 KB |
| Belgrade | 256 | 680 KB | 53 KB | 72 KB |
| Asia day 568 | 242 | 643 KB | 59 KB | 93 KB |

The entry per line adds 16 bytes each. The timetables themselves (2.9 MB on New York 511, 6.6 on Asia) grow where trains
share today: about 0.2 MB for the A, at most 2.2 and 4.9 MB if every full period went to 48.

**A line that gains a timetable moves the first row of every line after it.** That costs an edit nothing new. Each row already
holds where its phases start, so today too a changed line rewrites every row after it (`Kept::meta`, wasm/kept.rs:1098), the
table is copied out whole, and its texture is written whole (`putTexture("meta")`, rendererTrains.ts:107 and :136). All three
get 3 to 10 times smaller. Trip numbers don't move, so kept trips and the selected train stay valid. The phase tables on the
GPU are kept per line (trainSlots.ts), and a line that grows already gets a new place there.

**Readers, all of them:**
- **Sim:** `meta_rows_of` and `Kept::meta` (wasm/kept.rs:509, :1100), `profile_index` and the two notes on it (wasm/service.rs:115-122,
  :875), two loops that stop at `PROFILE_VARS - 1` (wasm/service.rs:756, wasm/touched.rs:148), and `stop_dep` (boarding.rs:249,
  :1461, :1768). **`stop_dep` must become a list per period**: it has a place for every possible timetable, 1,280 per run at 256.
- **Shader:** one place, `trainDist` in app/src/map/trainEval.ts:125, shared by the drawn trains and the probe. One more read of
  the same texture. rendererShaders.ts:1601 and :1839 only take the run from the number.
- **Read a row** (`meta[p * 4 ...]`): main.ts, trainEval.ts, trainCull.ts, trainGuard.ts (about 20 places), trainFollow.ts,
  trainSound.ts, pick.ts, networkEval.ts, networkLines.ts, busLayer.ts, terminalBays.ts, MareyChart.tsx, TrainStops.tsx,
  TrainTable.tsx, clockMain.ts.
- **Walk a line's rows, or count lines from the length:** trainSlots.ts, stateRowsPhases.ts, terminalBays.ts, trainEval.ts
  (`backBaseOf`), trainGuard.ts:260, clockMain.ts:558. The number of lines goes in the first entry.
- **Make a table:** logoNetwork.ts (the front page), network.ts:479 (empty), and the tests and checks that build one.
- **Only use the number** (`profileLine`, `profileRun`): follow the constant, no edit.

**How none gets missed:** give the table its own type with no index, so every old `meta[p * 4]` fails the typecheck until it
goes through the function.

**Is it more than one landing?** No. The shader has one place to change and the texture shrinks. The number stays exact in
the trip buffer up to 3,276 lines (a big player's save has 336). It is about 20 files of the same small edit.

## Two landings, split so only the second changes a number

**Landing 1: the packed table.** `MAX_VARS` stays 16. Nothing a player sees changes.
1. `PROFILE_VARS = 256` on both sides, `metaAt`, the packed `Kept::meta` and its readers, `stop_dep` per period.
2. Done when `trips` gives the same trains and times as master on the seven saves (the number itself differs), and every
   trip's row read through the function is bit for bit the row master gives.

**Landing 2: the rule.** A and the limit together, with one save level.
1. The 90 s pass reads trips without the stored wait (service.rs:1264, with the condition for Space trains evenly).
   `line_words` in gap_pass.rs:553 keeps `gaps_s` only for those lines, so fewer edits work the pass out again.
2. `MAX_VARS = 255`.
3. A save level file, `T-7653.level`, and `END_GAPS_LEVEL` (save.rs:491) raised to it. Every save from before this landing,
   those between the two landings included, counts its waits once on load. That path exists.
4. Comments and docs: `gap_and_time` (world/load.rs) says the wait isn't read, and for which lines it is.
   docs/track-and-service.md :1470 and :1528 (at most 16 versions), and the gap pass's own section.

Doing A by itself first isn't worth it: it moves no number and would need its own save level.

## Tests

| Test | Today | After |
|---|---|---|
| `cluster_keeps_every_departure_under_its_variant` (timing/tests.rs:175) | 40 departures merge to 16 | landing 2: 400 with `(i * 7) % 29` and `(i * 3) % 31` (all different), merging to 255 |
| `networkEval.test.ts` (reads the shader's own text), `trainFollow.test.ts`, `kept_tests.rs:181`, `handover_tests.rs:96`, `move_tests.rs:29` | build a table or take a number apart | landing 1: same results, the table built by the new function |
| `t7202_*`, `t7192_*`, `headway_pairs_wait_both_ways_at_every_phase`, `headway_locals_make_their_next_departure`, `counted_expresses_never_run_through_locals`, gap_pass_tests.rs | pass | landing 2: same results expected; no number of gaps is written out in the first four |

No test was run on a changed build. Any other expected result that changes: stop and report it, old and new.

**New test, landing 2**, beside `t7202_headway_end_gaps_are_stored` (timing/tests.rs is exempt from rule rows, `UNKEYED` in
checks/track-rules.mjs): a headway pair where the 90 s pass moves trains. After an edit, owe both lines and `retime` again: the
stored gaps and every trip stay the same, and no unmoved train misses its next trip. It must fail on master. If the shape
doesn't reproduce in 2 tries, stop and report the shape you need.

## Cost and budget

- **Edit time:** landing 1 lowers what each edit copies. Landing 2 builds more timetables on lines whose trains share today, up
  to 3 times as many on the A. Not measured. No extra timing round and no whole-world scan.
- **Kept from other state:** nothing new.
- **Landing 1: Loading, memory.** Rust tests, typecheck, 1 game run, and 1 `perf_bench` NYC run on bytes and memory, asked from the
  orchestrator. **Landing 2: Trip figures, sim.** `test --full`, and the orchestrator's one figure diff at landing. Count lines with
  over 16 timetables get their own too, so their trips can move.
- **Both:** `node trainworld/checks/edit-work.mjs <tree>`. It runs the typical and the big player's save, not day 511.
- **Time to build:** about 90 minutes for landing 1 and 40 for landing 2, for one agent, landing not counted.

Commands (allowed for a worker): `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test timing`, then `test --full`;
`agent_cargo.py wasm`; `npm run check --prefix trainworld/app`; done with `node trainworld/checks/gates.mjs --change refactor`
(landing 1) and `--change fix` (landing 2). Landing 2 touches loading: `node trainworld/checks/held-saves.mjs --landing`. **Master's
result, 12-24: 11 saves, 407 running lines, 0 failures.** That is the stored verdict for master's files, not a fresh run.

## Proof, with the numbers that end it (landing 2)

artifacts/trainworld/held-saves/saves/trainsworld-new-york-boblovespi-day-511.save, loaded once:

| | Master | After |
|---|---|---|
| A, rush, gaps at Marble Hill and Battery Pl | 10 and 2 | 2 and 1 |
| A, trains in the rush | 37 | 28 |
| Cranford, rush and evening | 1 at each end | the same |
| The 1, rush | 6 and 4 | the same |

- Right when the A is within 1 of that at each end, Cranford and the 1 are the same, and one more forced count changes nothing
  in the seven saves.
- **Stop and report** if a forced count changes a number, if a headway line's pattern of departures moves (90 s moves aside), if an
  unmoved train misses its next trip away from a change of period, or if `edit-work.mjs` gives a worse verdict than master.

## What a player sees

- The A needs 9 fewer trains in the rush and stands 12 min at Marble Hill in place of 60. It leaves just as often.
- Its trains stop standing at stations where nothing passes them: about 7 min less a trip in the rush (simulated).
- Cranford, the 6 and the 1 look the same. Spare trains go back to the player's depot.
- Changelog, area `scheduling`, landing 2: "Trains on a line passed by faster ones no longer wait at stations where nothing passes them."

**Goals:** none further away. No new kind of refusal, and no edit is undone.

## Production files

Landing 1:
- trainworld/sim/src/track/timing.rs
- trainworld/sim/src/track/boarding.rs
- trainworld/sim/src/track/wasm/kept.rs
- trainworld/sim/src/track/wasm/service.rs
- trainworld/sim/src/track/wasm/touched.rs
- trainworld/app/src/map/profiles.ts
- trainworld/app/src/map/trainEval.ts
- trainworld/app/src/map/trainSlots.ts
- trainworld/app/src/map/trainCull.ts
- trainworld/app/src/map/trainGuard.ts
- trainworld/app/src/map/trainFollow.ts
- trainworld/app/src/map/trainSound.ts
- trainworld/app/src/map/terminalBays.ts
- trainworld/app/src/map/rendererTrains.ts
- trainworld/app/src/map/pick.ts
- trainworld/app/src/map/network.ts
- trainworld/app/src/map/networkTypes.ts
- trainworld/app/src/map/networkEval.ts
- trainworld/app/src/map/networkLines.ts
- trainworld/app/src/map/busLayer.ts
- trainworld/app/src/map/logoNetwork.ts
- trainworld/app/src/main.ts
- trainworld/app/src/ui/inspector/MareyChart.tsx
- trainworld/app/src/ui/inspector/TrainStops.tsx
- trainworld/app/src/ui/inspector/TrainTable.tsx
- trainworld/app/src/workers/clockMain.ts
- trainworld/app/src/workers/protocolState.ts
- trainworld/app/src/workers/stateRowsPhases.ts
- trainworld/checks/lib/profiles.mjs
- trainworld/checks/picking-stacking.mjs
- trainworld/checks/t4153-net.mjs

Landing 2:
- trainworld/sim/src/track/timing.rs
- trainworld/sim/src/track/service.rs
- trainworld/sim/src/track/gap_pass.rs
- trainworld/sim/src/track/world/load.rs
- trainworld/sim/src/track/save.rs
- trainworld/sim/save-levels/T-7653.level
- trainworld/sim/src/track/timing/tests.rs
- trainworld/docs/track-and-service.md

**Shared with other trees:** T-7200 changes service.rs, timing/tests.rs and protocolState.ts. T-7655 changes the same search, so it goes last.

**For DECISIONS.md, the orchestrator's:** line 270 gets "as many as the latest train needs on its own timetable; the 90 s pass
doesn't use the stored wait as room, Space trains evenly does (T-7653)".
