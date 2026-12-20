# T-7218 plan: the seven held saves that fail on master

**Call made mid-build, 12-20 01:36 (orchestrator, answering t7218's question 1):** A: done. I pinned both on the main tree just now (Sao Paulo 925 L17 with --lines, NYC day-1 (1) L1 with --stopped; reasons name T-7112 and say single ways on load are T-7128's). Verify held-saves --landing on your ten saves and report Fate: done. Question: "Both group-B saves are intended T-7112 pins: B1 Sao Paulo 925 L17 (--lines: single 1744 run 1744-1740-1736-1764-1747 254.9m continues past crossover 1745 at node 1748 and goes automatic one-way R12, breaking stored return entry 24; 12 stops unchanged, turns at branch end 3 km east) and B2 NYC day-1 (1) L1 (--stopped: open two-way line whose return run fails at back[37] piece 24 nodes 25->19 one-way single with no stub turn entry_d=None; cycle.rs finds no cycle). The draft close check rejected Fate: done because those two pins are not yet in reference.json, and my brief forbids me from running "

Written 12-20 against master 3e9921a6c, read-only: held-saves was not run. Sources: the full run on master
(`artifacts/trainworld/scratch/orchestrator/held-master-2026-12-19.log`, verdict `a9b58df0...-e14d2bbe...-2fe7c175...`),
every verdict against references `8731ead` and `e14d2bbe`, the pin history in `held-saves/reference.json`,
notes/T-7112-heldsaves-diagnosis.md, and notes/T-7190.md "Diagnosis t7190d".

**Up front (9c):** five of the seven are explained by reading and need only pins. For the other two (Sao Paulo L17,
NYC day-1 (1) L1), reading narrows the cause to T-7112 but can't say which part of it or whether it is intended.
This plan names the one diagnosis run that settles them and how to decide each case. **Goals (9b):** nothing here adds
a refusal or an undo; no goal gets less true.

## Cause: all seven are T-7112 (75807370b), landed with only the landing set checked
- **Timeline:** the last clean full run was 12-19 15:14Z (verdict `72f6b023...-8731ead...`, 0 failures). T-7112 landed
  at 17:57Z. Its landing runs (`11dd5ac2`, `3e03326b`, `-landing`) saw only two of the eight saves fail (Helsinki 99
  rail, Helsinki 77 L30), and those two were pinned. The first full run after that (`d55aa2b7`, 19:30Z) shows the 7.
- **Elimination by build:** builds with T-7112 and without T-7139/T-7147 (the t7118 tree, launched 18:18Z; its own
  held-saves.mjs hashes to `1475faf9`, the key on `d55aa2b7` and `f59c51f4`) fail all 7. A build without T-7118 (key
  `7c0eb7b6`, `01c7bb6b` at 21:11Z) fails the same 7. Builds with T-7114, T-7137 and T-7154 but no T-7112 (`21fb661c`
  19:14Z, `6e01e2cc` 19:38Z, fitting t7121 and t7155) fail none of them. Their one failure is Helsinki 77 L30 back on
  its old route, which is expected after T-7112's pin. So T-7112 is in every failing build and in no clean one. This
  assumes those trees were not rebased between launch and their run. The figures match to the metre across five
  builds, so the failures are deterministic.

| Group | Saves | What it is | Verdict |
|---|---|---|---|
| A1 | Helsinki 95, 97, 105, 106: lost 58.1 m | Same change as Helsinki 99 (pinned 12-19, T-7112), on earlier and later days of the same world: the identical 58.1 m crossover 839 that the old load mend laid for Line 27 and that no line used. These saves fail on rail alone, with no route change | Pin `--rail-loss`, day-99's reason |
| A2 | Helsinki 75 L30 "Line 25": old run 1 442 m off at (2759412.6, 8263954.2) | Word for word Helsinki 77's T-7112 failure. Same line, same point, same 588.9 m route pinned on both at 12-18 | Pin `--lines`, day-77's reason |
| B1 | Sao Paulo 925 L17 "Line 2": new run 1 6811 m off | Run 1 now runs east on the other branch to its end about 3 km past the junction, comes back, turns again at the station near (-4802827, -2617350), then follows its old route. 12 stops unchanged. Stored length unchanged at 5535.6 m. Level 90, so the load's far-end relay (level 73 or below) doesn't apply | Run first |
| B2 | NYC day-1 (1) L1 "Line 2": stopped | Loads broken with `LinePath` and keeps its 10-entry path (T-7190 probe). T-7112 added three ways to get `LinePath`: changed single ways (ways.rs), the stub-turn trim (stubturn.rs `stub_for_walk`), and the new check across a closed line's wrap (validate.rs `check_run`) | Run first |

Read for B1: the shape fits the T-7112 plan's accepted line "an old save where a crossover had flipped automatic
singles two-way gets them one-way again on load". The line can no longer reach its platform's track going east, so it
turns 3 km away. Read for B2: net/cycle.rs checks a closed lap with `stubs_use_single` on the chain from its start,
while `check_run` now rotates the lap and checks across the wrap. If those disagree, it is a fault. Neither read is
proven.

## Simplest model and invariant
- **Invariant: the reference holds exactly what master's load gives on all 40 saves. Every difference is pinned with
  its reason, by the landing that makes it, on every save it touches.**
- Store once: the reference plus its pin history is the one record. No re-pin of the baseline (CLAUDE.md), no `--all`.
- Nothing simpler works. All 40 in every landing costs about 14 min per landing; the two big saves are 935 s of the
  1,251 s. Leaving the 7 failing hides the next real loss behind a red run. What T-7112's landing missed is two lines
  on saves outside the set (B1, B2), plus siblings of the saves it pinned. The landing set gains one of each kind of
  loss it missed.
- Track rules: 0 rows added, 0 removed. No track rule changes unless B turns out to be a fault (see B's fix case).

## Steps
1. **Orchestrator, now, main tree, master's WASM (no build):**
   - `node trainworld/checks/held-saves.mjs pin --wasm trainworld/app/src/wasm/track --rail-loss trainsworld-helsinki-day-95.save --why "<R1>" --rail-loss trainsworld-helsinki-day-97.save --why "<R1>" --rail-loss trainsworld-helsinki-day-105.save --why "<R1>" --rail-loss trainsworld-helsinki-day-106.save --why "<R1>"`
   - `node trainworld/checks/held-saves.mjs pin --wasm trainworld/app/src/wasm/track --lines trainsworld-helsinki-day-75.save:30 --why "<R2>"`
   - R1: "Intended (T-7112, as day-99's pin of 12-19): the 58.1 m is crossover 839 that the old load mend laid for Line 27 and no line used; Line 27 now turns on existing track, so the mend lays nothing; no route moves"
   - R2: "Intended (T-7112, as day-77's pin of 12-19): the load's far-end relay can now lay its turnback crossover, since a crossover no longer flips the two automatic singles two-way (R12); Line 25 turns at its last stop instead of about 440 m past it, 4 stops unchanged"
   - Stop rule: `approveFailures` refuses a rail pin whose failure doesn't match. `--lines` doesn't compare, so pin 75 only
     while the master verdict lists L30 as day-75's only failure (it does in `a9b58df0`).
2. **Builder, one diagnosis run (the run reading can't replace):** one temporary `#[ignore]` probe test in
   `wasm/mend_tests.rs`, deleted before finish. It loads both saves with `load_real` and prints:
   - NYC day-1 (1) L1: its stops and whether they close; which `check_run` step returns `LinePath`. The candidates are
     the three parts of `path_runs` (live entries, `steps_on_at`, `stubs_use_single`), the closed-lap wrap check, and
     `shunt_short`. Also print whether `net/cycle.rs` finds a lap for the same stops, and whether `check_run` accepts that lap.
   - Sao Paulo L17: the stored path before the load's mends against the loaded path; the `load_changes` row that replaced
     it; for each stored entry that no longer runs, the piece, `edge_way`, whether it or a neighbour is `crossover_across`,
     and its `run_through` length.
3. **Decide each from the run** (builder reports; orchestrator pins or files):
   - B1: the stored path breaks only because a single whose run now passes a crossover went one-way. Then it is the
     T-7112 plan's accepted change: pin `--lines trainsworld-sao-paulo-day-925.save:17` with that reason, "12 stops
     unchanged, turns at the branch end 3 km east to reach its platform track". If anything else broke or replaced a
     valid stored path, it is a fault: stop and report the piece and the step.
   - B2: the refusal is a wrong-way move with no stub turn, and cycle.rs finds no lap that `check_run` accepts. Then it
     is intended (goal Track 3, as T-6668's stopped pins): pin `--stopped "trainsworld-new-york-day-1 (1).save:1"`.
     If cycle.rs finds a lap that `check_run` refuses, or the reverse, it is a fault: the router and the validator
     disagree about a closed lap's wrap. The fix (its own task) is one helper in stubturn.rs that takes a path and
     whether it closes, called by both `check_run` and cycle.rs's closing check.
4. **Builder, same tree, after both B saves pass on master:** add `trainsworld-new-york-day-1 (1).save` and
   `trainsworld-sao-paulo-day-925.save` to `LANDING`, and change "eight saves" to "ten" in landing.md. The Helsinki
   siblings stay out: the landing set did catch their change on 77 and 99. That gap is pinning, covered in "Not asked for".

## Places that change
- `checks/held-saves.mjs` `LANDING`: two names added (adds 11.5 s of load to the landing set's 26.6 s; Sao Paulo's
  11.2 s becomes the longest, over game-day-212's 10.1 s).
- `docs/orchestrator/landing.md` "Land and archive a tree": the count.
- `held-saves/reference.json` (artifacts, not production): pins only, through `held-saves.mjs pin`.

## Readers, from a search
- `LANDING` (owner checks/held-saves.mjs:301): held-saves.mjs:454 (`--landing` names); checks/agent-tree.mjs:52 (import),
  :678 (dry-run count), :690 (runs `--landing`); docs/orchestrator/landing.md:54 ("eight saves").
- Reference pins (owner held-saves.mjs `publish`, `approveFailures`): held-saves.mjs `run`/`compare`; agent-tree.mjs:689
  `preparePins` (landing verdict only, and only with a load-path change, :683).
- `stubs_use_single` (owner stubturn.rs:410), only if B2 is a fault: net/cycle.rs:999; net/validate.rs:539, :564.

## Deletes
- The step-2 probe test, before finish.
- Nothing else. No pin is removed, and the Helsinki siblings are not dropped from the held set.

## What the player will see
Nothing. This changes the check and its record, not the game. On master since T-7112, Sao Paulo L17 already takes the
3 km detour and NYC day-1 (1) Line 2 already loads stopped. If either turns out to be a fault, its fix task says what changes.

## Not asked for
- After a landing pins held saves from its landing verdict, should the orchestrator run all 40 on master in the
  background (about 14 min, cached per build) and pin the same change on siblings in that round? It would have caught
  these five the same day. This is orchestrator practice, not a game change. I'd do it for every landing that pins.
- Sao Paulo L17 (if B1 is pinned): the line runs 3 km past a junction and back on load. Would she rather a load keep a
  turn at the station when the only new route has a long out-and-back? That would be a new load rule, so it is her call.

## Edit time and derived state
- Edit time: untouched. The landing check gains 11.5 s of load work, which costs about 1 s of wall time on 3 workers.
- Derived state: none added. Background: automatic single ways (`edge_infer`) and stub turns are re-derived at every
  load and not stored, so any change to their rule moves old saves. Storing which leg carries on is T-7128's design round.

## Production files
- `trainworld/checks/held-saves.mjs#LANDING`
- `trainworld/docs/orchestrator/landing.md`
- Temporary, deleted before finish: `trainworld/sim/src/track/wasm/mend_tests.rs` (probe test only)

## Done command and tests
- After step 1: `node trainworld/checks/held-saves.mjs --new trainworld/app/src/wasm/track` lists only the two B saves.
- After step 3: the same run gives 40 saves, 0 failures. Then `node trainworld/checks/held-saves.mjs --landing` gives
  10 saves, 0 failures. Don't land step 4 before this, or every load-path landing fails on the two new saves.
- `node --test trainworld/checks/held-saves.test.mjs`; `node trainworld/checks/gates.mjs --change tooling`.
- Fixture: the held saves themselves, through `load_real` (wasm/mend_tests.rs), as `t7209_her_legionowo_split_joins_on_load` does.
- Budget: no benchmarks; one cargo probe run; two held-saves runs (one full, about 14 min on 3 cores, and one landing run).

## Estimate and builder
- Similar runs: T-7112's held-saves diagnosis took 10.1 min and t7190d's probe 19.7 min (agent-tokens.jsonl). Diagnosis
  about 20-30 min. The LANDING and doc edit about 10 min, plus the held-saves runs. About 45 min in one run.
- Builder: Gemini Neon (track work). Pins are the orchestrator's, from the main tree. A fault in B is a new task with its own plan.

VERDICT: simplest
