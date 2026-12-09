I couldn't save the plan file because Write is turned off in this session. The full plan is below for the orchestrator to save as `trainworld/notes/T-5863-plan.md`. It comes from reading master 9e704aec2 and the trees in `.tw-trees`. I ran only read-only commands (a `git status` on three trees and two file reads) and built nothing.

**Short version:** T-5863 is four jobs of different kinds, about 190-250 minutes in all, so it splits by landing. T-5863 keeps the 14 switched-off tests. I also found a bigger hole than the review did: every test built on a scene runs with the rule checks off. That becomes new task A. The rule-check gate (new task B) and the moot-report recheck (new task C) are separate tasks.

# T-5863 plan: the switched-off track tests back on (and how the rest of T-5863 splits)

Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`, `checks/`, `docs/` or `app/`.

| Task | Landing | Builder | Minutes |
|---|---|---|---|
| **T-5863** (keeps the id) | The 14 switched-off tests back on, with one helper for a fixture's raw step | Neon | 50-70 |
| new A, {after:T-5863} | Tests built on a scene keep the rule checks on | Neon | 60-90 |
| new B | The track rules check blocks a landing (tooling and doc rows; net delete) | Neon | 35-45 |
| new C, {after:T-5916, T-5687 and T-5855} | Recheck the six reports closed 12-07 as moot (game check, no code) | Sonnet | about 45 |

## What the task text gets wrong (read before launching)
- **T-5490 switched the 14 tests off, not T-5599.** See notes/T-5490.md:30 and :38-41, group "A1": a setup's raw retrack moves a rail and trips I3. T-5599 and T-5806 then closed without them.
- **The 40-rule cap is gone.** Her 12-07 call (T-5716, notes/T-5716.md:21-23) deleted the caps from Part C and from checks/track-rules.mjs. Nothing needs renumbering.
- **The R42 clash is gone.** T-5685's plan now adds R46 (notes/T-5685-plan.md:124).
- **The bigger hole: `scenes.rs:81` calls `invariants::set_on(false)` when a scene finishes.**
  - Since T-5490 made the checks start on in tests, every test built on a scene runs its own edits and its world's drop with I0-I4 off. That is 83 scene calls in 18 files, plus the `use` imports in lanes, polylines, platform_cover, rebuild, runrows and offset.
  - How it happened: scenes landed 06:32 on 12-07, when the default was off (T-5583, 06:54, "ON = false"). T-5490 flipped the default at 14:34 and left scenes.rs:81. T-5599 (12-08) then moved more tests onto scenes, and they lost their checks.
  - Some tests turn the checks back on by hand: invariants_tests.rs:180, :205, :225 and save/tests.rs:2019.
  - This is new task A.

## 1. Simplest model and invariant (T-5863 and A)
- **Invariant:** while `cargo test` runs, every test edit and every dropped world passes I0-I4, with two exceptions:
  - (a) a world whose test breaks a rule on purpose (`allow_invariant_breaks`, already exists);
  - (b) a fixture step that uses a raw `Op` to lay something no player tool can (an old save's unjoined singles, a 16-track piece, per-track ways on a drawn piece). It runs inside `a.unchecked(|a| ...)`.

  Nothing in tests flips the thread switch `ON` except the switch's own test (`off_keeps_nothing`).
- **One owner each.**
  - The thread switch `ON` (invariants.rs:40) is production's cost switch, set by the clock worker's `set_invariants` (wasm/invariants.rs:11-13). It starts on in tests.
  - The world flag `TrackWorld.invariants` (world.rs:409) is the tests' judgement switch. Only `allow_invariant_breaks` (permanent) and `unchecked` (scoped; restores what was there) write it.
  - These are not two copies of one fact. One says whether checks cost time; the other says whether a break fails the test.
- **Why nothing simpler works:**
  - **Rebuild the setups with player tools** (T-5599's rule). T-5490 tried twice for `chain`/`lay`/`triple` and failed (notes/T-5490.md:60). Two shapes have no player path at all: an unjoined pre-join save (lanes_tests.rs:17-27) and a 16-track piece, which the route tool refuses (notes/T-5490.md:61).
  - **Call `allow_invariant_breaks` on the 14 worlds.** That also switches off the checks on the tests' own edits (add_route, set_line, add_station, undo), and those edits are what the tests exist for.
  - **Teach I3 to skip raw ops.** The probe can't tell a test's raw op from a tool's internal one: the route tool calls `convert_node` (wasm/route.rs:934, :1902, :1983, :2144, :2287, :2353).
  - The scoped pause already exists once, inline (offset_tests.rs:1972-1975, from T-5620). Naming it once is the fold.

## 2. Steps, T-5863 (test files only)
1. **invariants_tests.rs:** beside `TrackApi::allow_invariant_breaks` (:39-43), add:
   ```rust
   /// A fixture step that lays by a raw `Op` what no player tool can (an old save's shape, a raw relay): its rule
   /// breaks are not the test's, and the checks are back on after it.
   pub(crate) fn unchecked<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
       let was = std::mem::replace(&mut self.w.invariants, false);
       let r = f(self);
       self.w.invariants = was;
       r
   }
   ```
   - This works because `test_noted_clean` takes and drops the notes when the world flag is off (:20-23), and `test_lines_clean` returns early (:28).
   - Add "or a fixture's raw step (`unchecked`)" to the rule comment at :9-10.
2. **offset_tests.rs `t5418_side_joined`:** the inline save and restore at :1972-1975 becomes `a.unchecked(|a| a.w.apply(Op::Batch(Op::lay(e, d).to_vec())).unwrap());`.
3. **lanes_tests.rs:**
   - Put the loop in `unjoin` (:19-27) inside `a.unchecked(|a| ...)`. That covers `network()` (:38), so all 7 tests built on it, and `t3137_save_keeps_joins` (:554).
   - In `t3951_track_ids_stay_put`, put the raw single-to-double relay at :103 inside `unchecked`.
   - Remove the `#[ignore]` at :50, :84, :112, :148, :183, :319, :534 and :588.
   - Keep `allow_invariant_breaks` at :115 and :205: those tests drop moves and turns on purpose.
4. **trackpaths_tests.rs:**
   - In `lay` (:35-44), put the `a.run(Op::Edge ..)` at :43 inside `unchecked`. Its callers that already pass lose nothing, because the relay is the fixture. They are trackpaths :62, :108, :166-169 and conns_tests.rs :54-55, :81-82, :107-108, :127-128, :145-146, :169-170.
   - In `t4033_stations_...`, remove the `#[ignore]` (:128). Put the raw relays at :134-136 and :138-140, and the `a.undo()` of the second one at :144, inside `unchecked`.
5. **conns_tests.rs:** remove the `#[ignore]` (:42). **`convert` (:24-31) stays checked.** The route tool applies `convert_node`'s output on a real edit, so a rail it moves is a finding.
6. **trackplat_tests.rs:** put the relay loop in `triple()` (:32-36) inside `unchecked`. Remove the `#[ignore]` at :101 and :146.
7. **addtrack_tests.rs `t4024_side_and_refusals`:** put the 16-track relay `a.run(Op::Batch(..))` at :196 inside `unchecked`. Remove the `#[ignore]` (:184).
8. **plats_tests.rs `t5244_...`:** put the loop relay (:518-524) inside `unchecked`. Remove the `#[ignore]` (:483).
9. **docs/track-rules.md R2 (:56):** the Check cell changes from `none yet` to `` `wasm/addtrack_tests.rs` `t4024_side_and_refusals` `` (16 tracks are held, the 17th is refused). This closes the review's "R2 has no check" hole.
10. **Sorting what still fails** (her 12-06 rule, as in notes/T-5490.md):
    - A hand-built raw step not yet wrapped: wrap it.
    - A break the test makes on purpose: `allow_invariant_breaks` on that world.
    - A break in a player tool call, or in production code the test calls (`convert`), is a real bug. Don't fix it. The test keeps `#[ignore = "T-????: <shape and break>"]`, and the report gives a title, context and goal for the orchestrator to file.
    - Stop rule: after two runs with the same failures and nothing new learned, stop and report.

## 3. Readers, from a search, with one owner each
- **`TrackWorld.invariants`** (world.rs:409; set true in world/load.rs:17). Owner: `allow_invariant_breaks` and `unchecked` in invariants_tests.rs.
  - Writers: invariants_tests.rs:13; offset_tests.rs:1972-1975 (folded in step 2).
  - Readers:
    - invariants_tests.rs:21-22, `test_noted_clean` (called from world/history.rs:1091);
    - invariants_tests.rs:28, `test_lines_clean` (called from history.rs:1036);
    - invariants_tests.rs:53, `Drop`.
- **`allow_invariant_breaks()` callers** (unchanged): invariants_tests.rs (5), anchor_tests.rs (2), balloon_tests.rs (1), lanes_tests.rs (2), mend_tests.rs (3), offset_tests.rs (2), oneleg_tests.rs (2), stop_pass_tests.rs (1), t5466_tests.rs (1), world/impact_tests.rs (7).
- **The thread switch `invariants::set_on`.** Owner: production's `set_invariants` (wasm/invariants.rs:12), and `cfg!(test)` in tests (invariants.rs:40).
  - Test callers: scenes.rs:24, :81; invariants_tests.rs:180, :189, :205, :213, :225, :238, :246, :356, :358, :382, :385; save/tests.rs:2019, :2028; offset_tests.rs:2423, :2425.
  - T-5863 changes none of them; task A does.
- **The 14 `#[ignore = "T-5599: ..."]`:** addtrack_tests.rs:184; conns_tests.rs:42; lanes_tests.rs:50, :84, :112, :148, :183, :319, :534, :588; plats_tests.rs:483; trackpaths_tests.rs:128; trackplat_tests.rs:101, :146. None left after this landing.
- **Raw fixture steps that get wrapped:**
  - lanes `unjoin` (:19-27; callers :38, :554) and lanes :103;
  - trackpaths `lay` (:35-44; callers above) and trackpaths :134-144;
  - trackplat `triple` :32-36;
  - addtrack :191-196;
  - plats :518-524;
  - offset_tests :1972-1975.

## Deletes
```
## Deletes
net lines: <= 0
```
- Only test files and one doc cell change, so no non-test source line moves.
- What goes: the 14 `#[ignore = "T-5599: ..."]` attributes, and the inline copy of the pause at offset_tests.rs:1972-1975.
- Done check: no `T-5599` left under `trainworld/sim/src` (Grep).

## 5. What the player will see
Nothing. Only test files and one cell of the track rules page change: no game code, no strings, no changelog item. Tasks A and B are the same. Task C changes nothing; it checks that six old reports stay fixed.

## 6. Edit time
- Nothing is added to the game: no whole-world scan inside a loop over stops, pairs or lines, no skipped cache, and no whole-save work per edit or preview.
- Test time rises a little. On 14 small worlds, I3 samples 5 points per track of each touched piece on every edit, and I1/I2 run on the lines the edit touched.
- Task A adds the same checks to about 100 scene tests. T-5490 turned them on for 1600 tests with no timing problem noted.

## 7. Derived state
None. `unchecked` saves and restores the one world flag; nothing is copied or kept in sync.

## 8. Production files, T-5863
- sim/src/track/invariants_tests.rs, wasm/offset_tests.rs, wasm/lanes_tests.rs, wasm/trackpaths_tests.rs, wasm/conns_tests.rs, wasm/trackplat_tests.rs, wasm/addtrack_tests.rs, wasm/plats_tests.rs
- trainworld/docs/track-rules.md (R2's Check cell only)
- **Overlap:**
  - t5475 (running) changes addtrack_tests.rs, so launch after it lands.
  - t5914 (running) touches none of these files.
  - Tree `invariants-on` (12-06) holds only an old notes/T-5490.md edit and copied game json. It's stale, not an overlap.

## 9. Done command, tests, fixtures
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (changed modules). No `--full`: only tests change, and the landing runs the full suite itself (checks/agent-tree.mjs:628).
- Grep: no `T-5599` under trainworld/sim/src.
- `node trainworld/checks/track-rules.mjs` (R2's new cell resolves).
- `node trainworld/checks/gates.mjs --change refactor`
- Fixtures: none new. Each test keeps its own setup, with the raw step now marked. A real bug found in step 10 is reported, not chased further.
- Budget: the "Trip figures, sim" row, but tests only: no NYC figure diff, no benchmarks, no game run.

## 10. Estimate and builder
- **Similar finished work** (launches.jsonl, landings.jsonl):
  - T-5490 Stage B (switch checks on, sort 53 failures): 34 min.
  - T-5545 (8 tests back on, plus a fix): 66 min.
  - T-5620 (11 I3 tests sorted over 2 runs): about 117 min.
  - T-5599 L1 (setups onto scenes): 32 min.
- **T-5863: 50-70 min, Gemini Neon.** Mostly mechanical wrapping and one changed-module run, then sorting whatever is real. The likeliest real findings are `convert` in conns and the undo in t3951.

## The other three tasks, for `tasks.py add`

**A. {L:track-rework} {after:T-5863} Tests built on a scene keep the rule checks on** (P1)
- Context: scenes.rs:81 switches the rule checks off for the rest of every test that builds a scene. This has been true since T-5490 made them start on (12-07), so about 100 track tests run their own edits unchecked.
- Goal: every test edit on a scene is checked, as T-5490 meant, and each break is fixed, allowed on purpose, or filed.
- Steps:
  1. scenes.rs: delete `invariants::set_on(true)` and `take_noted()` in `Build::on` (:24-25), and `set_on(false)` in `finish` (:81).
  2. invariants_tests.rs: delete the pairs that only undid the scene's switch-off (:180/:189, :205/:213, :225/:238).
  3. save/tests.rs:2019/:2028 and offset_tests.rs:2423/:2425:
     - delete the `set_on(true)`;
     - keep a `set_on(false)` only where a raw step follows that the test means to leave unjudged, otherwise delete it too.
  4. Leave these alone:
     - :246 (`off_keeps_nothing`, the switch's own test);
     - :356/:358 and :382/:385 (a pause so only the probe judges a raw split).
  5. docs/test-scenes.md:12 becomes "Rule checks as it is built, and after: the test's own edits stay checked."
  6. Run `agent_cargo.py test --full` once, then sort failures by T-5863's step 10.
  7. Stop rule: if the first run has over 20 failures, sort them into groups, ignore each group naming one placeholder task, and report (as T-5490 Stage B did).
- Overlap: save/tests.rs (t5914) and the runs, turns and impact tests (t5475). Launch after both land.
- Neon, 60-90 min.

**B. {L:track-rework} The track rules check blocks a landing** (P1; tooling, a net delete under the freeze)
- **Context.** checks/track-rules.mjs only prints a line at landing (checks/agent-tree.mjs:615-618). It was waiting on T-5484, which closed 12-09. The rules page has problems nobody sees.
  - Row issues expected from reading: R18 (two sentences, 38 words), R22 (31 words), R27 (38), R42 (38), R44 (33), E7 (37).
  - Broken links expected:
    - `t5796_*` (E16), `t5610_*` (R41) and `t4909_*` (R44);
    - `checks/t671-station-snap-check.mjs` (R43): the resolver looks only under sim/src/track.
  - checks/track-rules.test.mjs:12-22 already expects zero problems, but no landing runs it.
- **Goal:** a landing that touches track code, page code or the rules page is refused while a row breaks its shape or names code that is gone.
- **Steps:**
  - **gates.mjs:** import `checkDoc` and add `trackRulesGate(dir, files)`, run in `sourceGates`.
    - It runs when a file changed under `trainworld/sim/src/track/` or `trainworld/app/src/`, or `trainworld/docs/track-rules.md` changed.
    - On failure it throws the problem list plus "a row is one sentence of at most 30 words with at most one condition, and its Code and Check name files and symbols that exist".
    - The summary line adds ", track rules ok".
    - gates.test.mjs's temp-dir case passes no such file, so it is unchanged.
  - **agent-tree.mjs:** delete the import (:49) and the report-only block (:615-618).
  - **track-rules.mjs:**
    - The header (:1-2) says gates.mjs enforces it.
    - Delete `KINDS`, `ID_KIND` (:10-11), `countRows` (:25-29) and `trackRulesLine` (:91-96). The counts only fed the caps her 12-07 call removed.
    - `checkDoc` returns the list of problems.
    - `resolveFile` (:51) resolves `checks/<name>` under trainworld/checks, as it already does for `walk.mjs`.
    - The CLI prints the problems and exits 1 on any. It no longer reads `--enforce`, and an old command line that passes it still works.
  - **track-rules.test.mjs:** :12-22 becomes `assert.deepEqual(checkDoc(real), [])`, and :41-52 gains one `checks/x.mjs` case.
  - **docs/track-rules.md**, rule text only, meaning unchanged. These are drafts; the builder may reword within 30 words and one sentence:
    - **R18:** "A line is a closed stop list of run 0 out and run 1 back, each stop naming station, single track and side; an open line's runs share each end."
    - **R22:** "A pinned stop keeps the station, track and side the player clicked and is never redirected; at a shared end, the arriving copy's pin wins."
    - **R27:** "A train turns back only at a track end, a crossover, a stub move, or by shunting train length + 40 m onto built two-way track past a switch."
    - **R42:** "A station is refused where its platform would reach a joint it cannot run on across." The bare-end note moves to the Code cell: `` `world/join.rs` `unjoin_near` `` for bare-end and node stations, "(until T-5860)". Check T-5860 and T-5914 for which one removes it.
    - **R44:** "An Auto stop whose station does not serve its run's way stands at the complex station it last stood at while that still serves, else the nearest."
    - **E7:** "Short throat turn legs leave track sections, so the station's Turning resource sets the turn's rate: 30 tph at Terminals, 15 at plain ends, +25 s on another line's platform."
    - Drop the three `_*` tokens. The file stays named, and R41 keeps its other named tests.
    - The header (:1-6) drops the list of finished stages and keeps the `(target: T-…)` sentence.
    - Part C (:154-155) states the gate.
  - **DECISIONS.md:52:** the "10% hysteresis" and `docs/checklists.md` are gone (her 12-07 call, T-5716). The line should say rows are checked at every landing that touches track. Re-read the file right before editing.
- No new rule ids, so there is no clash with T-5685's R46 or T-5878's E19.
- **Done:** `node trainworld/checks/track-rules.mjs` (0 problems), `node trainworld/checks/track-rules.test.mjs`, `node trainworld/checks/gates.test.mjs`, `node trainworld/checks/gates.mjs --change tooling`.
- **Deletes:** `symbols: trackRulesLine`, `net lines: < 0` (checks/ about -15 to -20).
- **Overlap:** t5475 may edit R36's cell when it lands, and T-5863 edits R2. Both are text-only rebases.
- **Builder:** Neon, 35-45 min.

**C. {L:track-rework} {after:T-5916, T-5687 and T-5855} Recheck six track reports closed as moot** (P2)
- Context: on 12-07 Anita closed T-5632, T-5633, T-5635, T-5636, T-5639 and T-5642 as "likely moot after the track rework; recheck if reported again". The Fable review (12-08) asked for one recheck before beta.
- Goal: each one is either gone on a small new game, or refiled with the shape that still shows it.
- Sonnet with play.mjs, one short game run per report, no code, about 45 min.
- Her words were "if reported again", so closing C without running it also fits her call.

## Gaps, with owners
1. Real bugs that step 10 or task A turns up: filed from the worker's report (orchestrator).
2. A third save (boblovespi) in the real-save test: already moved to T-5791.
3. Left-hand running and trams in the weird-case set (a guess in the Fable review): not taken here, no owner.

No question for Anita.

VERDICT: simplest
edit time ok
derived state: none
visible: nothing
gaps: the scene switch-off (task A) is a bigger hole than the 14 tests; the cap and the R42 clash in the task text are stale; real bugs the re-enabled checks find get filed, not fixed, per her 12-06 rule
