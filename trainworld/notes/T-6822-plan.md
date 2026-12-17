# T-6822 plan: a crossover between two one-way singles gives a line its turnback

**Call made mid-build, 12-17 11:27 (orchestrator, to t6822):** Your fixture fixes are right: create the empty line before the first tap, and find the lower single 295 by sampling along its curve (check the five picks are 290/294/289 upper and 292/295 lower). Then rerun the named test on master's routing and confirm the refusal is NoRoomForCrossovers at Friesenstrasse. If the fixture still doesn't reproduce after two more tries, stop and report the shape you need. Once it reproduces, build the plan (notes/T-6822-plan.md with its check fixes), run agent_cargo.py test --full plus the ignored her-save test by name, and report. On failing tests: fix your own code and carry on; stop and ask only before changing a test's expected result, loosening or skipping a check, or changing a rule.

**Call made mid-build, 12-17 11:39 (orchestrator, to t6822):** You've run t6822_her_friesenstrasse_turns_at_her_crossover 3 times without a pass. If the failure you see now is the expected one on master's routing (the second stop refused with NoRoomForCrossovers at Friesenstrasse), say so in one line and go on to build the plan. If it is still the fixture (wrong line, wrong piece picked, a different error), stop now and report the exact error and the shape you need; don't try another fixture variation.

**Call made mid-build, 12-17 11:41 (orchestrator, to t6822):** Your connection diagnostics show the plan's directions were backwards for this layout, not a fault in the rule: each single must run the same way as the double and quad track it continues. First read the singles' directions as stored in her save; if they are already one-way, keep them. Otherwise set 290/294/289 and 292/295 to the way of the track each joins at 332 and 321 (so OneWayReach can't occur). One try: if the baseline then gives NoRoomForCrossovers at Friesenstrasse, build the plan and run the full suite plus the ignored test; if it gives anything else, stop and report the error. On failing tests: fix your own code and carry on; ask before changing an expected result, loosening a check, or changing a rule.

**Call made mid-build, 12-17 12:13 (orchestrator, to t6822):** Heads-up: tree t6822 and tree t6827 both change sim/src/track/wasm/rebuild_tests.rs (t5009_wider_track_to_double_and_single). Keep going; whichever lands second rebases (agent-tree.mjs rebase) and keeps both edits, with the test's expected results unchanged unless you report why.

**Call made mid-build, 12-17 12:15 (orchestrator, answering t6822's question 1):** Yes: the plan's stop rule is about the shape, not the file, so it covers this rebuild_tests case too. Use stub_crossover || is_crossover_single in one predicate, keep every t5009 assert unchanged, and name this shape (a host crossover after a quad-to-double rebuild whose leg no longer carries on past node 8) in your report and notes, so a later task can fold the two tests into one. Then finish the full suite and report. Question: "T-6822: Full suite only failure t5009_wider_track_to_double_and_single. After constructed quad to double rebuild, real host crossover 7 still links 0/0 and 6/1, is_crossover_single true, but 6/1 no longer continues to 5/1 at node 8. Thus it is not a branch at both ends and the line breaks. Plan allows keeping is_crossover_single as an alternative for this failure in stubturn_tests or wrongway_tests only. May I extend that call to this identical shape in rebuild_tests? Recommend stub_crossover || is_crossover_single to keep the existing valid host turn and every assert. Alternative is a separat"

**Call made mid-build, 12-17 12:28 (orchestrator, to t6822):** Review findings: artifacts/trainworld/gemini/t6822-review.md (Neon, FIX - 1 finding, no plan change): turn_step_clear's single != o skip lets stub_walk step onto a non-host crossover, Y-fork or hand-linked branch within 450 m. Fix it in the one place (skip only the walked single itself), add the test the review describes, run agent_cargo.py check, the full suite and the ignored Berlin test by name, and report Fate: done if all pass. Same failing-test rule as before.

**Why this is a model change, not a patch.** Her case never runs through Berlin-only code. It removes the one place
where stub turns ask how many tracks a piece holds, which the rest of the game stopped asking at R1.
- **Adds:** one small test, "this single branches off a track at both ends". It is the track rules' own definition of
  a crossover.
- **Removes:**
  - both piece-count gates;
  - the "set one way is never reversed" exception, which never held on doubles;
  - the stub code's use of the host-geometry crossover test.
- **Net:** the stub rule gets shorter, and no new state or walk is added.

Written 12-17 against master 306bead2c. Paths are under `trainworld/sim/src/track/` unless they start with `app/`.
Nothing here was run. Diagnosis: `artifacts/trainworld/review/xover-turnback-2026-12-17.md`.

## Her case
- **Track (her save `trainsworld-berlin-day-48.save`).** Friesenstrasse sits on double 291 (331-332), whose west end
  is bare. At 332 the double splits into two singles. The upper single is 290, 294 and 289 (332, a plain joint at 329,
  then 335 to the quad at 321). The lower single is 292 and 295 (332, then 334 to 321). Her crossover is single 293
  (334-335).
- **Her words, 12-17 about 11:05.** With the singles two-way the line works. When she sets them one-way again, "it
  once again prevents me from running the green line at all/ adding any second stop ... says 'no room for a turnback
  crossover at friesenstrase'".
- **The move she expects is a stub turn (R73).** A train comes in westbound on the upper single. At 335 it takes 293
  to 334. It runs west against the way of 292 and of 291's south track into the platform, turns, and leaves
  eastbound on the lower track its own way. This is the far flavour in `stubturn.rs`.
- **Why it isn't built.** `stubturn.rs` gates on the track count of a piece:
  - `stub_at` returns when the target piece has fewer than 2 tracks.
  - `stub_walk` skips pieces with fewer than 2 tracks.
  - `stub_part` only walks 293 as a crossover if `is_crossover_single` holds, which needs a host piece of 2+ tracks.
    In the other branch, a single with one link at each end is cleared.
  - The module's comment gives the reason: "Single track set one way is never reversed down".

## Simplest model and invariant
- **Invariant.** Whether a train can turn back depends on the tracks, never on how they are grouped into pieces
  (R1). A stub turn may run against the way of any one-way track, single or not, from its crossover to the platform.
  For a stub turn, a crossover is any single that, at both of its ends, branches off a track that carries on past the
  node. The track-rules Words already define it so: "two branches facing each other that join two parallel tracks".
- **What a lone one-way single gets.** A one-way single with no such crossover onto a track of the other way is
  never run wrong-way. Its ends only carry on, so it starts no stub turn. Only the "set one way" protection goes, and
  that already never held on doubles: there `stub_walk` runs against a set way today. Her 11:05 message asks for
  exactly this. A single she set one-way beside its opposite track should still turn trains at her crossover.
- **Why not the pair helper** (follow each single back to one double's two tracks):
  - It adds a walk, and the walk cannot step past a branch. At node 335, both 294 and 293 carry on from 289, so
    `corridor.rs#track_step` returns None there.
  - It would also be a new relation to recompute on every edit.
  - The crossover test above is local to the single's two end nodes and reads only stored joins (`linked_ends`).
    The stub turn's own way checks (`stub_for_walk`'s arrival and far flavours) already demand opposite ways.
- **Nothing stored or derived is added.** Stub turns are already rebuilt per edit by `update_stub_turns` over the
  touched track (`derive.rs`). In test builds `derive.rs` asserts they equal a full recompile.

## Track rules
- **Rows added: 0. Rows removed: 0.**
- R1 and R73 need no word changed. R73 never limited wrong-way running to 2+ tracks; the limit lived only in
  `stubturn.rs`.
- The row is R73's Code column: it already names `stubturn.rs stub_at`. Its Check column adds the new test name.
- The module comment's sentence "Single track set one way is never reversed down" is deleted (see Deletes).
- **An ack for her.** This changes what a player reasons about: where trains can turn back on one-way single track.
  The orchestrator files an ack ("big design", CLAUDE.md "Decided, then acknowledged"). The work doesn't wait for it.

## Changes
- **stubturn.rs#stub_part**
  - The stub code's crossover test (`xo`) stops being `is_crossover_single`, which asks for a 2+ track host. It
    becomes one private predicate beside `stub_links`. A single is a crossover when it links exactly one track at each
    end, and that track also links another piece on the single's side, so the single is one leg of a branch at both
    ends. Her 293 is one: at 334, 292 links 295 and 293; at 335, 289 links 294 and 293.
  - A host crossover meets the same test: the track carrying on past its end links both the host track and the
    crossover. So this one definition replaces the old one here rather than sitting beside it.
  - Forks (a single linking 2+ tracks) keep their path.
  - **Stop rule:** if an existing test in `stubturn_tests.rs` or `wrongway_tests.rs` fails because a host crossover
    is not a branch leg, keep `is_crossover_single` as an alternative and report which shape failed.
- **stubturn.rs#stub_at**
  - The fewer-than-2-tracks return also lets a single through when it runs one way (`edge_way` not 0).
  - `push_shunt_legs` keeps its 2+ gate (see Readers).
- **stubturn.rs#stub_walk**
  - The `count < 2` skip lets a one-way single through.
  - A two-way single still ends the walk. Trains already run both ways on it without a stub, and this keeps walks
    off two-way single-track lines (edit time).
- **stubturn.rs#stubs_use_single**
  - A "single" there means the stub's crossover, which the train runs its own way. A wrong-way leg can now be a
    single (her 292), so count a single only where `track_of(p)` holds.
  - Without this, a cycle through her stub is thrown away at `cycle.rs:929`. At the wrong-way 292 leg the function
    asks for the X move and finds none.
- **stubturn.rs, module doc**
  - "The rule" paragraph: W follows a one-way track of any count. A crossover is a host crossover single or a
    single that is a branch leg at both ends. The sentence on single track set one way goes.
- **compile.rs#rekeyed_on**
  - Its comment "A single could not carry a stub leg" becomes false; reword it. The code needs no change: a wrong-way
    leg resolves through `entry_track` and is not rekeyed.
- **docs/track-rules.md R73:** the Check column adds the new test.

## Readers, from a search (owner: `stubturn.rs`, `StubTurns` on `Network`)
These read the stub tables by entry and never by piece track count. They need no change; the tests below cover them.
- moves, wrong-way runs and turn checks:
  - `compile.rs:1245`, `:1356` (`stub_move_ok`, R58 `end_moves`: the badges on 293's ends go away)
  - `net/cycle.rs:743` (`stub_steps`), `:929` (`stubs_use_single`, changed), `:1272-1273`, `:1320` (`wrong_cost`)
  - `net/validate.rs:493`, `:501` (`stubs_use_single`), `:691` (`turnless`)
  - `net/stations.rs:866` (`stub_turns_into`), `platgoal.rs:64` (`stub_arrivals`)
  - `service/build.rs:193` (`wrong_slow`)
  - `wasm/order_table.rs:86`, `:185` (`stub_steps`), `wasm/turns.rs:601` (`slow_turn_at`)
  - `throat.rs:46` (`stub_leg_d`, R61: a single leg used both ways is held both ways, as it should be)
- Rebuilding stub turns: `net/derive.rs:238` (`update_stub_turns`), `:404` (the test-build check);
  `pair_walk.rs:16` (`stub_links`, unchanged, so pair walks stop where they do today).
- **Not changed, and why.** These are the readers the coordinator named. Each asks a different question.
  - **`host_run` / `crossover` / `is_crossover_single` / `crossovers_on` / `orphan_host` / `mark_laid_crossovers`**
    answer a geometry question: "a single drawn beside a 2+ host, and that host's pieces".
    - Callers: capacity diamonds `capacity.rs:887`; marks `compile.rs:915`, `wasm/saves.rs:275`; spread
      `net/spread/way.rs:159,280,290,428`, `net/spread.rs:1409`.
    - Lengthening: `wasm/stations.rs:1503`, `net/stations.rs:1216`.
    - Turns: `wasm/turns.rs:178,403,732,760`.
    - Crossovers: `wasm/crossovers.rs:417,488,776,1146,1353,1901,2205`.
    - Drawing and connections: `net/corridor.rs:106`, `net/derive.rs:521,525`, `net/conns.rs:281,1423`,
      `net/edit.rs:183`, `wasm/crossings.rs:315`, `wasm/draw.rs:83`, `wasm/route.rs:755`.
    - Others: `wasm/edits.rs:453`, `wasm/lines.rs:769,1755`, `wasm/oneway.rs:317`, `world/impact.rs:274`,
      `loops.rs:44`, `net/cycle.rs:1173`.
    - Her 293 has no host, so none of these apply to it. A drawn single between two singles is selected and deleted
      as a piece today (goal Track 7 unaffected).
  - **`Track::partner`** (`compile.rs:72`, `partner_entry` :485, `paired_partner` :433, `rekeyed_on` :472, `vias.rs:87`,
    `:108`, `gap_pass*`, `tracks.rs`): the return run's track within one piece. Stub turns don't read it.
  - **`shunt.rs:112`, `:115`, `:149`, `:193`, `:216`, `:242` and `push_shunt_legs`:** these handle shunts (R27: a train
    length plus 40 m past a branch), on a host's tracks. Her turnback is a stub at the platform. A shunt on split
    singles is unseen and unasked: no change.

## Deletes
- `stubturn.rs` module doc: "Single track set one way is never reversed down (Precedence Rule 1)."
- `stubturn.rs#stub_part`'s call to `is_crossover_single`: stub turns no longer read host geometry.
- `stubturn.rs#stub_at`'s and `#stub_walk`'s piece-count gates, as gates on count alone. They become the one-way
  test.

## Tests (what each must show)
- **mend_tests.rs `t6822_her_friesenstrasse_turns_at_her_crossover`.** Uses her save. Copy it to
  `artifacts/trainworld/scratch/t6822/fetched/trainsworld-berlin-day-48.save` and allow the env override `T6822_SAVE`,
  as `t6551_her_berlin_save_node1` does. Load with `TrackApi::load`.
  - Find the upper and lower singles by position (`scenes::piece_near`) and set them one way as she did:
    `set_edges_oneway`, upper westbound and lower eastbound, which is her "force the outer tracks to one-way".
  - Turn automatic crossovers off. Make a new line and `toggle_stop` Friesenstrasse, then Golssener Strasse
    (`scenes::station_named`).
  - The second stop is accepted (0). The line is not broken and `check_line` is ok.
  - Its path holds a wrong-way leg (`stubturn_tests::wrong_way`) on the lower single, and no track's way changed (R31).
  - **Step 1, before any fix.** On master the same calls must refuse with `NoRoomForCrossovers` at Friesenstrasse.
    If they don't, stop and report what master does.
- **stubturn_tests.rs `t6822_split_singles_turn_at_a_drawn_crossover`.** The same shape, laid by hand with the scene
  helpers:
  - a double station with a bare end 40 m past its platform;
  - two singles from its other end to a double further on;
  - those singles set one way;
  - `draw_xo` between them, near end to the far track.
  - `cycle` closes with a wrong-way leg on a single and is `continuous`.
  - **Second half:** the same layout without the crossover gives no cycle. A one-way single with no crossover onto
    its opposite track is never run wrong-way.
- **Existing stub tests pass unchanged:** `stubturn_tests.rs`, `wrongway_tests.rs`, `turns_tests.rs`. In test builds,
  `derive.rs:404` checks every edit's stubs against a full recompile.

## What the player will see
- Where a double splits into two one-way singles and a crossover joins them, a line ending at that station turns back
  over the crossover.
- The "No room for a turnback crossover" refusal she met goes. The diverging and converging badges on that
  crossover's ends go too.
- Nothing changes on a double. No new player text.
- Changelog: one fix item: "A crossover drawn between two one-way single tracks now lets a line turn back".

## Not asked for
- Should a way the player set on a double's track also never be run against? Today it is, and this plan leaves it.
- Should the automatic turnback crossover be laid across two singles after a split (T-6823, P3)? It is sized in the
  diagnosis at about 2-3 hours after this lands.

## Edit time and derived state
- **Edit time ok.** No new whole-world scan.
  - Stub parts are already rebuilt over the touched track each edit.
  - The new branch-leg test reads two nodes' stored links.
  - Walks go onto a single only when it is one way, and stop at a two-way single.
- **Derived state: none new.** `StubTurns` stays derived, and the test-build equality check at `derive.rs:404`
  covers it.

## Fixes from the plan check (notes/T-6822-check.md, Neon, PASS WITH FIXES)
- `pair_walk.rs#turn_step_clear` (called from `stub_walk`) loops over every port at the node without skipping the
  walk's own track. A one-way single as the walked piece now meets itself there and blocks the walk at node 332: skip
  the walked single (`single == e || single == o`).
- In `stub_at` and `stub_walk` the opened gate is "exactly one track and one way" (`count == 1 && edge_way(e) != 0`),
  so pieces with no line track (busways) stay out.
- The her-save test loads an untracked save, as `t6551_her_berlin_save_node1` does: mark it `#[ignore = "..."]` the
  same way, and run it by name with `--ignored` beside the full suite (Done command).

## Production files
- `trainworld/sim/src/track/stubturn.rs#stub_part#stub_at#stub_walk#stubs_use_single`, plus the module doc
- `trainworld/sim/src/track/pair_walk.rs#turn_step_clear`
- `trainworld/sim/src/track/compile.rs#rekeyed_on` (comment only)
- `trainworld/sim/src/track/wasm/stubturn_tests.rs#t6822_split_singles_turn_at_a_drawn_crossover`
- `trainworld/sim/src/track/wasm/mend_tests.rs#t6822_her_friesenstrasse_turns_at_her_crossover`
- `trainworld/docs/track-rules.md` (R73's Check column)

## Done command, budget, builder
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes can move)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6822_her_friesenstrasse_turns_at_her_crossover -- --ignored`
- `node trainworld/checks/gates.mjs --change fix`
- Budget row: "Trip figures, sim". The orchestrator's NYC figure diff goes beside the landing.
- The held-saves conversion check (`checks/held-saves.mjs`) is worth one run at landing: a held save with a crossover
  between one-way singles would route differently, and that is right.
- **Builder: Astra.** Estimate 60-75 min. Similar runs: T-6141's stub badge fix (+37/-22) took 24 + 9 min, and
  T-6706's crossover build took 48 min. This change is about 40 lines of code plus two tests and her-save setup.

Goals: no new refusal or rollback. Track 3 ("turn back only where that track lets them") gets truer, and Track 7 is
unaffected.

VERDICT: simplest. The local branch-leg test is simpler than the pair helper the brief proposed, because the helper's
walk stops at node 335.
