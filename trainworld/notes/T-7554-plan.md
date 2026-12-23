# T-7554, with T-7508 and T-7549: the last lines that stop after converting

I read the code, notes, traces and logs. I ran and changed nothing. Paths without a prefix are under `trainworld/sim/src/track/` in tree t7526.

## Context

After T-7526, ten traced lines from old saves still stop, and 30 lines on the real networks stop in a new game. This plan runs six of the ten. It leaves four partly built lines waiting for Construct, which is Anita's call. It starts T-7549 with a measurement, because reading shows T-7526's rule can't reach those 30 lines.

## The shape: 1 and 2 are not one rule

**Partly built lines (T-7554, four lines).** The rule exists: a line runs only when everything it uses is built (R56).
- The task says an edited running line keeps running on its built part. **The code doesn't do that.** `EditFrom::see` (`net/cycle.rs:113-124`) makes a line planned as soon as the player gives it an unbuilt stop, and the whole line waits.
- 0.4's part-running (`line_stretch`) was deleted on purpose (T-5687, T-6107).
- So these four already load the way an edited line behaves today.

**Built lines with no built way back (T-7508, three lines).** The rule: *a line whose saved route was built gets what its way back lacks, built for free.* The load already does this with crossovers, passing loops (`loops.rs:632`) and passing tracks (`passing.rs:218`). Construct for one line already builds such pieces.

**Why "search built track only" won't work (T-7508's goal, T-7506's fix)**
- The search already prefers built track: `was_built` gives the as-built view, where unbuilt track is the last choice.
- T-7506 says 4eg8fxpm has round trips on built track (7,118 s and 5,820 s). I don't think so. After the mend, the routes over unbuilt track cost 7,077 s and 5,777 s. The gap is about two crossovers at 20 s each, so these look like the same routes.
- "Marked as built in the save" is weaker than it sounds. For one-way single track, `reverse_entry` (`compile.rs:546`) falls back to the same piece. `saved_constructed` (`net/paths.rs:214`) therefore says "built" without looking at the other leg.
- The missing pieces are five short single tracks: 1,124 m and 710 m (L3), 590 m (L17), 530 m and 606 m (L51), 3.6 km in all.
- iz9i9rnp L51 has another way on built track, but it takes 15,889 s against 4,883 s.

## Landing 1: build the missing pieces (closes T-7508), 50-80 minutes

**Check first, one traced load of each save.** Print whether the built-first search hit its step limit for L3, L17 and L51. If it did, repeat at 8 times the limit. If a built round trip then appears, stop and report: the cause is the limit, and landing 2 step C is the fix.

**What changes**
1. Add `build_old_returns` in `wasm/mend.rs`, about 25 lines. It takes each rail line where `was_built(l)` is true, `check_line` passes and `line_constructed` is false.
   - It collects the unbuilt pieces on the line's two stored paths and passes them to `construct_ops(&edges, &[], &[])` (`wasm/links.rs:386`).
   - It applies them with `apply_rerouted`, as `lay_old_group` does.
   - It keeps rates with `SavedFleet`.
   - It undoes the edit if a line that ran now fails.
   - Pass only the route's pieces, not `construct_line_ops`, which would also build planned tracks under the stops.
   - Skip a line whose pieces belong to a planned move, since `construct_ops` would carry the move out.
2. Call it in `wasm/saves.rs` after `move_off_through_tracks` and before `rebuild_service`, only at `level <= LEGACY_04_LEVEL`. Saves from 0.5 on are untouched.
3. Add one sentence to "Old saves and turnbacks" in `docs/track-and-service.md`. Correct the cause 10 row in `notes/old-saves-0.5.md`.

**Deletes:** no code. It drops T-7508's planned "a built line stays built" check and the built-only search.

**The one test:** `t7508_a_built_line_gets_its_way_back`.
- Lay double track that splits into two one-way legs and rejoins, using `split_world` in `wasm/perdir_tests.rs`, with one leg left planned.
- Lay a second planned track elsewhere that no line uses.
- Store the line in the save's shape: way out on the built leg, no return. Load at level 41.
- Expect: the line runs, its leg is built, and the other planned track is still planned.
- Load the same bytes at the current level. Expect: nothing gets built.
- List it under R44, which has room.

**Survey:** 4eg8fxpm and iz9i9rnp. Controls: C14, C15, C22, S31, S35, C01, k9sj7wvk, qmdm82q3 and S30. Print every piece built, with its length.
- Pass: L3, L17 and L51 run, no running line stops, and the partly built lines gain no track.
- Stop and report if any other line is given track.

**Checks:** `agent_cargo.py test --full`, `held-saves.mjs --landing`, `gates.mjs --change fix`.

**Strings:** none. One changelog item, area schematic with `--fix`: "Some lines in v0.4 saves stopped because their way back used track that wasn't built. That track is now built for free."

## Production files

- trainworld/sim/src/track/wasm/mend.rs
- trainworld/sim/src/track/wasm/mend_tests.rs
- trainworld/sim/src/track/service/build.rs

(Landing 1 is in, as T-7508. These are landing 2's, parts A and B.)

## Landing 2: the three single lines (closes T-7554), 70-110 minutes

**A. dz7ycnuc L52: worth it, about 3 lines.** `rail_line` (`service/build.rs:490-491`) takes the return's times from `return_rows` but its stops from the stored list. They give 19 and 20, so `build_run` (line 98) gives up. Take both from the one `return_rows` call. This removes a second copy, and only affects lines that get no trains today.

**B. j8nvmwsa L7: worth it, about 25 lines in `mend_one`.** The repair works but breaks L3 beside it, so `keeps_mend` takes it back.
- Try today's way first, so no other line changes.
- If that fails only because of neighbours, lay the repair again, route each broken neighbour with `mend_on_track`, and keep it only if all of them pass.
- Otherwise restore every line's saved data, as `undo_worse` does.
- That both lines then run is read from two separate searches. Nobody has tried it.

**C. C06 L415: on the edge, build it last and drop it if it costs others.**
- The search stops at 200,000 steps. At 8 times that, the line runs, with a way back about twice as long. That is workable, so Anita's 12-22 rule says to run it.
- Store the limit once on the network, beside `cycle_lenient`, and raise it only around the second `mend_old_cycles`. Only lines still unmended should get it. Try 2 and 4 times before 8.
- Cost: about 10 lines, and that save took 235 s to load against 220 s.
- Drop it if any other surveyed save loads over 10% slower. The reason to record: the line is broken, so the card names it.

**The one test:** a mend whose crossover breaks a neighbour, with both running afterwards (B). It goes in `wasm/mend_tests.rs`, under R44. A and C are shown by the survey.

**Survey:** dz7ycnuc, j8nvmwsa and C06, plus landing 1's controls.

**Files:** `service/build.rs`, `wasm/mend.rs`; for C also `net.rs`, `net/store.rs`, `net/service.rs`, `net/cycle.rs`, `net/propose.rs` and `wasm/saves.rs`.

## The partly built four: no code

| Line | Built | Why it is left |
|---|---|---|
| k9sj7wvk L39 | 24.3 of 80 km | It had no trains in 0.4, so nothing is lost |
| k9sj7wvk L32 | 9.9 of 61 km | Waits for Construct; the card names it |
| S30 L148 | 28.3 of 47.6 km | Waits for Construct; the card names it |
| qmdm82q3 L4 | 26.4 of 28.1 km | Waits for Construct; **the card doesn't name it** |

- L4's save has no usable record of which lines ran, and `ranInV04.ts` then skips planned lines. Counting every planned line would call lines "stopped" that never ran. For one line I would leave that.
- Running the built part without losing the plan needs a second line: one trimmed and running, one planned in full. That is about 60-100 minutes, brings back 0.4's rule for picking the stretch, and serves three lines.
- T-7554's goal says all seven run. If Anita agrees to leave these, its goal has to be reworded before it closes.

Ask Anita: Three lines in old saves (one each in three players' games) ran in 0.4 on only the part that was built, with the rest still planned. In 0.5 they load whole and wait until the rest is constructed. Is that fine, or should loading split each into a running line on the built part and a planned line with the full route? I'd leave them waiting, since a line you extend onto unbuilt track in 0.5 waits the same way.

Ask Anita: ack: when a line that ran in an old save has no built way back, loading builds the missing track for free. So far that is three lines and 3.6 km of single track.

## Landing 3: the real networks (T-7549), measure first, 20-30 minutes

**T-7526's rule probably mends none of the 30.** It runs only where `legacy_04` is set, levels 19 to 41 (`save/decode.rs:69`). T-6338 found that the real network files carry no level, so they load as level 0. T-7553's loop step does run at level 0, but it only handles loops with no return lap, and none of the 30 has that fault.

**None is likely to share a cause with 1 or 2.** I expect these networks to be fully built, so unbuilt track shouldn't be involved. I read that from how they are made and didn't check the files.

| Lines | My guess from the names |
|---|---|
| Berlin 6, Hong Kong 3, Toronto 2, Saint Petersburg 1 | Trams with stops on one-way street track: T-7526's shape, if its rule ran |
| New York 6, Madrid 2, Moscow 3, Osaka 1, 102 and 168, Fukuoka 9 and 38 | Unknown |
| Osaka 3, Fukuoka 15 | A different fault (`LinePath`): the stored route itself fails |

**Steps**
1. Run the resave count on the T-7526 build for Berlin, New York, Osaka and Hong Kong at levels 0, 41 and 47. The files were last written 11-29, so level 0 may simply be wrong.
2. If one level runs them all, the fix is to store that level in the files once. That is a data fix with no sim code.
3. If not, trace one line per city and plan from that. All 30 ran on 12-14, so also compare with a build from that day.

**Files:** none until step 1 is read. **Test and saves:** the count itself, 1,838 of 1,838. This landing closes T-7549 only if step 2 works.

## Where the notes disagree

- **C14 L95 and yyq5ymt3 L1 L6.** `T-7508-plan.md` blames unbuilt platforms for L95. `T-7506.md` says L95 stops both ways, and that yyq5ymt3 needs a try without stand-in platforms. `T-7526.md`'s survey shows all three running. It is the newest and was measured on the current code, so I follow it. `old-saves-0.5.md` still lists them as open.
- **Did 0.4 run trains on unbuilt track?** `T-7508-plan.md` says yes for partly built lines; `T-7506.md` and `T-3474.md` say no. The deleted `line_stretch` supports no.

## Verification

After landing 2, survey all the old saves again. Every row of `old-saves-0.5.md` should then read as running, left with its reason, or waiting on Anita. The order is landing 1, landing 2, then landing 3; landing 3's count can run at any time.

VERDICT: PASS

## Settled (orchestrator, 12-23)

- Order: landing 1, landing 2, all after the 0.5.1 release. Landing 3's count runs today, once T-7526 is on master.
- The partly built four wait for Construct, as an extended line does today; the tasks' claim that an edited line runs on its built part was wrong. Put to Anita after the release, with qmdm82q3 L4, which the card doesn't name.
- Free track on a way back (landing 1) is an ack for Anita, filed when it lands.
- The new tests go under a rule row about old saves, not R44; if there is none, propose one line. Build WASM before held-saves (`agent_cargo.py wasm`); master's result is 10 saves, 382 running lines, 0 failures. Surveys run with `tools/old-save-survey.mjs`, the resave count with `realnet.py resave`. If landing 2's test doesn't reproduce in 2 runs, stop and report the shape needed. Changelog area: track.
