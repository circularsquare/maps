# T-5658: design round for loop lines (plan stage 72-0)

## Summary for Anita

1. This is the design for lines that end at the station they start from. Nothing in the game changed. A second model
   (Carbon) reviewed the first version. Every point it raised was checked against the code, and this is the corrected
   note.
2. There are two kinds. A circle carries straight on through its first station, like a ring. A balloon goes out along
   a stem, around a loop and back, and turns back at its first station like the end of any line.
3. The kind is read from what the train does, in one place. If it changes ends at its first station, or on track
   just behind it, that station is the end of the line and the train stands its turnaround there, once.
4. A loop line running both ways is two laps, each with its own trains. The second lap goes the other way around the
   loop. It shares the stem and the crossover the first lap turns over.
5. Where the track lets trains around only one way, the line keeps one lap and shows as one way (the greyed "Part of
   this loop's track runs one way", as today). It is tried again after every track edit.
6. A loop line routed again keeps its kind and reverses along the way no more often than before. A new one takes the
   way with the fewest reversals along the way, then the least running. These are your calls of 11-10 ("assume people
   do not want to loop") and 12-02 (fastest path, crossovers before far loops). A right click still turns an end.
7. A balloon's first station counts as a line end for crossovers. A Terminal there gets its scissors and a plain
   station gets a turnback crossover. Today neither is laid, so trains jump between tracks there. That jump is what
   19 of the 20 switched-off tests catch; the other 1 is a slip in a test's setup.
8. The loop work is 6 landings of 50 to 70 minutes each, one worker run apiece: the router in two parts (the first is
   being built now), the line writer, switching the tests back on, older saves, and reading "runs one way" from the
   saved route.
9. What you would see when it lands: balloon trips at a double-track dead end get a little longer (the train really
   crosses over). Balloon lines in older saves are mended once as the save loads. A both-ways line around a loop its
   track takes only one way probably runs two sets of trains the same way today; it will run one. If that moves NYC
   riders by more than 1%, it comes to you with the lines named.
10. One question for you. A loop line set to run both ways is one line with two sets of trains. NIMBY Rails and
    Transport Fever 2 make that two separate lines. I would keep it as it is and list it as a planned difference from
    those games. OK, or would you rather a both-ways loop be two lines?

## About this note

Read-only, 2026-12-07, against master `71d866329`. Only this note was written; nothing was built or run. Every claim
about behaviour is from reading the code, and is marked where it is a guess. It agrees with
`notes/T-5619-diagnosis.md`, which reached the same cause on its own, and it takes in Carbon's review
(`artifacts/trainworld/gemini/t5658-design/verdict.md`), each point checked against the code first. The advisor was
called twice on the first draft and not since.

Terms. A **loop line** is a line whose stop list ends at its first stop (3 stops or more; `exact_closed`,
`runs.rs:47`). `docs/track-rules.md` calls every line a "closed stop list", so that phrase is avoided here. A **lap** is
one run of a loop line, from its first stop back to it. A **stretch** is the part of a lap between two stops it makes.
A lap's **run end** is its first stop when the train changes ends there or just behind it. A **partway reversal** is
any other change of ends on a lap.

## What the code does today

| # | Fact | Where |
|---|---|---|
| F1 | The rule check treats each run of a loop line as a lap of its own: the run's last step must lead into its own first step by a through move, a same-track turn or a stub move | `invariants.rs:180-185`, `cycle_gap`, `validate.rs:327` `steps_on` |
| F2 | The line check never looks at that step for a balloon, and for a circle only asks which platform it closes on | `validate.rs:399`, `:422` (`runs_join` only for `LoopKind::None`) |
| F3 | A turn move exists only on one track that runs both ways, at a station or a bare track end. On one-way double track the only reversal is a stub move, whose wrong-way legs and crossover must be in the stored path | `compile.rs:691-693` (T-5049), `stubturn.rs` |
| F4 | Loop lines are written stop to stop and never by the full-loop router: the writer skips them, and so does the pass that asks for turn crossovers and Terminal scissors | `turns.rs:352` `cycle_run_ops`, `turns.rs:364` `line_turns`, `platforms.rs:426` `route_simple` |
| F5 | The full-loop router treats every loop line as a circle. A circle lap may close only by a through move, so a balloon gets no route. A search that is no circle and has one run has no closing layer at all | `cycle.rs:344`, `:703`; `:369-372` (`laps.remove(0)`) |
| F6 | The search makes a reversal in three places: a turn move or candidate turn (`turn_s`: at a stop dwell + 60 s, at a track end 60 s), a stub turn back (`stub_s`: also at a station passed without stopping, 60 s), and with candidates on a crossing in behind a platform (`into_cands`). Circle mode stands no turnaround | `cycle.rs:668-677`, `:579-581`, `:692-693` |
| F7 | So with track behind the first stop, circle mode finds a lap that runs past the stop, reverses behind it and comes back through it. Its last step into its first is a through move, so `loop_kind` says Circle and the cost is 60 s where an open line's end pays the turnaround | F6, `validate.rs:553` |
| F8 | `cycle_cost` adds no turnaround for any loop line, joins run 0 to run 1 as one chain, which F1 says they are not, and charges nothing for any reversal at a track end, where the search charges 60 s unless the train ran on to it from a run end | `cycle.rs:835-861` |
| F9 | Where a loop line has no stored run 1, the router is given run 0's stops reversed. A balloon's stops read the same both ways (A, M, K, M, A), so both laps get the same search and nothing sends lap 1 the other way (a guess from the code, not run) | `cycle.rs:53` |
| F10 | "Runs once because of its track" is worked out on every read: the worked-out return must not reverse more often than run 0 nor pass the first stop more often | `paths.rs:479-494` `runs_once`, `back_laps` |
| F11 | Which kind a new loop gets is decided by the stop-to-stop search's last hop: the way that carries on around when the quickest way in reverses more often on the way, or when it takes no more running. Running only is compared, never the stand at the first stop. A reroute after a deletion never turns a circle into a balloon. Anita's: "assume people do not want to loop" (T-3140, 11-10), "the fastest path ... turnback crossovers over far end loops" (T-5233, 12-02); and T-4223 (11-24), pinned by `a_long_stretch_without_stops_still_closes` | `paths.rs:1307-1315` `carry_worth`, `DECISIONS.md:174`, `:193`, `:204`, `route_tests.rs:327` |
| F12 | An edit that only moves an open line's platforms may not make it reverse partway more often than it does now. It is checked on the answer, not inside the search | `platforms.rs:442-462` `mid_run_reversals`, `fits` |
| F13 | `back_watch` adds three groups of lines to an edit's list: those whose kept return runs over an edited piece; those with no kept return and a track with no partner somewhere; those stopping at a station whose platform serves one way. It feeds only the service update. The list of lines routed again reads `back_over` and never `back_watch` | `paths.rs:540-571`, `history.rs:1349`, `impact.rs:196-221` `affected_lines` |
| F14 | A loop's first stop stores the side its lap leaves by and its closing stop the side it arrives on, because a lap is given no arriving hop (`run_ins`). The two are the same side when the lap turns at the platform or by a stub turn. For a lap that turns on track behind the stop they differ, and the rule check I2 would hold a Pinned first stop to the side the train never stands on | `paths.rs:1037-1047` `start_stand`, `runs.rs:445`, `invariants.rs:212-216` |
| F15 | Three live callers route loop lines through `CycleInput::runs()` with no loop skip: the crossover layer (which would lay crossovers the stored lap never runs, F4), platform edits on pinned and exact loops, and the reroute after an edit. Six more callers go through `runs()` and were not read | `turns.rs:228-238` `lay_input`, `platforms.rs:415`, `:471`, `impact.rs:280-282`; not read: `impact.rs:51`, `detour.rs:94-110`, `crossovers.rs:2406`, `:2497`, `platforms.rs:1026-1049`, `turns.rs:324-337` |
| F16 | `line_turns` returns nothing for a line with no return path, so nothing for a one-lap balloon even with its loop skip gone. `terminal_alt_ends` needs a drawn run 1. `cycle_has_terminal_scissors` reads each run's last entry whatever the kind | `turns.rs:367`, `crossovers.rs:2062`, `turns.rs:302` |
| F17 | A crossover is a one-track piece of its own between two nodes, beside its host track. A stub turn crosses it one way. So a balloon turning at a plain double-track end crosses the same crossover the same way on both laps, and runs the host track beside it one way only | `compile.rs:872` `is_crossover_single`, `stubturn.rs:107-112` |
| F18 | The readers of a turn each count a change of ends behind the first stop on its own: the service stands the turnaround at every reversal off a stop and again at the run's end unless the kind is Circle; capacity builds a terminus at each; `turn_limits` calls any turn off the run's last node partway; `turn_count` adds one for a Balloon to every reversal in the path | `service/build.rs:134-136`, `:276-279`, `service.rs:323`, `capacity.rs:744-757`, `:797-800`, `wasm/service.rs:621`, `validate.rs:567` |
| F19 | A line keeps no stored return while the partner-track lookup gives one. So "no stored lap 1" can mean "runs once" only after every load and every edit stores returns | `perdir.rs:1133` `back_to_keep`, `world/load.rs:46` `keep_backs` |
| F20 | The mend for old cycles runs only for saves at or below level 73, and a test pins that a save at today's level gets nothing laid on load. The crossover layer is behind the `track-api` feature, so the load pass in `world/load.rs` cannot call it | `saves.rs:131`, `:144`, `save.rs:343`, `mend_tests.rs:121`, `mod.rs:104` |
| F21 | A part-built line's return is worked out at every service build: the part's path run back on partner tracks, else a route. A built arc cut on double track has no crossover at its cut ends, and the rule check reads the stored line, not the part | `service/build.rs:70`, `perdir.rs:852-856`, `tests.rs:295` |

## The five questions

### 1. When does a lap that reverses still count as a circle?

**Answer.** When its last step into its first is a through move, and it does not reverse on a stretch touching its
first stop (before its second stop, or after its last but one) anywhere except at a stop it is making. On its middle
stretches a circle lap may reverse as it can today: at a stop (a station on a spur, dwell + 60 s) or at a track end
(60 s). A lap that fails the test is a balloon lap. Its first stop is a run end and stands the turnaround.

**Why.** F7 is the failure the plan names. The lap circle mode finds there is the same train movement as an open line's
tail-track turn, which the router already prices as "the turnaround stood at the stop, the reversal behind it free"
(`FRESH`, `cycle.rs:250`, T-5426 part B). One movement must have one price and one name, so circle mode stops finding
it and the open-line end rule finds it instead. In NIMBY Rails and Transport Fever 2 a train turns at a station stop
and the stop carries the turn time; a real terminus with tail tracks is still the terminus. So this applies R27 and
R28 to loop lines as they apply to open ones, and a circle with a reversal elsewhere stays the circle it is today.

**Both sides.** The test covers the stretch after the first stop (stop, run on, turn behind, come back through) and
the stretch before it (pass through, turn behind, stop on the way back). In the search the first stretch is every
layer up to the first stop layer, and the last is every layer after the lap's last-but-one stop layer, waypoints on
the closing hop included (the closing layer alone would miss them).

### 2. Is a two-way balloon two laps of their own?

**Answer.** Yes. Each run of a loop line is a lap that closes on itself and has its own trains. Run 0 is never chained
into run 1. Lap 1 is lap 0's mirror: it goes the other way around.

**Why.** F1 already checks this, the service already times it (round trip is twice the longer lap,
`tests.rs:2390`), and the diagnosis reads it the same way. The plan's Step 0 (`notes/T-5472.md`, "remove `laps[0]`
only when `laps.len() > 1`") would chain them and must not be built. In the two sims, two directions around a loop
are two lines, each closing on itself; here they are two runs of one line. That is a difference from the sims and
gets its own row (D3 below).

**The mirror needs a rule (F9).** Lap 1 is the cheapest lap of lap 0's kind through run 1's stops that runs between
no two nodes in the direction lap 0 runs between them. Two things are excepted, because lap 1 has to run them as lap 0
does:

- Two nodes lap 0 itself runs between both ways: its stem, a tail it turns on, a spur.
- A crossover lap 0 crosses, and the host track beside it (F17). A balloon that turns at a plain double-track end
  comes in on the host track and crosses the same crossover on both laps. Where the host is one piece the first
  exception already covers it; where it is a chain of pieces it does not.

A lap 1 that comes out the same as lap 0 is no lap 1.

The rule is stated on nodes and directions, not on pieces or on one track, for two reasons. A stem drawn as one double
piece and one drawn as two single tracks between the same nodes are the same stem (R1). And barring only the track
lap 0 ran would let lap 1 go the same way around on the track beside it: a balloon's stops read the same both ways
(F9), so on a quad loop, or a double loop with both tracks set two-way, the two ways around cost the same and the
search could take either.

Checked by hand against the existing tests and the new scene:

| Layout | Lap 1 under the rule | Test that pins it |
|---|---|---|
| Double-track ring | the other track, the other way | `a_circle_runs_both_ways_with_its_own_trains` |
| Stem and double-track loop | same stem, loop the other way | `a_balloon_turns_back_at_its_first_stop` |
| The same, turning at a plain double-track end by a stub turn | same wrong-way leg, same crossover, same host track, loop the other way | new test c2 |
| `teardrop_tail` (turns on a tail behind the first stop) | same tail, loop the other way | new test c |
| Single-track triangle, one side set one way | none: any way back reuses a side lap 0's way | `a_loop_its_track_takes_round_one_way_runs_one_way` |
| Ring with a pair of one-way legs, opposite | the other leg | `a_loop_with_a_way_back_of_its_own_runs_both_ways` |
| The same, both legs set east | none | same test, last lines |
| Ring with a station on a spur | same spur, ring the other way | none yet |

It replaces `back_laps`'s count of reversals and passes (F10) with one statement of what "the other way around" means.

**Known limit.** A stem whose two directions are separately drawn tracks with joints of their own between shared
nodes (a one-way pair, some flyovers) is not read as a stem: out and back join different nodes there, so lap 1 is
barred, the line keeps one lap and shows as one way by its track. Nothing breaks. The real-save check at T-5667 lists
any NYC or Tallinn line this turns one way; if there is one, the fix is a wider stem test (the nodes a lap passes both
going out and coming back), filed then.

### 3. How do `loop_kind` and `cycle_cost` agree with the pass that routed?

**Answer.** By neither of them asking. The kind is a function of the stored lap alone (question 1's test). The
router's two modes are search settings. `cycle_cost`, the service, capacity and the line panel all call the one
function. A lap found in balloon mode that the function calls a circle is thrown away: circle mode finds the same lap
for less.

**Cost.** A balloon lap is priced as an open line's run end at its first stop: the turnaround once a lap, covering one
change of ends there or at a track end run on to from it. Any other change of ends on the touching stretches costs
60 s more, as at an open line's end today; that includes a lap that passes its first stop, turns behind it and stops
on the way back. A circle lap stands no turnaround. A reversal at another stop costs dwell + 60 s in both.
`cycle_cost` adds this up lap by lap (F8 fixed) and must equal the router's own cost for every lap the router returns:
extend `t5424_cost_identity`.

**Readers of a turn (F18, F14).** A balloon's change of ends at its run end can sit at the wrap (a platform or stub
turn) or inside the path (a turn on track behind the stop). One helper says which reversal of a run or lap is its
run end's and which are partway. It is the rule `mid_run_reversals` (`platforms.rs:442`) already holds for open
lines, moved to `Network` and used for open runs and laps alike. Through it:

- the service stands one turnaround for the run end and none more at the track end behind it, by the same code an
  open line's run that starts with a tail turn goes through;
- capacity holds the run end once, `turn_limits` does not call it partway, and `turn_count` counts it once;
- `run_ins` gives a balloon lap its own last entry as the hop it comes in on, so stop 0 stores the side the train
  arrives and stands on, as an open line's does (T-5467). F14's rule then holds for every balloon: first and closing
  stop on the same side is a balloon, a tail turn included. A circle lap keeps none, as today.

If an open line's tail turn turns out to stand its turnaround twice in the service today, that is reported, not
patched for loops alone.

### 4. The writer's retry, and where "one way by its track" is read

**Answer.** There is no retry of lap 0. The writer routes lap 0; with none the line is broken (R33). If the line is set
both ways it then routes lap 1 by the mirror rule and stores it, or stores none. Laps are separate cycles, so lap 1
never changes lap 0. The writer never switches kind to get a second lap: that is how today's one-way triangle would
come out as a two-way "balloon" reversing at stations, which T-3835 removed.

**Which lap 0.** The writer is handed a lap: the stored one, or the one a player's act found (`turn_end`, closing a
loop). It tries, in order:
1. A lap of the handed lap's kind that reverses partway no more often than the handed lap does.
2. A lap of the handed lap's kind.
3. With no lap handed over, or none of its kind left: the lap with the fewest partway reversals, then the least
   running with the stand at the first stop left out, a tie to the circle.

Step 1 is what keeps a right click. After `turn_end` both candidate laps are balloons: around the loop, or reverse at
the old end stop for 90 s and come back. Cost alone would often take the 90 s (a loop with no stop on it,
`turn_tests.rs:116`; a crossover already at the old end, `turn_tests.rs:54`), which undoes the player's act. It is F12's
rule for open lines applied to loops, and precedence rows 1 and 2.

The search gets one switch for it, "no partway reversal". It closes all three places a reversal is made (F6) away
from the run end: `turn_s`, `stub_s` (or the lap reverses by a stub turn at a station it passes, K in
`turn_tests.rs:116`) and `into_cands`. Step 1 with a handed lap that has none is the switched search. With a handed
lap that already reverses partway, step 1 takes the free search's lap if it reverses no more often than the handed
one, and the switched search's lap otherwise. The search carries no count of reversals.

The kind of the handed lap is read by question 1's test while its path still runs. Where it does not (a deleted
piece), it is read from the stored sides of run 0's first and closing stops: the same side is a balloon (F14, with
question 3's `run_ins` change).

Step 3 is F11 as it is today, both halves. The first half is T-4223: on a ring with a long closing arc the lap that
reverses at its last stop and runs back is shorter, and must still lose to the circle
(`a_long_stretch_without_stops_still_closes`). The second is T-3140 and T-5233: counting the turnaround would send a
new loop line around track behind its first stop whenever that takes less time than the turnaround. R21 says the
turnaround counts, so this needs its own row (E10 below). One narrow case differs from `carry_worth`: a circle that
reverses partway more often than the balloon now loses to it even when it is faster.

**"One way by its track"** is read from the store: a loop line set both ways whose stored lap 1 is empty. A loop set
one way has no run 1 stops at all (E4). The run 1 stop list of a both-ways loop is kept while its lap is missing, so
pins and platforms are still there when the lap comes back. This reading is only safe once every load and edit stores
returns (F19), which fixes the stage order below.

### 5. What replaces each of `back_watch`'s three reasons

| Reason today (F13) | Replacement | When |
|---|---|---|
| The kept return runs over an edited piece | Not special any more. Every line stores its return after T-5660, so "touched" is "either stored run uses an edited piece": `lines_on_edge` for run 0, `back_over` for run 1 | T-5668 |
| No kept return and a track with no partner | Two stored states. A broken line is already tried again when an edit adds track (`impact.rs:201`). A both-ways loop with no stored lap 1 joins the list of lines routed again (`affected_lines`'s pool, then `rederive_ops`) on every edit that changes track: pieces, a one-way setting, which lines a track is open to. `back_watch` cannot carry this, since it never reaches that list (F13). It is a flag read, so the whole-network `any_one_way` scan goes from here | T-5668 |
| Stops at a station whose platform serves one way (`way_beside`) | "The line stops, in either run, at a station the edit touched", which the after-edit pass already collects (`impact.rs:200` `hit_n`), with T-5484's one "is the split stale" rule deciding. New stand-ins are no longer made (her 12-05), and existing ones are named in the runs | deleted in 84-5b |

The other direction needs nothing new: when a piece under lap 1 is set one way, lap 1 is touched, routed again, found
missing and stored empty. A missing lap 1 never breaks a loop line.

## The rules

| # | Rule |
|---|---|
| L1 | Each run of a loop line is a lap: a closed walk of stored steps from its first entry back onto that entry. Run 0 never steps into run 1 |
| L2 | A lap is a balloon lap when its last entry does not step into its first by a through move, or when it reverses on a stretch touching its first stop anywhere but at a stop it is making. Any other lap is a circle lap. One function says which; nothing stores it and no search pass decides it |
| L3 | A balloon lap's first stop is a run end, priced and counted as an open line's: the turnaround once a lap, covering one change of ends there or at a track end run on to from it; any other change of ends on the touching stretches is 60 s more. A circle lap stands none. `cycle_cost` works lap by lap from L2 and equals the router's cost. The service, capacity and the turn counts read the run end through one helper and count it once |
| L4 | The router routes a loop line one lap at a time, in circle mode (no reversal on the stretches touching the first stop except at a stop) or balloon mode (today's open-line end rules on one lap: the lap starts fresh from a run end and its closing step may turn). Results are labelled by L2. Live callers get circle mode only until the writer handles loop lines (T-5667) |
| L5 | Lap 0 keeps the shape of the lap handed to the writer: its kind and no more partway reversals, then its kind alone. With no lap handed over or none of its kind left, it is the lap with the fewest partway reversals, then the least running with the first stop's stand left out, a tie to the circle. One kind for the line: lap 1 is searched only in lap 0's kind |
| L6 | Lap 1 is the cheapest lap through run 1's stops that runs between no two nodes in the direction lap 0 runs between them. Excepted: two nodes lap 0 runs between both ways, and a crossover lap 0 crosses with the host track beside it. A lap 1 the same as lap 0 is none. Pins, held platforms and waypoints of run 1 apply as on any run |
| L7 | The writer on a loop line: lap 0 by L5 (none: the line is broken, R33); lap 1 by L6 when the line is set both ways (none: stored empty); Auto stops settled on the laps; the first Pinned stop filled as today |
| L8 | A loop line runs once when it is set one way, or when it is set both ways and its stored lap 1 is empty |
| L9 | A balloon's first stop is a line end for crossovers: the proposer (D1) and Terminal scissors (D2) treat each lap's own arrival there as an open line's run end, whether or not the line has a second lap. A circle has no line end |
| L10 | A both-ways loop with no stored lap 1 is routed again after every edit that changes track |
| L11 | The line check holds a loop line to L1, lap by lap. It replaces the circle-only platform check, which a through move already implies. It lands after L8 |

**Rows for `docs/track-rules.md`.** Each lands with the stage that makes it true. T-5666a and T-5666b add none: with
balloon mode off for live callers no rule changes, and counting a run end once is the code catching up with R28.

- **D3**, divergence, with T-5667: "A loop line set both ways runs two laps, one each way around, each with its own
  trains." Code: `net/cycle.rs` `route_cycle`. Check: `net/cycle_tests.rs` on the new scene, `wasm/loop_tests.rs`. This
  is how the game already works, and NIMBY Rails and Transport Fever 2 would make it two lines, so by the page's own
  core principle it is a planned difference and belongs with D1 and D2, not under R18. A divergence row is Anita's to
  nod at (summary item 10). The stage that adds it rewrites Part A's "the only planned divergences".
- **E9**, exception to D3, with T-5668: "A loop line set both ways keeps one lap while its track lets none go the
  other way around."
- **E10**, exception to R21, with T-5667: "A loop line routed again keeps its kind and reverses partway no more often;
  a new one takes the fewest partway reversals, then the least running, the first stop's stand uncounted." It records
  T-3140, T-4223 and T-5233 (`DECISIONS.md:204`, `:193`, `:174`) for loops; it is not a new choice. It is a word over
  the 30-word limit: the stage may cut it in two.
- T-5484's out-and-back exception takes E11, as the split plan reserved.
- E4 stays as it is and is R18's only exception, so no review of R18 opens. Exceptions go from 8 to 11 of 20 with
  T-5484's, divergences from 2 to 3 of 5.
- If Anita would rather not add a divergence, D3's sentence lands as an exception to R18 and E9 hangs under R18 too;
  R18 then has three exceptions and its review should fold loops into R18 itself. If she would rather a both-ways loop
  be two lines, L6, L8, L10 and E9 are not needed and this note is cut down before T-5667.
- The kind (L2) is not a row: it is R27 and R28 applied to a loop's first stop. Its detail and L6's mirror go in
  `docs/track-and-service.md` "Loops", replacing the text on the closing hop and "One way by its track", in the stages
  that change each.

## What each stage builds

**Order.** T-5666a, then T-5666b. Beside them T-5659, T-5660, T-5661 as planned. Then T-5667, T-5619, T-5662,
T-5668, T-5663, T-5664, T-5665, T-5669, T-5670, T-5671. T-5682 follows T-5668. Every stage is one worker run; the
minutes are the first run, as the split plan prices them.

Why this order:
- T-5667 changes the writer T-5659 to T-5661 build, and needs both router stages.
- T-5619 comes right after T-5667 and switches the 19 tests on, so T-5667 is the writer alone.
- T-5662 comes before T-5668. "Runs once" can be read from the store only when every load stores returns (F19).
  T-5662's pass does that for every line with the one writer; the other way around, T-5668 would build a loop-only
  load pass that T-5662 folds away one stage later.
- T-5668 comes before T-5663, whose clause leans on L8, and before T-5664, which brings L11.

| Stage | Minutes | Loop part |
|---|---|---|
| **T-5666a** loop laps in the router (72-1) | 70 | L1, L2's test as a function, L4, L6, the cost half of L3, the "no partway reversal" switch. Balloon mode off for live callers. See "T-5666a in detail" |
| **T-5666b** balloon kind and run-end readers | 65 | `loop_kind` becomes L2. The readers half of L3 and F14's fix. See "T-5666b in detail" |
| **T-5659** one writer (72-2) | 70 | None to build. The one writer keeps today's skip of loop lines behind one branch, and returns "run 0, and a return or none", so L7 drops in later |
| **T-5660** return on every edit (72-3a) | 70 | For loops the return stored is the one read today. The backstop leaves out a loop that runs once by today's rule (`line_runs_once`), or it would look for a return after every edit |
| **T-5661** open lines on the router (72-3b) | 75 | None. Do not try T-5619's tests at this gate: they are loop lines and cannot pass here |
| **T-5667** loop lines through the writer (72-3c) | 65 | L5, L7, L9, rows D3 and E10. `CycleInput::runs()` stops holding loop lines to circle mode. The `closed` skip goes from `cycle_run_ops`, `line_turns`, `ensure_terminal_scissors`, `cycle_has_terminal_scissors` and `line_crossovers`. `line_turns` reads each lap's own last entry at the first stop, not the return path, and with `cycle_has_terminal_scissors` skips circles; `terminal_alt_ends` works for a one-lap balloon (F16). `turn_end`, `open_loop`, `set_line_one_way` and stop edits on loops reach the writer through the path they use now; `turn_end`'s found lap is the lap handed over. `every_pass`, `branch_end` and the out-and-back straightening stay as stop-list steps. From here T-5660's backstop leaves loop lines to the writer: an empty lap 1 is an answer. Deletes `route_simple`, `settle_on_path`. Tries the 19 tests once at its gate and does not chase them. At landing: figure diff (balloon trips grow by the stub run) and the real-save check, which lists lines that stop or turn one way |
| **T-5619** the 19 tests back on | 50 | Switches the 19 loop tests on, fixes the assertions that moved with the stub run (round trips, train counts, mark counts), and the setup slip in `station_links_save_and_load` |
| **T-5662** fill on load (72-4a) | 70 | Its pass runs in the world's load and reload, on every one, through the writer on existing track. Loop lines go through it with the rest: a lap 0 that does not close is written again where existing track closes it, and a both-ways loop with no stored lap 1 gets its lap 1 search. `keep_backs` leaves lines to the pass. It lays no track (F20) |
| **T-5668** runs once from the store (72-6a) | 70 | L8, L10, row E9. `affected_lines`' pool gains both-ways loops with no stored lap 1 on an edit that changes track (F13). `back_watch` becomes `back_over` plus `way_beside` until 84-5b; its `any_one_way` gate goes (the function stays for its two callers in `wasm/lines.rs` until T-5537). And the one mend for older saves: see "Older saves" below. At landing the figure diff names each line that turns one way; a shift over 1% on NYC, or a stopped line on NYC or Tallinn, goes to Anita |
| **T-5663** check requires the return (72-4b) | 60 | The clause exempts a loop line's lap 1 for good: L8 makes an empty one legal |
| **T-5664** one check (72-5) | 75 | L11, in place of the `closes_on_track` clause. If the fold fills the run, L11 is what moves to a 30-minute stage right after: nothing later waits on it |
| **T-5665** built and asymmetric (72-6b) | 65 | A loop with no stored lap 1 reads as having no return and not asymmetric |
| **T-5669** return only from the store (72-7a) | 75 | `back_run` on a loop is the stored lap 1 or none. Part-built lines: see "Part-built loops" below |
| **T-5670** other callers (72-8) | 75 | `fallback_route` can go: a broken balloon is routed by the router and written by the writer. `via_slot`'s use of `back_laps` becomes "the writer stored a lap 1" |
| **T-5671** delete (72-7b) | 45 | As planned. `back_laps` and `partner_return` have no caller left. `carry_worth`, `carry_on_side` and `closes_on_track` go with the old search in T-5537 |
| T-5682 loop turns (37-1) | 75 | A turn offer is a stop list and a lap. The writer keeps that lap's shape by L5 |

**Between T-5667 and T-5668** "runs once" is still `back_laps`, so a loop the writer gave no lap 1 can still run a
worked-out return, as it does today. The likely case is a both-ways balloon around a loop its track takes one way (a
single-track loop on a double stem): today its run 1 appears to go around the same way as run 0 with its own trains
(a guess from F9 and F10, not run); from T-5668 it shows as one way by its track and, on headways, runs half the
trains past each stop. Its changelog line belongs to T-5668.

### T-5666a in detail

In `net/cycle.rs`, with the L2 function in `net/validate.rs` beside `loop_kind`:

1. `route_cycle_in` on a loop line searches lap 0 alone, then lap 1 alone (a one-run input each, as a one-way circle
   is searched today). The chained two-lap search goes, and with it the product of start entries.
2. Circle mode: on the first stretch (`ku <= first_stop`) and the last (`ku` past the lap's last-but-one stop layer),
   `turn_s` and `stub_s` are none unless the entry stops. `into_cands` is already off for circles. Middle stretches are
   as today, so a ring's route and cost do not change (`t5415_circles_carry_on`).
3. Balloon mode: `circle = false` with one lap, which keeps its closing layer (F5). The start is `FRESH` unless it is a
   stub turn's first leg (`:638`), the last stop is an `end` (`:659`), and the closing step needs only to be the start
   entry (`:703`). The lending rule (`lends`, `:391`) applies with the first stop as both ends. A lent reversal is the run end's turn: priced 0 s, never partway, once (12-07, so `lap_price` and the search agree).
4. `CycleRuns` gains the search settings: the mode (circle, balloon, or either by L5's last step), the node pairs lap
   1 may not run, and "no partway reversal", which closes `turn_s`, `stub_s` and `into_cands` away from the run end.
   `CycleInput::runs()` asks for circle mode, so no live caller (F15, read or not) routes a balloon before the writer
   can store one and ask for its crossovers. The tests build their own `CycleRuns`.
5. L2's test as a function of a lap's stops and path: the router labels its results with it and drops a balloon-mode
   result it calls a circle. `loop_kind` itself moves to it in T-5666b.
6. The helper of question 3 in its first use: which reversal of a lap is its run end's, and so how many are partway.
7. `cycle_cost` by L3, lap by lap, with the 60 s at a track end it misses today (F8).
8. L6: after lap 0, the node pairs it runs one way are barred to lap 1, less the two exceptions. With candidates on,
   lap 1 searches with lap 0's laid crossovers prepaid (the existing `prepaid` list). A crossover is judged by the lap that lays it: one gaining under the 20 s crossover charge (`XO_TIE_S`) per lap is not laid, even when both laps together would gain more (accepted approximation, 12-07 maps-2a; DECISIONS).

What it changes for the running game: only circles routed by the callers of F15, which are now searched lap by lap
with the mirror, and laps that turn behind their first stop, which circle mode no longer returns (those callers then
fall back as they do for a balloon today). The figure diff at landing should show nothing on NYC.

**If it has to be cut**, tests b, c2 and g move to T-5666b. Do not cut the mirror away from balloon mode: T-5667
would then store a lap 1 going the same way around for every two-way balloon.

**New library scene**, `teardrop_tail()`: a single-track tail 0..400 joins a double 400..4000 at a Y; at the double's
east end a double-track loop leaves and returns through K, about 3 km around. First (700), Mid (2400), K, 120 m
platforms, no Terminal. Line L: First, Mid, K, Mid, First, set one way. Handles: `first`, `mid`, `k`, `line`,
`tail_end`, `tail_joint`, `junction`, `stem`, `loop_out`, `loop_back`. It is F7's layout: the tail lets a train turn
behind First on existing track.

Tests in `net/cycle_tests.rs`, balloon mode asked for by the test:
- a. On the scene, one way: one lap, a balloon by L2 though its last step into its first is a through move; cost is
  running plus one turnaround, no 60 s; `cycle_gap` on the lap alone finds nothing.
- b. Tail deleted and one crossover drawn by the player before First: the lap starts on the stub turn's wrong-way leg.
- c. The scene both ways: lap 1 runs the loop the other way and the same tail; each lap passes `cycle_gap` alone.
- c2. b's layout both ways: lap 1 runs the same wrong-way leg, crossover and host track, and the loop the other way.
- d. The ring's route and cost are unchanged.
- e. `cycle_cost` equals the router's cost for a, b and d.
- f. One loop piece set one way: lap 0 comes back, lap 1 is empty.
- g. "No partway reversal" with a crossover at K: the lap goes around the loop where the free search reverses at K.
- h. Through `CycleInput::runs()` the scene's line gets no route. T-5667 turns this one around.

### T-5666b in detail

1. `loop_kind` is L2's function. A stored lap that turns on track behind its first stop now reads as a balloon
   everywhere the kind is read.
2. Question 3's helper gets its other readers (F18): the service's stands, capacity's terminus, `turn_limits`'
   "partway", `turn_count`. `mid_run_reversals` in `wasm/platforms.rs` becomes a call to it.
3. `run_ins` gives a balloon lap its own last entry; `settle_auto` and the rule check I2 follow (F14).
4. Tests on `teardrop_tail`, with a balloon-mode lap stored by the test (the writer is not on yet): the round trip
   holds one turnaround and equals `cycle_cost`; capacity holds one terminus for the line; `turn_count` is 1; no
   partway turn limit; I2 holds with First Pinned on the side the train arrives on.

What it changes for the running game: only laps that turn behind their first stop, which exist where today's circle
mode routed a pinned, exact or mended loop (F7, F15). They stand the turnaround where they stood 60 s. The figure
diff at landing should show nothing on NYC. If it has to be cut, capacity's half goes to a stage of its own first.

## How this fits T-5619's 20 tests

The diagnosis and this note agree on every point that both cover:

- The rule check is right and the line check is the lenient one (F1, F2). Neither check changes to make the tests pass.
- 19 tests fail only at a balloon's wrap at its first stop. The lap leaves on the outbound track and comes back on the
  inbound one with no stored step between (F3, F4). Ring circles in the same tests pass.
- Buying Terminals could not help: no scissors are asked for at a loop's first stop (F4, F16), and the stop-to-stop
  path would not use them if they were there. L9 and L7 fix those two halves.
- 1 test (`station_links_save_and_load`) is a test setup slip, fixed in the test (the diagnosis has the line).

| Tests | What removes the wrap failure |
|---|---|
| `a_balloon_turns_back_at_its_first_stop`, `a_one_way_balloon_turns_once_a_round_trip`, `loops_save_round_trip_and_open_again`, `loops_join_sections_and_update_incrementally`, `loops_and_reversals_change_without_moving_a_train`, `a_balloon_still_turns_at_its_end`, `a_junction_passed_twice_is_one_mark`, `a_loop_that_only_goes_out_and_back_ends_where_it_turns` (8, a balloon made by a plain line edit) | T-5666a (the router returns a lap that starts where its closing arrival steps on) and T-5667 (the writer stores it; the Terminal's scissors are laid) |
| `turn_tests` 4, `stop_pass_tests` 6, `t4036_loop_tools_and_related_at_anchor_as_split` (11: 10 balloons made by `turn_end`, 1 by closing a line on its stem with `set_stops`) | The same two, with `turn_end`'s lap handed to the writer (L5 step 1) |
| `station_links_save_and_load` (1) | Its own setup fix, in T-5619 |

T-5666a and T-5667 remove the failure these tests are switched off for. T-5619, right after T-5667, switches them on
and fixes what else moved; nothing was run here. The ones to watch:

- `turn_tests.rs:116` and `:54`: "no reversal" after a right click. They hold only by L5 step 1 with all three
  reversal sources closed (F6).
- `route_tests.rs:327`: a ring with a long closing arc stays a circle. It holds only by L5 step 3's first half.
- `stop_edit_tests.rs:164-176`: a 40 km loop against reversing at K. The new price of that reversal (90 s) should
  give the same answer as the old search's, but it is a different number.
- `stop_edit_tests.rs:177-184`: [A, M, A] stays a balloon around a loop with no stop on it. L5 step 1 holds it.
- Any test that pins a round trip, a train count or a mark count on a balloon: the lap is longer by the stub run, and
  a stub or tail turn is in the stored lap, so T-5666b's readers have to be in.

The plan's order line "T-5619's own fix if its tests still fail, right after 72-5" goes, and so do the tries at the
T-5661 and T-5664 gates. Where the diagnosis says the line check "takes the per-lap wrap clause in 72-5's fold", that
is L11 in T-5664.

## Settled points

**Part-built loops (T-5669).** A loop whose track is partly constructed runs its built arc out and back (T-3474,
`stretch_runs_once`). A part-built line runs the built part of its stored runs: out on run 0's slice, back on run 1's.
Where no stored run gives the way back over the part (a loop with one lap), it is worked out where the service builds
the part, as today (F21), by one small function, in today's order:

1. the part's path run back on partner tracks, where every partner entry is built and open to the line;
2. else the one router on built track only, as an open line over the part's stops (the one-way single ring of
   `a_partly_built_one_way_loop_arc_is_watched_for_its_way_back`);
3. else the part does not run and the plan previews, as today.

The router alone, which the first draft proposed, cannot do it: a built arc cut on double track has no crossover at
its cut ends, so no cycle closes there and `a_built_arc_of_a_planned_loop_runs_both_ways` would fail. The partner step
comes first because it does today (`perdir.rs:852-856`), so T-5669 moves no part-built line. It is `partner_entry` over
one path, not the worked-out return T-5671 deletes. The jump between tracks at a cut end stays, as for every
part-built line: the rule check reads the stored line, not the part. T-5669 gives the router a "built track only"
setting if `edge_barred` does not already carry one.

**Older saves (T-5662, T-5668).** The work splits where the code does (F20).

- Every load and reload, in the world's load pass (T-5662): each loop line whose stored lap 0 does not close on
  itself, or that is set both ways with no stored lap 1, is written by the writer on existing track. Reloads need it
  too (a change of traffic side, loads that do not go through the game's own interface). No track is laid.
- Once per save, in the game's load (T-5668): a balloon whose lap still does not close after that needs a crossover.
  It is mended as `mend_one` mends an old cycle (laid free, off the undo history, listed in the load report), only for
  saves from before a new save level that T-5668 sets. Level 73's gate would miss saves from 74 on, and mending on
  every load would lay track in a save at today's level, which `t5414_current_level_no_mend` forbids.
- A balloon the mend cannot close is left as saved. It runs until L11 (T-5664) and stops then, as a broken line.

The real-save check tells how many lines each step touches on NYC and Tallinn.

## Not checked by a run

- F9, and the "same way around twice" behaviour between T-5667 and T-5668.
- Whether an open line's run that starts with a tail turn stands its turnaround once or twice in the service today
  (question 3). T-5666b reads that first.
- Every test prediction above. The tests' own `line` helper needs no change: it routes run 0 stop to stop and then
  calls `lay_line` (`wasm/mend.rs:152` `cycle_line`), which is the path T-5667 opens to loop lines.
