# T-6705 plan: no line runs past its last stop to turn back, and no end station lends its turn

**Call made mid-build, 12-16 12:31 (orchestrator, to t6705b):** The plan has a design round 2 at the top of notes/T-6705-plan.md (from the Neon diagnosis in your tree's notes/T-6705-diagnosis.md), checked in notes/T-6705-check2.md (PASS WITH FIXES). Build the amendment on your tree, with the check's fixes as orchestrator calls: (1) t6283_reverse_search_matches_forward compares fresh = false only for the reverse search; (2) t6283_short_line_stops_at_last_destination uses fresh = false; (3) same_line_every_order starts only from stops a line can turn at; (4) anchor_of clamps through edge_len.get(piece) so a bad piece id can't panic. These three test edits and the 24 in the amendment's table are the only expected results you change. Restore T-3595 (built_past_a_headshunt_to_a_station_leaves_the_line_running) to master's expectation: the amendment overturns my earlier call, it is a partway reversal. R27 goes back to the plan's wording. Then the full Rust suite. General rule: fix your own code and carry on; stop and ask only before you change any other test's expected result, loosen or skip a check, or change a rule.

**Call made mid-build, 12-16 12:32 (orchestrator, answering t6705b's question 1):** No gate override. Use this one sentence (29 words), which keeps the plan's meaning including 'at a line's end': 'Trains turn back only at stops, track ends or a train length plus 40 m past a branch, and at a line's end within 450 m of its platform.' Not your version: 'with line-end turnbacks' blurs which turn the 450 m binds. The wording goes to Anita for her OK before landing; carry on building meanwhile. Question: "Round 2 R27 exact two sentences have 43 words and the gate refused them in round 1 for exceeding its one sentence and 30 word limits. I will restore them as directed. Will you override the gate or approve this 30 word equivalent: Trains reverse only at stops, track ends or a train length plus 40 m past branches, with line-end turnbacks within 450 m from platform to crossover or track end?"

**Call made mid-build, 12-16 13:14 (orchestrator, to t6705b):** Neon diagnosis 2: notes/T-6705-diagnosis2.md in your tree (27 failures sorted). Orchestrator 12's calls: (1) Apply the 450 m bound in shunt.rs too: shunt_track may shunt on planned track and shunt_back on pieces ending at turn_end when shunt_m fits, for far-side crossovers; this is R27 applied where it was missed, not a new rule. (2) The 9 old run-past fixtures (six t5417_*, t3662, t5415_tie_break_15s_25s, t3711's removal assert): lay the crossover the game's way where the test is about something else; where the test asserts a run past that R27 now forbids, change its expected result to the R27 outcome (approved here), and list each in your report, old -> new. (3) Fix your own edits that broke t3952 (a [M, B] partway reversal on two-way track is legal), t4811, t6013, t5788 (restore Scene 8's tail). (4) Arriving-back one-way leg ends that turn back more than 450 m before arriving (t3565_click_order, t3565_drop_and_end, t4748) are refused too: R27's 450 m is where a line's end turns, whichever way the train arrives, so bound TurnState for arrivals as well, and set those three tests to the refused outcome. Then the full Rust suite (agent_cargo.py test --full) and check. General rule: fix your own code and carry on; stop and ask with question.py before any other change to a test's expected result, a loosened or skipped check, or a rule. T-6702 (tree t6702) lands first and also changes service/build.rs build_run and net/validate.rs turn_end: when it lands, I'll tell you to rebase onto it; keep your changes there small.

**Call made mid-build, 12-16 13:15 (orchestrator, answering t6705b's question 1):** Yes to both. Scene 8: keep the full tail, move First to x 500 (and in the T5788 copy), and draw the crossover on T4811 so its platform turn stays; that is fixture setup, each test still checks what it checked. Arrivals: check the final stretch of open runs that carry on through the end, exempt when that end turns at its platform, the same as FRESH. Carry on to the full suite. Question: "Restoring Scene 8 tail to x 0..400 leaves First at 700 with a forbidden 640 m reversal. I propose keeping the full tail and moving First to x 500 including the T5788 copy, then drawing the crossover on T4811 to preserve its platform turn. For arrivals I propose checking the final stretch of open runs when they carry on through the end, exempting a reversal if that end turns at its platform, just like FRESH. Does that match your call?"

**Call made mid-build, 12-16 13:19 (orchestrator, answering t6705b's question 2):** Yes. agent_cargo wants a new '## Before rerun N' section each time it asks (here 5), wherever it says to put it; its cause table needs leading pipes: | cause | count | what to do |. Add the section it names and rerun the same command; treat later rerun notes the same way. Question: "agent_cargo.py test t6705_planned_double --nocapture requested Before rerun 5 despite my adding Before rerun 4 at the top after the 27 failures. May I append its requested section at the bottom and proceed with this same command, treating further agent_cargo rerun notes as ordinary prerequisites per the runner?"

**Call made mid-build, 12-16 13:23 (orchestrator, answering t6705b's question 3):** Neither: keep end_line_at as EditKind::Removal, unchanged. Ending a line is a removal, and removals keep a broken line rather than refuse (an existing rule; no new branch for one-way ends). So for t3565_click_order, t3565_drop_and_end, t4748 and t3711's end, the outcome under R27 is: the edit goes through and the line is kept, shown broken because it can't turn back within 450 m. Set those tests to that outcome instead of a refusal (this corrects my earlier 'refused' wording for them) and list them old -> new in your report. Question: "end_line_at currently commits with EditKind::Removal, which deliberately keeps broken lines and never refuses for no room. T3565 and T3711 require refusing an end on a one-way leg. I propose using the ordinary non-removal line edit for end_line_at only, retaining duplicate permission and leaving drop_stop untouched. Or should I narrow refusal to one-way endpoints? Which behavior should I use?"

**Call made mid-build, 12-16 13:25 (orchestrator, answering t6705b's question 4):** Confirmed. Each edit keeps its kind's existing outcome: priced and added edits (t3565_click_order, t4748) are refused; end_line_at removals (t3565_drop_and_end, t3711) go through and leave the line broken. Question: "T3565_click_order uses set_line_with_trains (Priced) and T4748 adds new stops with one_way_stop (Add), neither is a removal. I propose they still assert refusal per original call, while T3565_drop_and_end and T3711 assert committed broken on end_line_at. Confirm this distinction?"

**Call made mid-build, 12-16 13:32 (orchestrator, answering t6705b's question 5):** Approved: the price follows the movement trains make, so far_turn_run checks can_shunt and shunt_m first and prices the shunt when one fits, as shunt_walk does. Carry on. Question: "shunt.rs far_turn_run still returns the whole bare-end distance before checking can_shunt and distance >= turn.shunt_m. To price the same movement as shunt_walk I propose swapping those checks when a shunt fits on a far-side crossover. Otherwise proposed costs can still include kilometres after the near switch. Approve?"

**Call made mid-build, 12-16 13:35 (orchestrator, answering t6705b's question 6):** Agreed on both: R27 bounds a line-end turnback, so a bare reversal on final approach is bound, a turn the departure already covers is not, and passing another own stop clears the approach as FRESH does; shunt permission on planned or turn_end track is for far-side crossover shunts only, single tails unchanged. Keep arrival and departure as one TurnState rule applied from either side, not a second set of branches; if it doesn't fold into one, stop and report the shape. Question: "The new arrival bound catches departures too on a two-stop run and breaks the 440 m guard, T3952 and ordinary crossovers. I propose binding only a bare reversal on final approach, never a turn covered by the departure, and clearing the approach when passing another own stop like FRESH. Also limit new shunt permission on planned or turn_end track to crossover shunts, keeping ordinary single tails unchanged. Do you agree?"

**Call made mid-build, 12-16 13:36 (orchestrator, answering t6705b's question 7):** Approved, both follow calls already made: t3565_leg_end_given_first with its order fixed asserts the refusal (NoWayBack) and keeps its automatic-order leg checks; t5415_costs_in_effective_seconds sums path_time with the actual shunt span plus the same 360 s, since the price follows the movement. List both old -> new in your report. Question: "Two direct conflicts from this run. t3565_leg_end_given_first (not the click-order test) forces [w,p,e,q] starting on westbound leg w with no near turn, and set_stops returns NoWayBack. I propose assert refusal with order fixed then keep its automatic-order leg checks. t5415_costs_in_effective_seconds sums whole bare-end entries but a crossover now shunts only part of them, 494.075 vs 504.875. I propose using path_time including the actual shunt span plus the same 360 seconds. Approve these two updates?"

**Call made mid-build, 12-16 19:33 (orchestrator, answering t6705c's question 1):** Use this shorter R80 sentence (29 words; same meaning, 'within 450 m of' covers before or past): 'A line's turnback crossover goes on its own tracks within 450 m of its platform where its round trip is quickest, else at the nearest place that fits one.' The gate has no override. I'm putting the shortening to Anita; if she changes it, I'll tell you or fix it at landing. Carry on. Question: "The track rules gate rejects the approved R80 wording at 35 words (limit 30). Should I leave the exact approved wording for your override, or use a shorter sentence? I recommend keeping the approved wording for override because it is settled in a-2026-12-16-46."

**Call made mid-build, 12-16 19:34 (orchestrator, to t6705c):** Anita approved the 29-word R80 ('yes', ask a-2026-12-16-48). Keep it as given.

**Call made mid-build, 12-16 19:49 (orchestrator, to t6705c):** Neon review PASS (trainworld/notes/T-6705-review.md), no findings. Now finish the plan's verification: the planned integration tests, the full Rust suite (agent_cargo.py test --full), your tree's WASM, and the held-saves run, counting run-pasts removed. On a failing test, fix your own code and carry on; stop and ask only before changing a test's expected result, loosening or skipping a check, or changing a rule. Then report with Fate: done.

**Call made mid-build, 12-16 20:18 (orchestrator, answering t6705c's question 1):** Yes: continue the tests and run a read-only probe. In the report, list every changed line with one word each: run-past shortened (the goal), or something else and what. The key finding is that game 324's line 16 (the case the task was filed for) is unchanged: explain why, from the probe. Also say whether the 762 m drop shared by game 324 lines 0/1/27/50 is one new crossover. I'll review pins at landing. No expected results or rules change. Question: "Held-saves returned 16 route differences on 40 saves, no stops or lost rail. Plan says stop on any extra line. Besides Sao Paulo L3, boblovespi 511 L5/34, game 324 L56/76, also TX L34 on 489 (3 copies) and 506, Helsinki L7 on days 50/75/77, game 324 L0/1/27/50 each dropping 762 m at same point. Game L16, sandbox L1, Helsinki 121 L17 unchanged. Can I continue the tests and investigate the unchanged ends with a read-only probe, with you reviewing extra pins at landing? I recommend yes to count actual run-pasts and separate shared improvements. No expected results or rules changed."

## Design round 2 (12-16)
Read against master ba7972787, tree t6705b's diff and its notes/T-6705-diagnosis.md. **t6705b stays the base**: its
model is the plan's. This section overrides any later line or mid-build call it contradicts.

**1. Planned track.** Rule: the reach walks every track the line's route may use, built or planned, so a planned line
turns where it will once built. `end_reach` drops its `edge_built` test (ports and cuts list only live pieces). That
clears the 18 blueprint failures; one still failing after it is reported, not re-expected.

**2. T-3595 is a partway reversal; the 11:28 call is overturned.** M and Br are stations at track ends, so each run's
end turn happens at their platforms (the departure is not `FRESH`). The reversal out west is the one change of ends the
branch's facing needs between two stops, priced as one. R27's 450 m binds only the turn at a line's end. Restore
master's `built_past_a_headshunt_to_a_station_leaves_the_line_running` as it was, and master's T-3595 sentence in
track-and-service.md (drop the tree's "Within that reach"). In "What the player will see", the sentence "Building track
on from a line's end ... its own end station." becomes "A line reversing partway between two stops is unchanged."

**3. Faults.**
- Hang: the cut chainage comes from `anchor_of`, whose `Where::Mid` is rounded to the mm (net/stations.rs, "as the save
  holds it"), so a station at a piece's end can sit 0.4 mm past it. `anchor_of` returns `mid.min(edge_len[piece])`:
  every cut lies on its piece, no part is negative, and `end_reach` needs no clamp.
- `her_r3_reverse_right_past_a_switch`: the router leaves stop 0 not knowing how the cycle closes, so `FRESH` is a guess.
  On the first stretch an out-of-reach reversal returns `Bare` and sets `FAR0` (carried like `FRESH_USED0`);
  `close(rev)` returns `Far` when `FAR0 && !rev`, and the closing step refuses `Far`. `run_turns` knows `came_in`: no change.
- `t6283_table_hops_match_the_router`: `HopTable::search` offers `Included` only where `turn_near(end_reach(start.0), n)`
  (reach once per search). A reverse search can't know the departure stop: it offers no `Included` and records no fresh
  hop; `hop` fills a missing fresh pair with its forward search. Edit time: a few more searches, each bounded by `limit`.

**4. One-way split clicks: intended.** A line ending on a one-way leg has no turn within 450 m, and the plan refuses
ending a line there, as today where nothing turns. Clicking P then a leg station is refused ("No way back from this
station on one-way track."); P, Q, then the leg works. Her 11-17 click-order acceptance is about the finished line,
which every order still reaches. In `same_line_every_order` a click refused for want of a turn is clicked again after
the next accepted stop, as a player would, and the final line must still match.

**5. Rule wording: nothing new.** The plan's R27 text stands; its "At a line's end" is what settles item 2. The tree's
shortened R27 ("... with turnback crossovers or track ends within 450 m of the end platform.") reads as a cap on every
reversal: put back the plan's words. D6 as in the tree.

**6. Expected results that change**, metres from the end stop's platform end to the turn (fixture geometry). Where the
far turn is the test's point the line is refused or broken (`NoWayBack`); where it is only setup, the setup moves
within reach and the asserts stay.

| Test | m | Change |
|---|---|---|
| t5666_teardrop_balloon_turns_on_its_tail, t5666_teardrop_lap_one_goes_the_other_way_around, t6021_a_rerouted_balloon_reverses_at_mid_when_quicker, t5729_balloon_flag_stored_saved_and_migrated, t5683_end_walk_after_tail_turn_walks_past_first_stop, t5695_run_end_turnaround_counted_once (teardrop half), t5788_balloon_first_stop_stands_at_arrival, t6027_a_change_of_ends_costs_what_the_train_stands, t6537_only_the_tail_uses_a_turnaround, t6544_end_loop_one_way_track | 640 | setup: scene 8's single tail starts at x 250, not 0 (tail end 390 m out; scenes.rs `teardrop`, docs/test-scenes.md); only a metres or seconds figure that moves with the shorter tail may change |
| her_t5348_turn_past_crossover, layout 5 only | 675 | broken: W, on a one-way siding, borrows no turn |
| t5426_tallinn_dead_end_trunk | 1,570 | broken (the plan wrongly listed it as a guard) |
| t5674_resplit_invariant_across_leg_flips | 2,940 | setup: [P, N] and [S, Q] run on through the split to the far end stop; invariant asserts stay |
| t6390_planned_double_turns_at_the_distant_bare_end | 2,940 | crossover laid within 450 m past B, none near the far end; renamed t6705_... |
| t6400_load_routed_line_gets_the_edit_crossovers | 1,940 | setup: the crossovers routed before saving go within 450 m of W and E |
| t5415_stub_turn_far_side_tail | 490 (switch), 940 (end) | setup: tail ends 440 m past E's platform end, its crossover inside that |
| t3952_turns_read_the_table, case [M, B] | 2,400 | that case is refused; the first case stays |
| t3565_click_order_never_matters, t3565_three_and_one_three_and_none, t3651_passing_tracks_click_order_never_matters | 2,400-2,900 | item 4; sets whose finished line ends on a leg ("an end on a leg", "both legs past the end") refused in every order |
| t3565_drop_and_end_beside_a_leg | 2,900 | ending at the leg stop is refused |
| t3711_one_way_stop_at_a_two_way_platform, "built in order" | 2,900 | the far end stop is clicked before the leg stop |
| t4748_leg_end_served_once_by_the_arriving_run | 2,900 | the line ending on a leg is refused |
| t5009_wider_track_to_double_and_single | 1,400 | setup: bare ends 400 m past S0's and S1's platform ends |

Any other failure, or a listed test failing some other way, is reported (test, expected, got) before any edit.

VERDICT: simplest (one clamp at the cut's source, one state bit, one gate, one restore; no new rule)

**Call made mid-build, 12-16 11:28 (orchestrator, to t6705b):** Orchestrator call on your T-3595 stop, from the approved plan (her yes): the far station is 4,000 m past T, over 450 m, so built_past_a_headshunt_to_a_station_leaves_the_line_running's expectation changes to 'turns within 450 m of its end stop, or broken', as the plan's What the player will see says: building track on from a line's end to a station far beyond no longer moves the line's turn out there. It is not a partway reversal: the line does not stop at that station, so a train going there only to turn is the run-past this task removes. Change that expectation, name it in your report, then build the plan and run the full Rust suite. General rule: fix your own code and carry on; stop and ask only before you change any other test's expected result, loosen or skip a check, or change a rule.

**Call made mid-build, 12-16 11:38 (orchestrator, answering t6705b's question 1):** Yes: use short single-track tails joined to the double (same stations, 2.4 km to the bare end), laid the way the game lays them (draw them), so the base turns at the bare end and the new rule refuses it. Keep the 440 m crossover case. On T-3595 and blueprint_past_a_headshunt: build it, and if both still run past after the change, report the conflict with the metres rather than changing either expectation. Question: "T-6705 baseline probe: scenes::straight(2,5400,A=160,E=3000), built, Auto off gives NO cycle in all three cases including the 440 m crossover. Opposing one-way tracks cannot turn trains at either bare end by themselves. May I use short single-track ends joined to the double (same stations and 2.4 km distance to the bare end), so the base can turn at the bare end and the new rule can refuse it? Alternative: a west crossover and a distant east crossover, but that loses the bare-end case. I recommend the single tails. Also T-3595 uses exactly the same M-Br out-and-back geometry as the protected b"

**Call made mid-build, 12-16 12:02 (orchestrator, answering t6705b's question 2):** Yes, stop after collecting results. Let the suite end by agent_cargo.py's own time limit; don't kill anything by hand, and if it reports a hang, list t5970_add_exact_stop_after_beats_cheaper_slot as hung. Then write every failure as a table in notes/T-6705.md (test, what it expected, what it got, the metres past the end stop, and your read: an old run-past expectation the plan changes, a blueprint case the built-only rule breaks, or a real regression), change no expectations, and report with Fate: left. I'll have the failures sorted and the plan revisited before any more building. Question: "T-6705 full suite: blueprint_past_a_headshunt passed and revised T-3595 failed, both extend to x=-4000, 10000 m from M, 4000 from T. As predicted both ends already reversed so no FRESH. Other conflicts include t6390_planned_double_turns_at_the_distant_bare_end (asks for a crossover 3000 m out), Tallinn dead-end guard (end 1000 m beyond J, J alone over 670 m from Pu), her_t5348 layout 5 (W at siding midpoint over 500 m to junction plus 160 m), teardrop shared fixture (640 m beyond platform), and blueprint cases unable to reach nearby turns under built-only rule. 45 failures so far, suite curren"

**Call made mid-build, 12-16 12:04 (orchestrator, answering t6705b's question 3):** Agreed: leave the suite alone, run agent_cargo.py check separately, fill the table from the FAILED names and fixture code with missing details labelled, and report when it's ready. Put t5970_add_exact_stop_after_beats_cheaper_slot in the table as hung: a test that never finishes under the change is likely a real regression (a search that no longer ends), so say which loop you think it is from the code. I'll stop the stuck cargo process after your report. Question: "Checked agent_cargo.py run_cargo_captured and tools/progress.py run_child: they wait for child stdout until EOF with no timeout, every 60 s is only a status message. No result detail until the suite exits. It is stuck at 1948/2212 for over 5 minutes. Is there an external timeout? I propose leaving it alone as instructed, running agent_cargo.py check separately (no claim), filling the table from FAILED names and fixture code with missing details labeled, and reporting once the table is ready unless you end it externally."

Her calls: a-2026-12-15-45 (12-15 21:50, "yes sure we can do this as a fallback": when the 450 m turnback search finds
nothing, a line never runs on past its last stop to reverse; game-day-324 L41 ran 27.7 km) and 12-15 23:55 on the lent
turn point ("lets fold it in and measure how many cases get messed up"). Written 12-16 against master 1370a8fbe
(T-6671 landed as b3091d09d), with T-5951's tree read as `git -C .tw-trees/t5951 diff`. Read, not run. Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/` or `docs/`.

## Step 0 results (measured 12-16 on master ead2eaa6f)
Counts: `artifacts/trainworld/scratch/t6705/T-6705-step0.md`, raw rows `out-00..16.txt` beside it (probe
`t6705_measure`, removed). 17 held saves, one per game, all loaded; 679 running rail lines.
- **Measured from the station node to where the train reverses** (out and back halved, shunt legs counted at the
  shunt length), 37 lines read over 450 m. 24 of them read exactly 0.46 km: an ordinary turnback beside the station
  (half the platform, a short run to the crossover, then the train length plus 40 m shunt beyond it). Under the rule
  below their crossover is about 120 m past the platform end, well inside 450 m: **they keep running.**
- Between 0.5 and 1 km: seoul-26 l2 Dongincheon 0.52, game-day-324 l86 Bifuka 0.61 (inside the reach: keep running),
  game-day-324 l84 Otoineppu 0.91 (borderline: keeps running only if its crossover's near end is within 450 m of the
  platform end; the build's held-saves run says which).
- **Over 1 km, 13 lines on 6 saves lose today's route:** game-day-324 l16 (Hama-Sarooma 86.6 km, Engaru 27.7), l153
  Sunagawa 54.7, l41 Shihoro 29.7, l76 Atsutoko 29.4, l154 Sunagawa 19.1, l54 Kitami-Chuo 7.7, l56 Shari 1.9;
  world-sandbox-73 l2 Manoteras 10.7; boblovespi-511 l34 Norfolk St 17.5, l5 Fulton St 1.1; seoul-26 l2 Noryangjin 3.2;
  helsinki-121 l17 Sojamae 5 1.1; sao-paulo-925 l3 Republica 1.4. Each then gets a crossover at the end station
  where one fits, else v0.4 turning there (D6), else shows broken; held-saves at build time gives the split.
- **Lent turn points: 0 seen** on every save (counted where the stored route runs out and back past a `turnless`
  end; a lent turn that never comes back through the stop would be missed, so "none seen", not proof).
- 6 ends already on v0.4 turning and 4 lines already broken; unchanged by this task.

## Simplest model and invariant
- **Invariant: a run's end turn happens at its end station.** After a train leaves its run's first stop without
  reversing (the `FRESH` bit of `TurnState`), its one turn must come within that stop's reach: the crossover it turns
  through, or the track end or platform it reverses at, lies within 450 m (`THROAT_MAX_M`) of the platform's end along
  built track. Out of reach no reversal of any kind is allowed while the turn is owed. Nothing lends a turn: an end
  station that can't turn trains just has no turn, so the line shows broken.
- **Where the 450 m is measured, from the code, so R27 accepts exactly what R80 lays:** from the platform end
  (`past_platform_start`: the station's anchor plus `platform_reach`, i.e. `platform_reach + 450` from the station
  node), to the crossover's near end. That is R80's own measure: `walk_turnback_side` starts at the platform end and
  `spot_on_side_ex` caps the crossover's near end at 450 m (`near_limit`). A shunt reverses through the crossover's
  far switch, one crossover length further, so the check takes that switch as near when it or the other end of its
  crossover host piece (`is_crossover_host`) is in reach. The shunt's train length plus 40 m beyond the switch is
  never counted: R27 already sets it. No new margin; the 24 ordinary 0.46 km turnbacks pass with room.
- Today the owed turn is free anywhere (`TurnState::reverse` returns `RunEnd` for any shunt, track end or platform),
  and a turnless end hands it to a turn point on the next stretch (`Lends`, `Turn::Lent`, `match_lent`). Both become
  one bounded rule in the one place that already owns run-end turns (`TurnState`), read by the router, the line check
  and the service build alike, so the three can't drift.
- **Why nothing simpler:** pruning `FRESH` states that leave the reach would break balloon ends and open ovals, which
  carry on without reversing (R95); a cap only on the free `RunEnd` would let the same run-past back in as a `Bare`
  partway reversal costing one more turnaround. Reusing R80's pair walk as the reach ties two rules to one walk that
  T-5951 is changing; a metres-bounded node walk is a superset of R80's spots, so no turnback R80 lays is refused.
- **Fallback only, as she asked:** where a turnback fits within 450 m the router already prefers it (quicker); the
  bound bites only where nothing turns near the end.
- **Rows: 0 added, 0 removed, 2 reworded (R27, D6).** Lending code and `turnless` go.

## Track rules (to her with step 0's counts)
- **R27**, old (master): "A train turns back only at a stop, a track end, a turn point an end stop lends, or a train
  length plus 40 m past a branch." (Her 12-16 00:30: the junction clause is not a rule; T-5951 leaves R27 unchanged.)
  New, whichever of T-5951 and T-6705 lands first: "A train turns back only at a stop, at a track end, or a train
  length plus 40 m past a branch. At a line's end, the crossover or track end it turns at is within 450 m of its last
  stop's platform." (Names the crossover, since the train itself reverses a train length plus 40 m beyond it.)
  Code column: drop `end_turns_on`'s
  lending role, add `net/validate.rs` `end_reach`, `TurnState::reverse`, `check_route_with`; Check adds the new test.
- **D6**, old: "Loaded lines without crossover space on built track turn at the last stop without added delay under an
  alert, and each new update retries stopped lines and legacy turns once."
  New, in plain words: "In a save from an older version, a line with no room for a crossover within 450 m of its end
  station uses v0.4 turning there, and its panel shows an alert. Each new update tries once more to fit a crossover."
  Text only: no D6 code changes.
- **T-6668 changes D6 again, but she has already said yes to that** (12-15, "yes, this sounds great", on removing D6):
  its second landing drops the second sentence, its third deletes D6, and lines like these then show broken until a
  crossover is laid. So she reviews D6's wording once, here; T-6668's landings need no new ask about it. If T-6668's
  third landing lands before T-6705, skip the D6 edit.
- docs/track-and-service.md "Reversing partway" (about :1835): "at a lent turn point" goes; add that a run end's turn
  lies within 450 m of the platform; the T-3595 sentence (a station at a track end turned at without stopping) gains
  "within that reach". The module comment at the top of net/cycle.rs drops its lending sentence.

## Changes
- **net/validate.rs**
  - New `Network::end_reach(stop)`: the nodes within `platform_reach(stop) + THROAT_MAX_M` of station `stop` along
    built track (within 450 m of the platform end), any direction, through any node; a small bounded Dijkstra, sorted
    node list. It steps through piece parts and cuts as well as node ports (an anchored station has no ports of its
    own and joins its piece through `cut_at`, as `turnless` reads it today), or an anchored end station's reach is
    empty. A turn's node is near when it is in the list, or when it ends a crossover host piece whose other end is
    (the far switch of a crossover R80 laid).
  - `Turn`: `Lent` becomes `Far` (an owed turn out of reach); `covered` is `RunEnd` only.
  - `TurnState`: `START`, `END`, `SEG`, `lent`, `can_lend` and the `ends` parameters go; `needs_stop` is `FRESH`.
    `reverse` takes `near: bool` and, owing the turn and not `near`, returns `Far`, checked before the `own` test, so
    an out-of-reach reversal at a node of another of the run's stops can't fall through to `Bare`; the lend branch
    goes. `depart` loses `lent`.
  - `Lends` and `turnless`: deleted.
  - `run_turns`, `end_turns_on`, `open_end_turns`: no `lent` threading. `run_turns` works out `near` for a reversal
    only while the turn is owed and off the stop (a shunt's switch from `shunt_span`, else the reversal's node),
    computing `end_reach(stops[0])` lazily once per call. `end_turns_on` returns (covered, far).
  - `check_route_with`: beside `line_gap`, under the same `!cycle_lenient` gate, any `Far` turn in either run gives
    `Issue::NoWayBack` (the app shows "Trains can't turn back at the end of this line. Add a crossover near the end
    station."). The load mend closes the lenient window before it picks failing lines, so old saves' run-past lines
    go to the mend.
- **net/cycle.rs**: `Pass` holds `reach: [Vec<u32>; 2]` instead of `lends`, `reach[r]` being `end_reach` of
  `c.runs[r].first()` (empty for a circle lap or an empty run), so it names the same stop as `run_turns`' `stops[0]`
  even where run 0's last stop and run 1's first are different nodes of one complex; `search` passes `near` (the
  state's end node in `reach[run]`) to both `reverse` calls; `allowed` refuses `Far`; the `point` test is
  `turn_end(n)` only. `TurnCosts::of` drops `Lent` and gets a `Far` arm (priced as `Bare`): `cycle_cost` and
  `lap_price` call it on stored paths, which can still hold a far turn until the line is checked. `price_visits`,
  `lap_price`: drop the `lent` argument.
- **perdir.rs**: `match_lent` deleted; `match_run_passable` uses `match_kept` alone.
- **runs.rs `reversals_ok`**: takes the far list and refuses any reversal in it (was: allows the borrowed ones), only
  when `!net.cycle_lenient`, the same gate as `check_route_with`. Unconditional, an old save's run-past line would be
  neither broken nor running during the lenient load, so `running_before_repairs` (wasm/mend.rs) would drop it and
  `record_stopped` would miss it if the mend failed.
- **service/build.rs**: `build_run` and `rail_line` drop `lent` (the swap, and the `!lent[r]` term in `end_short`).
- Not touched: `mend.rs`, `saves.rs`, `turns.rs` (the load mend and v0.4 trials work as now), and every file T-5951
  edits (`shunt.rs`, `pair_walk.rs`, `net/propose.rs`, `wasm/turns.rs`).

## Readers, from a search (master 1370a8fbe)
| Thing | Defined | Readers | Owner |
|---|---|---|---|
| `Turn::Lent` | net/validate.rs:10 | validate.rs:21, :100, :736; net/cycle.rs:315 | validate.rs |
| `Lends` | net/validate.rs:32 | validate.rs:749; net/cycle.rs:652 | validate.rs (goes) |
| `can_lend` / `needs_stop` | net/validate.rs:82, :86 | validate.rs:87, :98, :759; net/cycle.rs:836, :849 | validate.rs |
| `TurnState::reverse` | net/validate.rs:90 | validate.rs:765; net/cycle.rs:838, :840 | validate.rs |
| `TurnState::depart` | net/validate.rs:58 | validate.rs:751; net/cycle.rs:807 | validate.rs |
| `turnless` | net/validate.rs:651 | validate.rs:40, :43; perdir.rs:300; tests her_cases_tests.rs:313, wasm/balloon_tests.rs:164, :198, :231, :241 | validate.rs (goes) |
| `turn_point` (stays) | net/validate.rs:643 | validate.rs:98, :661; net/cycle.rs:849; perdir.rs:300 (all go); wasm/mend.rs:81 (stays) | validate.rs |
| `run_turns` | net/validate.rs:742 | validate.rs:734, :779; net/cycle.rs:1281, :1309 | validate.rs |
| `end_turns_on` | net/validate.rs:731 | validate.rs:727; service/build.rs:232 | validate.rs |
| `reversals_ok` | runs.rs:170 | service/build.rs:235 | runs.rs |
| `lent` arrays | net/validate.rs:58, :731, :742, :777 | service/build.rs:69, :232, :511-525 | goes |
| `match_lent` | perdir.rs:294 | perdir.rs:276 | goes |
| `check_route_with` (signature unchanged) | net/validate.rs:517 | validate.rs:438; perdir.rs:703, :706; save/migrate_runs.rs:117; wasm/mend.rs:178; wasm/onetrack.rs:223, :270; world/load.rs:71, :78, :106, :251, :281; tests wasm/plats_tests.rs:364, wasm/tests/route_tests.rs:412, world/impact_tests.rs:849 | validate.rs |
| `cut_at` (stays) | net | net/validate.rs:655 (`turnless`, goes); net/cycle.rs:563; new `end_reach` | net |
| `THROAT_MAX_M` | throat.rs:29 | shunt.rs:10, :122; stubturn.rs:70, :265, :321 | throat.rs |
| `platform_reach` | net/stations.rs:1042 | shunt.rs:78 | stations.rs |

## Deletes
- `Turn::Lent`, `Lends`, `TurnState`'s `START`/`END`/`SEG` bits, `lent`, `can_lend`, `turnless`, `match_lent`, every
  `lent: &mut [bool; 2]` parameter and its swaps.
- R27's lent clause; "at a lent turn point" in track-and-service; the lending sentence in net/cycle.rs's module doc.

## What the player will see
A line whose end station has no turnback within 450 m no longer runs on to reverse at a far branch, track end or
station (on the held saves 13 lines ran 1.1-87 km past; ordinary turnbacks beside the station are untouched). Ending a line there is refused, as it is today where nothing at
all turns. A track edit that leaves a running line no turn within 450 m (removing its crossover) lays one where it fits
(auto crossovers on) or leaves the line broken with "Trains can't turn back at the end of this line. Add a crossover
near the end station." A line ending at a station that can't turn trains (one-way single track, like an airport loop
station such as Heathrow T4) no longer borrows the next station's turn: it shows broken the same way; ending the line
at the station where trains turn makes it run. Building track on from a line's end to a station far beyond no longer
moves the line's turn out there (T-3595 case): it turns at its own end station. Old saves: run-past and lent-turn lines
get a crossover at the end station where one fits, else v0.4 turning there with the existing alert "Trains turn back
at {station} without a crossover." (until T-6668's third landing, then broken). No new player text. Changelog (track):
"Lines no longer run past their last stop to turn back. Where no crossover fits within 450 m of the end, the line
shows broken." This changes how lines route: the orchestrator files the big-design ack.

## Not asked for
- When an edit is refused for want of any turn, the message can be "No way back from this station on one-way track."
  even on two-way track. Reword it to "Trains have nowhere to turn back at this station."?
- Real stations often have a headshunt 500-800 m out. Let a bare track end count up to, say, 800 m?
- The broken alert could name the station: "Trains can't turn back at {station}."?

## Edit time and derived state
- **Edit time ok.** Two bounded walks of about 450 m per router pass, and at most one per `run_turns` call, only when a
  run reverses away from its stop; no whole-world scan, nothing per pair or per line beyond what runs now.
- **Derived state: none.** The reach is worked out when asked, never stored.

## Tests and done command
- **New, turns_tests.rs `t6705_a_line_turns_back_within_450_m_of_its_end`**: `scenes::straight` double track, auto
  crossovers off; A's platform 100 m from the west track end, E's in the middle with track going on 2.4 km to a bare
  end. Shown on the base in the same run: [A, E] runs, turning 2.4 km past E. After: the line is refused (or broken
  with `NoWayBack`). A crossover drawn (`draw_xo`) with its near end 440 m past E's platform end: the line runs,
  turning through its far switch and reversing a train length plus 40 m beyond (the edge R80 can lay, and the 0.46 km
  shape). Near end 600 m past: refused again.
- **Expected results that change (her 23:55 call; listed here for the close check):** wasm/balloon_tests.rs
  `t5426_tallinn_balloon_first_two_stops`, `t5426_tallinn_two_way_trunk_lent_turn`, `t5426_heathrow_t4` (its
  [T4, T23] half; the half with Hatton Cross in the line still runs), `t5426_lent_reversal_only_from_turnless_end`,
  `t5426_heathrow_bare_west_end_lent_turn`, `t5426_tallinn_line_runs`, and `t5695_run_end_turnaround_counted_once`'s
  Tallinn half: each becomes broken with `NoWayBack` (or no cycle), renamed `t6705_...`, `turnless` asserts dropped.
  If any instead runs within 450 m, keep it running and say so.
- **Guards, unchanged:** her_cases_tests.rs `her_t5348_turn_past_crossover` (layout 5: a fresh shunt after a
  turnless stop 0, near the stop), `t5426_tallinn_dead_end_trunk`, turns_tests.rs (t6390, t6323, t6313, t6671),
  stubturn_tests.rs, wasm/tests/route_tests.rs `blueprint_past_a_headshunt_leaves_the_line_running`.
- `built_past_a_headshunt_to_a_station_leaves_the_line_running` (T-3595): if its far station is more than 450 m past
  the end stop, its expectation changes to "turns within 450 m of the end stop, or broken": stop and report the
  metres first.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`; `agent_cargo.py wasm`; `node
  trainworld/checks/held-saves.mjs`; `node trainworld/checks/gates.mjs --change fix`.
- **Stop rules:** a guard's turn moves or breaks: stop, report it with seconds before and after. held-saves: lines
  that change should be the 13 over-1-km lines in "Step 0 results" (plus Otoineppu l84 if borderline), each now
  shorter (a crossover), on v0.4 turning, or broken; any of the 24 0.46 km lines or any other line that changes:
  stop and report (save, line, station, km). The listed ones are the orchestrator's to pin with
  `--why "T-6705: her 12-15 a-45 and 23:55, no run past the last stop, no lent turns"`.

## Production files
- trainworld/sim/src/track/net/validate.rs#Turn#Lends#TurnState#turnless#end_reach#end_turns_on#run_turns#open_end_turns#check_route_with
- trainworld/sim/src/track/net/cycle.rs#Pass#search#of#price_visits#lap_price
- trainworld/sim/src/track/perdir.rs#match_run_passable#match_lent
- trainworld/sim/src/track/runs.rs#reversals_ok
- trainworld/sim/src/track/service/build.rs#build_run#rail_line
- trainworld/sim/src/track/wasm/turns_tests.rs#t6705_a_line_turns_back_within_450_m_of_its_end
- trainworld/sim/src/track/wasm/balloon_tests.rs#t5426_tallinn_balloon_first_two_stops#t5426_tallinn_two_way_trunk_lent_turn#t5426_heathrow_t4#t5426_lent_reversal_only_from_turnless_end#t5426_heathrow_bare_west_end_lent_turn#t5426_tallinn_line_runs#t5695_run_end_turnaround_counted_once
- trainworld/sim/src/track/her_cases_tests.rs#her_t5348_turn_past_crossover (the `turnless` assert only)
- trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md

## How it fits T-5951 and T-6668
- **T-5951** (building, tree t5951): leaves R27 unchanged (her 12-16 00:30) and changes `shunt_walk`, `far_turn_run`, `far_cand`,
  `lay_candidate`; T-6705 touches none of those. It lets more ends turn within 450 m (6 of T-6706's ends), so fewer
  lines fall to T-6705's broken case. Launch the build after T-5951 lands, so its pinned held-save routes are the base;
  step 0 can run now on master. If T-5951 stalls, T-6705 lands first with the same R27 wording.
- **T-6668**: T-6705 adds no load or v0.4 code. Its old-save fallback is D6's existing mend (crossover first, then
  v0.4 turning trials), which T-6668 removes: after T-6668's second landing a current save's run-past line is no
  longer retried on the first load of an update and shows broken; after its third, old saves' lines that would need
  v0.4 turning get a free crossover where one fits and otherwise show broken. So the "Old saves turn at the last
  station by v0.4 turning" in T-6705's Context holds only until T-6668's third landing, and nothing T-6705 builds is
  thrown away by it. Overlap: net/cycle.rs `search` and net/validate.rs `check_route_with` (beside `line_gap`'s ends
  argument), rebase only.

## Estimate and builder
- Step 0: about 15 min, Sonnet builder or the build's own builder.
- Build: about 95 min, Gemini Neon. Similar: T-6537 (+193/-156), T-6671 (+243/-176), T-6390 (+144/-74, about 75 min).
  Here roughly +90/-170 plus seven test flips and one fixture. If it runs long, split at a safe boundary: the lending
  deletes first (mostly deletions and the test flips), then the reach as a follow-up task.

VERDICT: simplest
edit time ok
derived state: none
visible: as asked (no run past the last stop; lent turns go, those lines show broken); three ideas in Not asked for
