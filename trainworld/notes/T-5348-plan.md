# T-5348 plan: one reversal rule past a switch, on two-way or one-way track

**Context.** Her Cromakill check (12-08) fails: the line skips the existing crossover past its end stop, and a new crossover gets laid. There are two causes:
- **One-way track has no shunt.** On one-way double track the only way to turn over that crossover is a stub turn. A stub turn's wrong-way leg runs to the next station or track end (`stub_walk`, `stubturn.rs:124-175`). At Cromakill that is about 1 km out and back to Park Plaza Drive, plus `wrong_s`. T-5543's shunt needs two-way track (`shunt_back`, `shunt.rs:26-33`; `compile.rs:673`).
- **A shunt past a terminus pays a turn the stop already paid.** The first reversal past a run end's stop is free (`bare`, `cycle.rs:804`). A shunt still pays `TURN_MIN_S` (60 s) unless the terminus is `turnless` (`cycle.rs:834`), and a two-track terminus never is. A new crossover in front of the platform costs `XO_TIE_S` (20 s), so the new crossover wins.

Her call (DECISIONS.md 2026-12-08): a train may turn back on one-way double track by running about a train length past a crossover and reversing over it.

## Simplest model (the check's, confirmed against the code)
- **Shunts are not stored.** `nt.shunts` is read only by `shunts_from` (`compile.rs:1121`). Every guard that builds it (`compile.rs:664-677`) tests the node, the piece and the moves next to it, and all of that can be read at search time. So `shunts_from(p)` = `moves_from(p)` chained with `stub_from(p)`, filtered by one `shunt_ok(p, h)`. Two-way and one-way shunts become one code path with one copy of the guard, and one node table goes.
- **Wrong-way legs still come from `StubTurns`.** No node table leads onto one-way track against its way (`stubturn.rs:19-21`). `StubTurns` is the one owner of wrong-way entries, and every path reader already asks it (`entry_track`). Borrowing its rows is cheaper than adding a second way to name them.
- **On the edge:** step 6 exists only because `wrong_s` is charged on the move between a wrong-way leg and its crossover, and a shunt uses that same move. Capping wrong-way legs at the 450 m throat and deleting `wrong_s` would be simpler, but that undoes T-5424 and is her rule change.

## Invariant
A train reverses only:
- at one of its stops,
- at a track end, or
- in a shunt `shunt_m` (longest train + 40 m) past a switch, on two-way or one-way track.

It runs against a track's way only between that reversal and the crossover next to it. The first reversal after a run end's stop is that stop's turn and is free, whichever kind it is. A free reversal is booked either as that fresh turn or as a lent turnaround, never both.

## Steps
1. **`cycle.rs:826`:** set `stub_s = turn_s` and remove the `stub_s` parameter (`713`, `724`, `837`, `880` read `turn_s` instead). Cut the sentence of the doc at 709 about a stub turn back at a station that is no stop. This deletes the 1 km "run to a station it doesn't stop at" move. `stub_walk` stays for turns at the line's own stop and at track ends closer than `shunt_m`.
2. **`stubturn.rs` `stub_at` (87-120):** record each crossover end's first leg and its move even when `stub_walk` returns None (a junction past the crossover, 165-171).
   - Facing: move `(inn, p0)`, leg `p0`.
   - Trailing: move `(flip(p0), out)`, leg `flip(p0)`.
   - No turn and no `StubW`. The sort and dedup at 78-82 merge them with full walks.
3. **`shunt.rs` `shunt_back`:** resolve `h` and its way back with `entry_track` instead of `track_of`. The doc says one-way track shunts on a stub leg.
4. **`compile.rs`, drop the table:**
   - Delete `NodeTracks::shunts` (96-99), its `NONE` init (533), lines 664-677, and `Rows` (102-108, 1044-1048). `rows_from` takes the `turns` bool, as `table_from` does.
   - `shunts_from(p)` = `moves_from(p).map(|x| x.0).chain(stub_from(p)).filter(|&h| shunt_ok(p, h))`.
   - `shunt_ok` holds every guard:
     - `p` does not end at a cut (`moves_from`'s cut rows; the table never held them), and its node is no station and no track end;
     - `h`'s piece is built, not a busway, and tram track only from tram (the old 673 test);
     - `shunt_back(h)` is Some;
     - from the way back there is a way out other than `flip(p)`, in `moves_from(back)` or `stub_from(back)` (a trailing crossover's way out is a stub move).
   - `shunt_shape` (`shunt.rs:48`) keeps calling `shunts_from`.
5. **Free reversals off the stops, one booking rule:**
   - `cycle.rs:834`: shunt cost `if lend_ok { 0.0 } else { bare }`, allowed when `!at_stop && !locked && (lend_ok || off_stop)`. A fresh shunt is then free and stays allowed under `no_partway`, as a track end is.
   - `cycle.rs:874`: `(lent || shunt) && lend_ok && bare != 0.0`. A free fresh reversal is never booked as a lend, whatever its kind. This fixes the check's fresh+turnless mismatch (the router set `LENT0` while `validate.rs:637` took the fresh branch). It also fixes the same mismatch at a non-stop station turn point, where 808's `lent` has the same shape today.
   - `cycle.rs:880`: set `FRESH_USED0` on `bare == 0.0` instead of `stub_s == Some(0.0)`, and rewrite the comment at 878-879.
   - `validate.rs:637`: `fresh && off_stop && (shunt || turn_end(node) || platform_len(node) > 0)`. `platform_len` stays for stored cycles that turn at a non-stop station (R32).
   - The other `end_turns_on` callers need no edit and get the change through the function: `end_turns` (611), `open_end_turns` (676-678), and `service/build.rs:178`. That last one marks a fresh shunt as the run end's turn; `capacity.rs:733` already skips shunts.
6. **Stub moves next to a shunt pay no `wrong_s` and hit no reuse cap:**
   - Router: pass the label's `shunt` flag into `next` (`cycle.rs:783` to `837` to `713`). When the flag is set, stub steps out of the way back cost 0 and skip `reused` (720). A trailing shunt over a fresh crossover whose full stub is over `NEW_XO_REUSE_MAX_M` is then no longer blocked. A facing shunt never takes the stub move in, since its step goes from `st` straight to the way back.
   - Pricing: one helper, `wrong_cost(e, stops, path)` in `stubturn.rs`, sums `stub_w` over a run's moves. It skips the two moves next to each shunt (into `h`, and out of the way back). It replaces `cycle.rs:1106-1110` (per run; the two joins are at stops) and `1138-1142`.
7. **Docs:** rewrite R27, add a DECISIONS line (noting that previews still use long stubs, see gaps), and add a changelog item (track, `--fix`).

## What the player will see
At a terminus on double track with a crossover just past the platform, the train runs past the crossover by about its own length + 40 m, stops, and reverses over it. No new crossover is laid. This now works on one-way track. On two-way track the shunt no longer loses to a new crossover in front of the platform. The existing crossover still loses where the extra running costs more than the new crossover's 20 s margin plus its crossing (R30).

A line that now turns by running the wrong way to a station it doesn't stop at will shunt instead once an edit re-routes it. Where the stretch past the switch is shorter than its train, it gets a new crossover instead, or no route when auto crossovers are off. Two-way track already behaves that way.

## T-5348's second half: already done
"Accepts adding a platform the line runs past" (TASKS.md:613) is already checked on master by `t5348_passed_through_return_platform_and_reach_parity` (`wasm/exact_tests.rs:1948`). The test is live, not ignored, and `her_cases_tests.rs:6` lists it as her Bastioni case. In both exact and non-exact modes, the passed-through return platform reports Ok and adds as a stop. `try_add_return_platform` is gone, but the behaviour holds. The worker confirms the test passes in the full suite, and landing closes T-5348 whole. If it fails, that is a new task, not part of this one.

## Files and minutes
`compile.rs`, `shunt.rs`, `stubturn.rs`, `net/cycle.rs`, `net/validate.rs`, tests in `her_cases_tests.rs`, plus `docs/track-rules.md`, DECISIONS.md and the changelog. About 115 minutes of one Opus worker: code about 45, tests about 40, full suite and docs about 30. This is my read from T-5543's diff; the ledger has no build minutes for it. One landing.

## Edit time
OK. `shunts_from` now does a little work per call instead of reading a stored row. It checks the node first, so stations and track ends return at once. At a switch it reads a few `moves_from`/`stub_from` rows, each with one `moves_from(back)`. It runs only for router states where a shunt is allowed, and in `shunt_shape` per path index. `compile_stub_turns` gains one push per crossover end. Nothing loops over the whole world per stop, pair or line.

## Derived state
One table fewer (`NodeTracks::shunts`). The first-leg rows go into `StubTurns`, which is already rebuilt in full at each compile (`derive.rs:217`) from track geometry alone. Storing them per line would be worse.

## Readers (found by search)
- **`shunts_from`:** `shunt.rs:48`; `cycle.rs:732`.
- **`shunt_back`:** `shunt.rs:47`; `cycle.rs:733, 893` (the path rebuild calls `shunt_back(back)`; `entry_track` keeps it symmetric on one-way track).
- **`end_turns_on`:** `validate.rs:611, 676-678`; `service/build.rs:178`. It must match `cycle.rs:857, 874, 880` (`t5695_run_end_turnaround_counted_once`).
- **Shunt readers, no edit needed:** `validate.rs:377, 404`; `compile.rs:1127`; `invariants.rs:131`; `cycle.rs:946, 1081, 1098`; `service/build.rs:85-97`; `service.rs:193-200`; `throat.rs:39`; `capacity.rs:733`; `runrows.rs:99`; `snapshot.rs:359`; `lines.rs:726`; `route_search.rs:843`; `vias.rs:405`; `platgoal.rs:539`.
- **Stub table:**
  - `entry_track`: path readers, meaning unchanged.
  - `stub_move_ok`: `validate.rs:348`; `crossovers.rs:1522` (counts the crossover through `(inn, p0)`).
  - `stub_steps`: `paths.rs:885, 967`; `cycle.rs:724`.
  - `stub_w`: `cycle.rs:720, 1108, 1140`; `stubturn.rs:198`.
  - `stub_leg_d` (`throat.rs:27`): unused first legs count as two-way only where no line runs the piece.
  - Unaffected, since first legs hold no turn: `stub_from` in `turnless` (`validate.rs:542`), `stub_turns_into`, `stubs_turning_at`.

## Tests
- **New `her_t5348_turn_past_crossover`** in `her_cases_tests.rs`, copied from `t5415_existing_far_beats_new` (`turns_tests.rs:210-226`). Both termini are two-track, with a crossover 100 m past each platform and 1500 m of track on to a station P the line doesn't stop at, as at Cromakill. Five layouts:
  - one-way facing;
  - one-way trailing;
  - one-way facing with a branch between the crossover and P;
  - two-way facing;
  - one-way trailing with stop 0 `turnless` (on one-way single track), to pin step 5's booking.

  For each, check:
  - the drawn crossovers are in `line_crossovers`, and no new one is laid;
  - one reversal at each end, each a shunt with both legs `shunt_m` (asserts as at `her_cases_tests.rs:126-143`);
  - the cycle time equals the validated price;
  - `no_two_way_double` holds.
- **`t5415_existing_far_beats_new`** passes unchanged: its tail ends at a track end.
- **Then `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`** (on the worker allowlist), since routes move. `wrongway_tests` and `stubturn_tests.rs:312` pin step 6's `wrong_s` totals, `t5695_run_end_turnaround_counted_once` pins step 5, and `t5348_passed_through_return_platform_and_reach_parity` pins the second half.
- **NYC figure diff at landing:** stored cycles stay until an edit (R32), so expect almost no change on load.

## R27 as it would read
| R27 | A train turns back only at one of its stops, at a track end, or in a shunt right past a switch, reversing its train length + 40 m in, on two-way or one-way track. The first reversal past a run end is that stop's turn and costs nothing more. It runs against a track's way only between that turn and the crossover next to it. | rule | `shunt.rs` `shunt_back`, `shunt_m`; `compile.rs` `shunts_from`, `shunt_ok`; `stubturn.rs` `stub_at`, `wrong_cost`; `net/cycle.rs` `next`, `search`; `net/validate.rs` `end_turns_on` | `her_cases_tests.rs`, `wasm/stubturn_tests.rs`, `wasm/turns_tests.rs` |

## Gaps left
- **Previews and tier-3 reachability** (`paths.rs:885, 967`) still turn by the long stub at stations that aren't stops, and don't shunt. Previews can then disagree with the router (R36). The DECISIONS line says so.
- **`far_cand`** (`cycle.rs:620-682`) still prices a new far crossover by the old run to the track end. It only competes with other new crossovers, so R30 still holds.
- **Her layout's distances:** a shunt needs at least `shunt_m` (160 m) from the switch to the next node, and it wins only while the extra running stays inside R30's 20 s margin. Nobody has measured Cromakill: the worker reads both off her save first, and if the bug doesn't reproduce in 2 runs, it stops and reports the shape it needs.

Ask Anita: lines that now turn back by running the wrong way to a station they don't stop at would shunt past a crossover instead, or get a new crossover where the stretch past it is shorter than the train. And on two-way track, a terminus with a crossover just past it would use that crossover instead of laying a new one in front of the platform. Is that fine as part of your 12-08 call?

VERDICT: PASS simplest: shunts read from moves and stub rows through one shunt_ok, node shunt table deleted (on the edge: step 6 exists only because wrong_s is charged on a move a shunt shares; capping wrong-way legs at the throat is simpler but her rule change)
VERDICT: PASS edit time ok: node check first, a few rows per switch, no world-wide loops
VERDICT: PASS derived state: one table fewer; first-leg rows in StubTurns, rebuilt at each compile (derive.rs:217)
VERDICT: PASS visible: trains on one-way or two-way double track reverse about a train length + 40 m past a crossover beyond the terminus instead of getting a new one; lines that turned at a station they don't stop at shunt instead, or get a new crossover where the stretch is too short
VERDICT: PASS gaps: cycle.rs:874 booking, the cycle.rs:720 reuse guard and the end_turns_on callers covered (steps 5-6); passed-through platforms already done and tested (exact_tests.rs:1948); previews, tier-3 and far_cand left as recorded

## Plan check gaps for the build (notes/T-5348-check.md)
Step 2 must not leak free wrong-way bridges between two crossovers on one piece; add explicit edge_tracks >= 2 and runs guards on the fallback.

## Amendment 2026-12-09 (her ask, after the Code written review)

Anita (12-09): a plain joint, where one track piece continues into the next with no switch, must not end the room a shunt needs, since piece boundaries are invisible to players. The shunt's room is walked along the track through plain joints until a switch, a station or a track end (shunt_walk, shunt_span, shunt_len_at, shunt_plain_next), with the test her_t5348_shunt_through_plain_joint. A junction close past the switch still blocks (T-5951, after 0.5).

## Amendment 2026-12-09 (design round, notes/T-5348-design.md)

At one of the line's own stops passed out of order, a train doesn't reverse there except as a track end (paid) or a lend (free), as on two-way track: step 1 removes the stub turn there (keeps: the turn at the stop a train is calling at, track ends, lends). The t5583 fixture's drawn crossovers keep that test's claim; the out-of-order turn is not restored.
