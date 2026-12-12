# T-6276 diagnosis: why the nine Korea lines' crossover offers don't fit (read-only, 2026-12-12)

Sources: notes/T-6253-diag-nine.md, notes/T-6253.md (nine-line probe on 66e236817, raw log
`artifacts/trainworld/scratch/t6253q/nine.log`), and the code on master. No runs.

## 1. Code path, invariant, premise

- Offers: `net/propose.rs` `Pass::build_cands` (turn candidates, `turn = true`) and `far_cand`, searched by
  `Network::propose_cycle`. A turn's "room" there is `w1 - w0 - reach(u) - reach(v)` when both ends of the part are a
  platform or track end, else `corridor_run(e).len`, the whole inline run of the piece. The platform the train stands at,
  the turnout clearances and where the 4 tracks end are not counted.
- "Won't fit": `wasm/turns.rs` `lay_candidate`, turn branch (`path_dir(p) != path_dir(q)`), returns `Err((station, station))`
  when `lay_turn` fails. `lay_turn` -> `wasm/crossovers.rs` `arrival_start`/`arrival_side` (starts at the platform's end,
  `platform_cover.from/to`), then `spot_on_side_ex`: per piece `spot_on_piece_ex` over `free_spans_ex` (own platform +5 m,
  or +1.5 m aggressive; a non-station piece end BRANCH_CLEAR 20 m, or SPLIT_ROOM 5 m aggressive), then on to the next
  piece only through `pair_on` -> `track_on_past_crossover` -> `track_partner_inner`, which refuses any node where the
  track meets a turnout ("a trailing merge onto `other` is also a turnout on this track").
- Mend order: `wasm/mend.rs` `mend_old_cycles` -> `mend_cycles` (id order, kept crossovers become track for later
  lines) -> `mend_one` -> `lay_line` -> `lay_input` (one candidate per round, a refused one disabled, search again).
- **Invariant**: a crossover the proposer offers is one the placer can lay; and a station the game itself builds
  (passing tracks) leaves room behind its platforms for a turnback between its tracks.
- **Premise tested**: the refusals are a room question at the station, not mend order or the search bound.

## 2. Why the offers don't fit

All nine are the same case: **a line turning back at a station that has passing tracks**. Every refused offer in the
probe is a turn candidate (both stops equal) on a 4-track piece whose keys lie in slot order 3, 0, 1, 2 (the gaps of
the four offers are 1, 2, 3 and 2 pitches: S of 19.6, 27.1, 32.5, 27.1 m), which is exactly the A A B B piece
`passing.rs` makes (new tracks 2 and 3 outside the old pair 0, 1).

The part windows end where the passing tool cuts: `passing_windows` cuts an anchor's piece at
`platform_len/2 + max(RUN_OUT_M, spread room)` each side, a node station at `reach + RUN_OUT_M` (`loops::station_windows`),
with `RUN_OUT_M = 20` m. The probe's windows fit that every time: 1249, 2501, 2827, 3273, 710 and 3243 end or start at
120 m (200 m platform, 100 + 20), 3805 at 95 (75 + 20), 4164 at 104 (84 + 20), 324 at 80 (60 + 20), 9418 at 0 (a node
station). So behind each platform there are 20 m of 4-track before the cut node, where every track meets a turnout
(A A -> A, B B -> B).

What the placer can use there:
- normal fit: platform +5 m and the cut's BRANCH_CLEAR 20 m leave nothing;
- aggressive fit: 20 - 1.5 - 5 = 13.5 m, against a least S of 19.6 m (1 pitch) to 32.5 m (3 pitches);
- walking on: `pair_on` stops at the cut, since every track there is a turnout, so the double track beyond is never tried;
- the far flavour (`far_cand`) also walks `Through::Plain` and stops at the cut past the platform.

The proposer meanwhile sees `corridor_run(e).len` (the whole 4-track piece, 2 x 120 m), so it offers all four pairings
every time. This is the "something else" option: a passing station can never hold a turnback, and the proposer does
not know it. Not mend order (the same four refusals on a second pass), not the search bound (21 and 66 exhaust
uncapped; the capped ones capped only after the four refused rounds).

Not settled from code: why old master mended these lines on the same passing geometry (565 of 565 stations there too).
Master's network carried the refused-edit port-side corruption T-6253 plan 2 fixed, and different platform picks; a
mend that leaned on a wrong port side would explain it, but nothing here shows it. The goal "every line master
mended" may include such lines; the Korea load after the fix answers it.

## 3. Fix

Simplest general fix, two small steps, one rule each:

1. **Passing tracks run out far enough to turn back** (gets the nine running). One helper owns "the run of track past a
   platform a turnback between two tracks `d` apart needs": `AGGRESSIVE_PLAT_CLEAR + min_radius_s_len(d, r_min) +
   SPLIT_ROOM` plus the 2.5 m snap margin `spot_on_piece_ex` uses, about 41 m for the outer pair of A A B B.
   - Files: `sim/src/track/wasm/crossovers.rs` (new `pub(crate) fn turn_run_out`, beside `min_radius_s_len`),
     `sim/src/track/passing.rs#passing_windows` (out = reach + max(RUN_OUT_M, spread room, turn_run_out)) and
     `#spread_room` caller, and `sim/src/track/loops.rs#station_windows` (take the run as a parameter; loops keep
     `RUN_OUT_M`).
   - Check `capacity.rs:461` `near`, which also reads `RUN_OUT_M` to recognise a station's own pieces: it must read the
     same length for passing pieces.
   - Leave `RUN_OUT_M` itself alone: single-track loops use it (`loops.rs:29, 114`) and have no turnback.
   - Test first: a fixture shaped as Korea's case (double track, 200 m platform, passing tracks, a line turning there).
     `lay_line` lays a turnback after the change and not before. Then the full suite and one Korea day-1737 load
     (`t6179_day324_loads_in_time`) by a builder: the nine plus 35 should mend.
   - About 60-75 minutes of one agent (sim median 40 min, plus the Korea load and its wait).
   - **Moves routes: yes.** Every passing station's 4-track runs about 21 m further each side, on old saves at load and
     when a player lays passing tracks. Track cost rises a little, `crowded` may refuse passing at a few closely spaced
     stations, and the mends that now succeed change service. NYC figure diff at landing as usual.
   - A faced station (spread room > 20 m) has its run-out in the S, where rails are not plain. If the fixture fails
     there, run = spread room + turn room. Decide this on the fixture, not up front.
2. **The proposer prices a turn's room as the placer does** (the invariant; stops futile rounds anywhere else, such as a
   station with a junction close behind its platform).
   - In `sim/src/track/net/propose.rs#build_cands`, for `turn`, room = the inline run from the platform's end to the
     first non-inline node or other platform on the arrival side, minus the same helper's clearances. This replaces
     `corridor_run(e).len`.
   - About 40 minutes. Moves routes only where a refused offer used to cost a round; final routes rarely change.
   - It can land after step 1 or be dropped. Step 1 alone fixes the nine.

Probe, only if the step 1 fixture already passes on master (that would mean the cause above is wrong). Prints only,
one Korea day-1737 load on master, at each turn refusal in `lay_candidate` for the nine lines:
- piece length, anchor middle and `platform_cover` from/to;
- the window `spot_on_side_ex` gets on each leg;
- `free_spans_ex` (normal and aggressive) and the least S;
- `pair_on`'s result at the leg's far node, with that node's port count.

Expected: length = 2 x (reach + 20), a window of 20 m or less, and `pair_on` None at the cut. About 30-40 minutes.

## 4. Other open tasks

- T-6195 (Add passing tracks lays the crossovers locals need) is the nearest. It puts crossovers in the same run-out,
  so it needs the same room and should use the same helper. It does not fix this, though: it lays crossovers for
  locals to reach the passing tracks, not turnbacks.
- T-5951 (a junction past a crossover leaves room to turn back) is R27's shunt room past a switch, not placement.
- T-5499 (4-track pair crossing) and track-simplify T-5456 / T-5489 do not touch it.
- None fixes this.

## 5. The beta players' reports (feedback sort 12-12, bug 2)

- **Old 0.4 saves' lines lose their crossovers (Discord 1581196569003425995, 1581207787684233269).** Same path, partly
  the same cause.
  - Old lines that turned without a real crossover fail the strict check at load and go to `mend_old_cycles`.
  - Each one left broken there is a refused or capped mend.
  - Wherever a station has passing tracks (the `PASSING` bit, laid at load), the refusal is this cause.
  - Elsewhere it is the same family, a throat shorter than the placer's floor before the first turnout (a junction or
    station close behind the platform). Step 2 stops those offers but does not make room. Making room past a
    junction needs a placer walk through a turnout (`crossovers.rs#spot_on_side_ex`/`pair_on`), a bigger design.
- **Real-world starts have no end crossovers.** Likely the same path: a sandbox's real network opens from a prebuilt
  save through the same load and mend (`TrackApi::load` -> `mend_old_cycles`), so its refusals are the ones above.
  - A separate possibility worth one look: a line ending at buffer stops can run on a stub turn
    (`stubturn.rs`, far or arrival flavour) with no crossover. D1 then lays none, by design (`net/propose.rs`
    `propose_cycle`, `wasm/turns.rs` `lay_input`), unless the station is a Terminal (D2 scissors).
- **Adding crossovers manually doesn't take (1797079261).** Separate, low confidence. Guess: a line left broken at load
  is not searched again when the player lays a crossover, because the edit reroutes only lines whose stored path
  touches the edited pieces, and a broken line's stored path may not.
  - Where it would sit: `world/reroute.rs` (which lines an edit reroutes) and `wasm/lines.rs` (broken-line handling).
  - The report's diagnostics, if attached, settle it before any code.
- **"Delay from single track" on double track with no crossover (1797077267).** Downstream of the missing crossover,
  not a separate fault.
  - With no crossover the line turns by a stub turn, running wrong-way on one track (`stubturn.rs`). R61 then counts
    that stretch as one track used both ways (`throat.rs` `section_directed`, `capacity.rs` `build_sections`).
  - Once a turnback is laid behind the platform the stretch shrinks to the throat. If the message still shows on a
    line that has its crossover, it is a separate capacity bug in `build_sections`.
