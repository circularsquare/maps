# T-6313 survey: why a turnback crossover finds no room, and what would remove each cause (read-only, 2026-12-12)

Her 12-12: no new turns without a real crossover; find what leaves no room and remove it. Master e1e56a278 plus the T-6276
tree (.tw-trees/t6276), read only. Paths under `trainworld/sim/src/track/`. Rows: R27, D1, D6, R59, E29. Counts are from notes.

## How the refusal is decided
`wasm/turns.rs:219-230` `lay_candidate` -> `lay_turn` (:271) -> `spot_on_side_ex` (`wasm/crossovers.rs:1409-1480`), normal fit
then aggressive (:286). The walk starts at the platform end on the arrival side (`arrival_side` :571), searches each piece's free
spans (`busy_spans_aggressive` :356-384: own platform + 1.5 m, `SPLIT_ROOM` 5 m at a non-station node), needs `least` =
`min_radius_s_len` (:167; 19.6 / 27.1 / 32.5 m at 1 / 2 / 3 pitches of 4 m, rail r_min 25 m) at :1305 and :1331, then steps on
only through `pair_on` (:426) -> `net/conns.rs:1008-1021` `track_partner_inner`, which stops at ANY node where the track meets a
turnout, facing or trailing. It also stops at another station's platform (`anchor_obstacle_ex` :665-686) and after
`THROAT_MAX_M` 450 m (:1421, :1463). Each cause is one of these stops before a gap of `least` + clearances.

## Causes, most common first
1. **A turnout close behind the platform; the walk can't pass it.** Count: Korea, the nine T-6253 lines (21, 66, 91, 99, 112,
   129, 131, 138, 159) plus 35, four room refusals each (notes/T-6253.md:225-234), all at passing-track stations; the 2 Discord
   beta reports of old lines losing crossovers (feedback-sort-2026-12-12.md item 2) are this path. Three shapes, one fault:
   - a. passing tracks cut `RUN_OUT_M` 20 m past the platform (`loops.rs:17`, `passing.rs:56`): 20 - 6.5 = 13.5 m free vs 19.6 needed;
   - b. a branch drawn off a station's track starts platform + `PLAT_TURNOUT_CLEAR` 5 m past it (`wasm/draw.rs:1003`, :1052-1076;
     E29), or a junction close behind: count unknown;
   - c. a track-count change next to a station cut `PASSING_RUN_OUT` 20 m past it (`wasm/rebuild.rs:53`, :1419-1462): count unknown.
   Real railway: the train runs back wrong-way through the merge or junction turnout to a crossover on the double beyond it. Change: `pair_on` follows each track onto its one onward partner when both tracks of the pair
   land on the same piece (a trailing merge in the walk direction, or the through leg of a facing junction, as
   `Through::PastTurnout` does for routing, `net/corridor.rs:27`); tried only after both fits fail before the turnout, so every
   spot found today stays where it is. Player sees: the crossover 25-60 m further out, past the station's 4-track end or the
   junction; turning trains cross that turnout. Routes on existing saves: running lines unchanged (the placer runs only when
   laying); lines broken at load and stop edits refused today now lay and run. T-6276's plan calls this useless (past the merge
   "the outer tracks are gone"), but the router sees real track a cycle can use: the fixture must show the cycle closing.
2. **Search and round caps after futile offers.** The proposer's room is the whole corridor (`net/propose.rs:87-91`), so it offers
   turns the placer refuses, a `LAY_ROUNDS` (32, `wasm/turns.rs:38`) round and a search each. Count: 7 of the nine Korea lines hit
   the 200k cap on their last round (T-6253.md:234). Change: the proposer prices a turn's room with the placer's walk (T-6276
   follow-up 1). Player sees fewer refusals; routes move only where a capped line now closes.
3. **The departure side is tried only toward a buffer stop.** `far_cand` (`net/propose.rs:128-195`) walks past the platform on
   `Through::Plain`, returns None at a turnout (:184-185) or another station's node (:178), and needs a track end (:181). On
   through track it is never offered, though her 12-01 answer (asks-log a-2026-11-30-25: "placing crossover past station if no room
   on arrival side") and R27 (a train length + 40 m past a switch) allow it. Count unknown. Real railway: run on past the
   platform, cross, come back. Change: offer a crossover past the platform on through track, turned by the existing shunt
   (`shunt.rs`), priced with its shunt time. Player sees a crossover beyond the station and trains running past it to turn.
   Routes: new option only; D1 still needs 20 s saved where a round trip exists.
4. **Another station's platform close behind** (`anchor_obstacle_ex` :665-686): needs 22.6 m between platform ends (1.5 +
   19.6 + 1.5). Count unknown. Real railway: turn beyond the stop's far side (cause 3's change covers it).
5. **A ramp right behind the platform.** A level change cuts `PAST_PLATFORM` 2 m past the platform (`wasm/rebuild.rs:56`); ramps
   are barred (`crossovers.rs:378-381`, :722), 160 m+ a level (`params.rs:127`), so 2+ levels on a long ramp pass the 450 m walk.
   Count unknown, likely rare. Real railways keep turnouts off steep grades. Change: that cut reads `loops::run_out` (T-6276's
   owner), not 2 m; the ramp starts about 40 m further out. Wide pair spacing (`crossovers.rs:1288-1302`) is no cause alone: it
   raises `least` (32.5 m at 3 pitches) so causes 1, 4 and 5 bite sooner.

## Sharper turns and shorter crossovers: checked, they don't fix it
- The aggressive fit is already at 25 m radius, 19.6 m long at 4 m (`params.rs:9`). Real tram turnouts go down to 25 m and a
  scissors was built from 25 m turnouts (Manchester Metrolink, ORR: https://www.orr.gov.uk/media/18519/download). Real main-line
  turnouts start near 1:9 R190, 27.1 m long, 40 km/h (Univ. Wuppertal Bahnverkehr 1 formula sheet, 2011:
  https://bahnsys.uni-wuppertal.de/fileadmin/bauing/bahnsys/Bahnverkehr_1_LuFG_Oeffentlicher_Verkehr_2011_FORMELSAMMLUNG_ZUR_VERTIEFUNG.pdf),
  about a 55 m crossover at 4 m (the S formula), close to the game's 58 m normal want (`params.rs:76-78`).
- Fitting cause 1a's 13.5 m needs R = (13.5^2 + 4^2) / 16 = 12.4 m, a busway radius. Cutting `SPLIT_ROOM` 5 -> 2 m (real turnouts
  can sit nearly back to back) leaves 16.5 m, which needs R 18 m (tram minimum) and still fails 2- and 3-pitch pairs.
- A scissors is one crossover's length (the game lays the X, T-5462). Tighter geometry buys 3 m at most, below real heavy
  rail: the room is lost where the walk stops, not to the crossover's length.

## What T-6276 removes
- Removes 1a for passing tracks laid from now on and for 0.4 saves' `PASSING` bits laid at load (`passing.rs:420`
  `lay_old_passing`), and 1c for rebuilds (run = `turn_run_out`, about 41 m on a double, 50 m on a quad; `throat.rs` in its tree).
- Leaves: passing tracks already in 0.5 beta saves (20 m, its follow-up 2; task 1 covers them with no migration), 1b, causes 2-5.
  Built, full suite green in its tree; the Korea after-load is the orchestrator's, so "all nine mend" is not shown yet.

## Tasks I'd file (biggest win first)
1. **Turnback search walks on through turnouts where both tracks continue** (about 90 min): fixtures branch at platform + 5 m, 20 m passing piece; Korea load.
2. **Proposer offers only turns the placer can lay** (about 60 min): T-6276 follow-up 1, reading fix 1's walk; fewer capped mends.
3. **Turn past the platform on through track when arrival side is full** (about 120 min, a design call on shunt pricing first).
4. **Level change beside a station leaves turnback room** (about 40 min): `PAST_PLATFORM` cut -> `loops::run_out`.
