# T-7139 shortcuts: which stop clicks are hard, and exact ways to skip work on the easy ones

d7139b, 12-19, master 034b0ae41. Read-only: code reading plus Node probes on her Seoul day 113 save, main tree WASM
(`artifacts/trainworld/scratch/d7139b/`: probe.mjs, tracks.mjs, endslots.mjs, split.mjs, dangjeong.mjs, their logs).

## For Anita
- Most stop clicks are easy. I clicked 23 stations that Seoul lines already run through: 19 went straight into their own gap, route unchanged.
- The hard ones are stations on four-track lines where the line has no platform on its own track, at least one way.
- Dangjeong, Yongsan: the line passes a platform going one way, but comes back on a middle track with none. Stopping both
  ways means crossing tracks far away, the search runs out of budget, and the stop becomes a new end (Dangjeong goes after
  Seoul, trains double back 25 km) or is refused (Yongsan).
- Daebang: the line runs on the express pair beside the station, never on its platforms, so it becomes a new end too.
- Geumjeong: fine on a short test line; on the real 15-stop line the budget runs out and the fallback's crossovers don't fit.
- Looking only at the two neighbours can't copy this: the answer hangs on the line's far ends and on the budget.
- About 80% of an easy click is trying the stop as a new end at each end of the line. Every other gap gets a quick
  "could this even win?" check first; the ends don't.
- Shortcut 1: give the ends that check. A mid-line stop can't win as an end 30 km away. Exact: same placement, same route.
  My guess: 40-80% off an ordinary add, 1-8% off the four Seoul ones.
- Shortcut 2: work out the "fastest possible time between two stops" figures once per click, not per gap. Exact, small.
- The Seoul four stay slow: the budget decides them, so any faster search changes their answers. Your call, later.
- Odd: the "stays on route" marker checks one direction only, so Dangjeong and Yongsan look easy and aren't.

## 1. What the differing cases look like

Facts used: `stop_tiers` tier 1 ("adding it stays on route") comes from `stopped_at`, which checks run 0's path only
(lines.rs `stopped_at`, `passed_slots` over `d.path`). `slot_cands` puts the new stop in both runs. `price_slots` tries
gaps in order of added straight-line length, searches the first with no bound, later interior gaps under the best so far,
and end gaps (they move a line end) always with no bound plus a turnback proposal.

| Click | What the line does there | Master | Neighbour-only (A, X, B) | Kind |
|---|---|---|---|---|
| L14/L15 Yongsan | tier 1: run 0 passes a platform. Yongsan has 12 track slots, 4 and 9 unplatformed. T-7103: its own gap does route, beyond the cap, 1,687 entries against 1,246 for the end gap (a long wander) | gap search capped (200k) twice, so no price; end gap after Seoul wins, its crossovers don't fit: refused (NoRoomForCrossovers / LinePath) | also refused; a 3-stop line Yeongdeungpo, Yongsan, Seoul is reordered so Yongsan becomes the end | platform one way only, plus the cap. Same answer both ways |
| L14/L15 Dangjeong (between Uiwang and Gunpo) | tier 1, passed in gap 9 (L14) / 16 (L15) | accepted as a new end after Seoul (gap 14 / 21), 2.6-3.2 s. With auto crossovers off it goes into its own gap | not probed | platform one way only: a terminus needs one platform and a new turnback, a through stop needs a platform each way |
| L14 Geumjeong | tier 1, passed in gap 10 (Gunpo-Anyang). Platformed slots 0,1,2,5,6; the middle two have none | its gap's existing-track search capped (200k); the crossover plan for that gap prices 5,095 s and wins; the commit can't build it: LinePath | accepted in its gap. Growing the test line 2, 4, 6, 8, 10 stops: always accepted, in its gap on 2 and 6, as a new first stop on 4, 8 and 10 | the cap (a longer line makes the same question bigger), near-ties between own gap and new end, and a plan whose crossovers then don't fit |
| L14 Daebang | tier 2: the line runs on the express pair beside Daebang's 4 platformed tracks | both nearby gaps capped twice (800k states); new end after Seoul wins (7,480 s): trains run to Seoul and come back to Daebang | new end before Yeongdeungpo (the short line's other end) | no platform on the line's tracks; which end wins depends on where the line's ends are, which the window doesn't have; the cap decides the near gaps |

General kinds:
1. **Clean**: the line passes a platform both ways. Stop goes into its gap, route unchanged.
2. **Platform one way only** (two runs): run 0 passes a platform, run 1 a track with none. Stopping both ways needs a track
   change; the cheapest answer is often a new end with a new turnback, far away. Hidden by the one-way marker.
3. **Not on the station's tracks** (the quad pair beside it): needs a track change both ways, or a new end.
4. **The cap**: 200,000 states per search. Long lines through stations with 9-13 platforms make the same question bigger, so a
   gap that closes on a short line has no price on the real line. Master's answer is then "best of what finished".
5. **Near-ties** between own gap and new end (Geumjeong's growing test lines flip between them).
6. **A plan that can't be built**: the winner is a crossover proposal whose crossovers don't fit at commit; refused.
Train length (`shunt_m` from `cars_fit`) and tie order played no visible part in these four.

How often, on this save (probe.mjs part B, 55 clicks over 16 lines):
- Stations a line already runs through (tier 1): 23 clicks. 19 into their own gap (18 with the route unchanged), median
  1.65 s. The other 4 are kind 2: Dangjeong twice (new end after Seoul), Yongsan twice (refused).
- Stations beside the line on other tracks (tier 2, nearest by detour): 32 clicks, 29 accepted, 24 of them as a new end, 0 in
  the nearest gap; median 11.8 s, up to 33.6 s (L7 Guil). These are Seoul's slowest clicks, slower than the four targets.
- So in ordinary play kind 1 is the common case wherever a line runs through stations; kinds 2-4 cluster on the four-track
  Line 1 corridor (Seoul to Cheonan, Guro to Incheon).

## 2. Shortcuts

The invariant every shortcut keeps: **each click picks master's gap and master's route**, including master's cap
outcomes and its tie rules (`beats_choice`: within 0.001 s, appended first, then stop spread, then earlier candidate).

What "price the obvious gap first, then skip gaps whose cheap bound costs more" already looks like on master: the order by
added straight-line length puts the passed gap first; every later interior gap is searched under the best so far, and the
search's first step already drops it if its floor (`Pass::rest` at the start: per-hop fastest times over pieces from
`HopBounds`, plus the terminus stands) is above that bound. So interior gaps already have the cheap check. Three things stop
it helping on Seoul: the obvious gap caps (no best yet), end gaps are exempt from the bound, and near gaps' floors are below
the best because the floor ignores which track the train is on.

Measured where an easy click's time goes (split.mjs, endslots.mjs; 15 clean clicks, auto crossovers on as she plays):
- Click 0.44-2.46 s; committing the same answer directly (`set_stops` with the click's order) 0.07-0.32 s; so 80-88% is
  choosing the gap.
- Same click with auto crossovers off (end gaps then bounded like the rest, no turnback proposal): 0.02-0.22 s, commit
  0.01-0.08 s.
- So the end gaps' unbounded search plus turnback proposal is 76-85% of an easy click (L1 Sindorim 0.85 of 1.11 s; L13
  Seryu 2.05 of 2.46 s).

### Ranked

**S1. Floor check for end gaps (exact).** In `price_slots`, before an end-moving candidate's unbounded search, compute its
floor (the same `rest` the search would start from) and skip it when floor > min(best bound `b.1`, `initial`) + 0.001.
- Why exact: the floor is admissible for both existing-track cycles and proposals (it ignores tracks and turns; crossovers
  only add their 20 s; `recount` still charges each laid crossover once). A skipped candidate could only have returned a price
  above best + 0.001, a cut, or a capped None: each loses, none changes `best`, so no later search gets a different bound
  and no cap outcome moves. The 0.001 margin keeps every tie candidate in. Master's order is unchanged.
- The harness already proves it: `Bound::Check` prices every slot bounded and unbounded and asserts the same pick; with S1
  only in bounded mode, every test that adds a stop checks it.
- Saves: on a clean add in mid-line, both ends (most of the 76-85%); near an end, only the far end. Guess 40-80% off an
  ordinary add's wait (about 0.8 of 1.1 s on L1 Sindorim). On the four Seoul targets, the far-end losers in T-7103's table:
  L14 Yongsan slot 15 (3.1% of the click's states), Geumjeong slots 0 and 15 (up to 7.7%), L15 Yongsan slot 22 (4.6%),
  Daebang slot 15 (1.4%), plus Daebang's reorder candidate in `quickest_runs` (14.5%) if its floor clears 7,480 s (unknown).
  L15 Yongsan slot 0 (8,708 against 8,579) is a near loser and stays.
- Cost: one landing, about +30 lines (a `cycle_floor` sharing `Pass::new`'s aim loop, so one copy; 6 lines in
  `price_slots`), open lines only (loops fall back), about 45-60 min. A native run of the test-only search counts on the four
  targets and the 15 clean adds gives the percent.

**S2. One `HopBounds` per click (exact).** Each candidate's search builds its own and redoes the per-hop fastest-time
searches for every hop (about 2 x stops per gap, so thousands per click on 50-64-stop lines). Same function, same inputs,
same numbers: a pure memo. Saves at most the whole auto-off click (0.02-0.22 s), so a few percent; it also makes S1's floors
nearly free. About +15 lines of plumbing; fold into S1's landing.

**Not exact, rejected or hers:**
- **Neighbour-only search, stored route kept outside**: no cheap proof the outside can't change (kinds 2-4 are exactly that),
  and nothing to gain on clean adds: every gap's own search together is the 0.02-0.22 s auto-off click.
- **Track-aware per-hop floors** for near gaps: a floor per hop takes the best platform at each neighbour, which is the
  coupling it can't see; with proposals allowed at 20 s a crossover it's barely above today's floor.
- **The marker as an "obvious" test with a fast path**: tier 1 looks at one direction (Dangjeong, Yongsan pass it), and even
  a correct test gives no answer by itself; S1 is the test, per gap, with the proof built in.
- **Hard cases (kinds 2-4)**: master's answer there is whatever finished inside 200,000 states, so anything that makes those
  searches smaller or reorders them changes answers, usually to better ones. Her call, with a Seoul and Asia pick diff.

## 3. The cap and the order

- A bounded search settles the same states as an unbounded one up to the moment it would find its answer (states at or over
  the bound are popped after the answer anyway), so it caps at the same point whenever its answer is under the bound.
- What changes answers is giving a search a bound it didn't have: in master, the first-tried gap (and every end gap) runs
  with none. If a shortcut prices an end gap first (Yongsan's 7,684 s), the capped obvious gap would then run under that
  bound, could finish, and could win: a different pick. Same for any change to the try order or to which gap sets `best`.
- Heap ties fall back to label index; a search that pushes fewer labels can order exact ties differently (break 7 of the
  first design). S1 and S2 run no search differently, so neither touches cap or tie order.
- E34 (a cut search skips its proposal) is untouched: S1 skips only searches that would lose either way.

## Odd things found
- `stop_tiers` tier 1 checks run 0 only (`stopped_at` over `d.path`), so a station the return run passes on a track with no
  platform shows "stays on route" (Dangjeong, Yongsan). A player sees an easy stop and gets a new end or a refusal.
- Dangjeong going after Seoul (trains double back about 25 km) looks wrong to a player even if it's the cheapest cycle. Worth
  her look: refuse, or say why.

## Recommended plan
1. S1 + S2, one landing (fix, about 60 min, Sonnet with this note: the Check harness proves exactness): end-gap floor check
   in `price_slots`, one `HopBounds` per click, open lines only; report test-only search counts on the four Seoul targets and
   the 15 clean adds above as percent of the click.
2. Ack for her: the one-direction "stays on route" marker and the Dangjeong placement (kind 2).
3. Hard cases stay with T-7103's next round; a budget-aware order or a better floor there changes picks, so it needs her yes.

VERDICT: exact shortcut exists for the common case (end gaps get the floor check the other gaps have), about 80% of an easy
click is that work; the hard Seoul clicks have no exact shortcut because the 200,000-state budget decides them.
