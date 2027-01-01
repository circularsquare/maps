# T-8571 plan: a ring whose feed stops one stop short is stored closed

**Settled (orchestrator, 2026-12-31; Anita doesn't want to be asked about real railway facts):** two lines round the same ring listed from two stops (Shanghai 4, Xi'an 8, Zhengzhou 5, Moscow 14) become one line in the same rebuild, if it stays small; otherwise its own task. A ring that runs one way in reality (Istanbul T3, Lisbon 12E) runs one way in the game. Melbourne's City Circle stays, at its real frequency. Not for 0.6: built and rebuilt together with T-8572.

Written 12-31 from master's code and the 63 new plans in `artifacts/trainworld/scratch/real63/out`. No track was built. The rule was run over all 63 at the network step only (stop lists), in
`artifacts/trainworld/scratch/plan-rings/` (`trial.py`, results `t63.txt`; the Yamanote `yam.py`). Paths start at `trainworld/`.

**Not for 0.6** (see "Bringing it to players"). **Differs from the task's text:** in four of the eight networks it also joins a ring's two directions, now two lines, or keeps them from splitting into two.

## Where the gap comes from
Two causes, both before any track is laid. T-8551's code then does the rest: it runs trains round every line whose first and last stop are one station.

1. **We cut the Yamanote ourselves.** `calib_tyo.py#paths` finds that the census line closes, then takes out its least used segment, "since the game's lines do not close". That reason is out of date. Of the 139
   census lines it happens to the Yamanote alone.
2. **OSM lists a ring's stops once each.** Madrid's ML4, and seven others below, have a route drawn as a closed loop, but the stop list doesn't name the first stop again at the end.

## Simplest model and invariant
**Invariant: a line whose own source track comes back to its start is stored with its first stop again at its end.** It is settled once, where the source is read, so every later step sees an ordinary ring.

The OSM rule in full: one of the route's drawings ends on the point it starts from (under 1 m, what `nearest_drawing` already calls closed), every stop of the line is within 300 m of that drawing (`realstops.ORDER_NEAR_M`), and
no stop of it was left out for lying outside the area.

**How it tells a ring from a horseshoe:** by the drawing, never by how near the ends are. A horseshoe's drawing has two ends. No named lines and no distance between stops.

Why nothing simpler works:
- *Ends within one stop's spacing.* Of the 52 lines I looked at as possible rings, 19 have ends nearer than their longest hop, and nine of those aren't in the table below: Brussels 2, the Delhi Pink Line and London's Southern loop among them.
- *OSM's `roundtrip` tag, or the same name in `from` and `to`.* Several shipped rings have neither (Kaohsiung C, Moscow 5, Zhengzhou 5). `from` = `to` is also on many Brussels trams, Berlin 93, Osaka's Hankai line and Nagoya's Aonami Line, which
  aren't rings. Each of the seven OSM lines below has one or the other, so the tags back the drawing up, but they are no rule.
- *The flag `route_line` gives in the extract.* It also says ring for drawings with ends up to 300 m apart and for loose guesses where the track has gaps, and using it means new extracts for every city.

## Every line it closes, of 2,249 in the 63
Lap is the drawn length. "Closing" is the missing stretch along the drawing. In each, every stop comes once in one lap and the closing stretch never runs back along the line's own track.

| Network | Line | Closing | Lap | A ring in the real world? |
|---|---|---|---|---|
| Tokyo | Yamanote | 1.4 km straight | 34 km | Yes. Hamamatsucho - Tamachi |
| Madrid | ML4 (Parla tram), two lines | 458 and 1,272 m | 7.9 km | Yes. Becomes one line, 5.0 + 4.5 -> 9.5 trains an hour asked |
| Wuhan | 12 | 734 m | 60.1 km | **Yes.** Press reports: first part 1 May 2026, the ring complete 29 October 2026, 37 stations, 59.9 km. Our list has those 37 |
| Singapore | Circle Line, the two loop patterns | 1,277 and 946 m | 36.6 km | Yes, since 12 July 2026, both ways round. Becomes one line, 3.75 + 4.0 -> 8.0. The third pattern, Dhoby Ghaut - Prince Edward Road, stays open, as in reality |
| Hiroshima | L (Hiroden loop), two lines | 466 and 219 m | 7.0 km | Yes by OSM (inner and outer loop, from and to the same stop). Not looked up elsewhere. Becomes one line, 9.5 |
| Istanbul | T3 Kadikoy - Moda | 188 m | 2.6 km | Yes. Real trams go one way round only; ours go both ways, today too |
| Lisbon | 12E | 410 m | 2.4 km | Yes by OSM (round trip, Martim Moniz to Martim Moniz), one way round only; ours both ways, today too. Not looked up elsewhere |
| Melbourne | CCL, City Circle | 1,315 m | 5.6 km | **Not sure it should run as much as it does.** The City Loop is a ring and OSM has the service from Flinders Street to Flinders Street. What I found describes it as a service for closures and late evenings, and ours asks 7.75 an hour. The shape is right; the trains are the doubt |

**Near misses that stay open, rightly as far as I know:** Brussels 2 (drawing ends 54 m apart; trains turn at Simonis and Elisabeth), Saint Petersburg T1 (out and back), Gurgaon's Rapid Metro (a loop at one end only), London's
Circle (a spiral), Southern London Bridge - Victoria, New York M, Beijing 13, Montreal 2, Barcelona L4, Toronto 1.
**Left open, not sure:** the Delhi Ring Railway and Buenos Aires's Constitucion - Temperley - Quilmes round trip are rings or round trips on paper, but neither drawing closes. Delhi's Pink Line has a 3.4 km gap in our data.

**Tried on cities not in the game too:** 18 of 19 more extracts close nothing. Bucharest's tram 1/10 closes, a real ring.
**Nothing else moves:** the other 49 OSM networks keep every line's stops, and so do the five read from timetables (London, New York, Paris, Toronto, Seoul) and Sendai, which this code doesn't touch.

## Changes
1. **`pipeline/realnet.py#load_osm`**, with a new helper `closes` beside it: once a relation's stop list is made, a line that meets the rule gets its first stop again at the end. It is first turned to start at the stop whose key sorts
   lowest, so both directions start at one stop and `build_lines` joins them as it does any line's two directions. Without this Wuhan 12 splits into two lines of 8.25 and 6.25 (seen in the first trial).
   The "closed" limit of 1 m becomes one constant, shared with `nearest_drawing`.
2. **`pipeline/calib_tyo.py#paths`**: a loop goes back to its first station. The cut, the least used segment and the `riders` argument go. It also goes through stations in sorted order: today a Python set decides, so about half of
   Tokyo's lines come out the other way round from one build to the next (same lines, same stops: checked), which muddies every comparison.
3. **`docs/architecture.md` "Real networks"**: one sentence with the invariant, beside the one on a ring's drawing.

Shipped rings keep their lists: a line that already ends where it starts is left alone.

## Readers
Of a line's `stops` with the first one repeated: all are T-8551's or older, and 30 shipped rings already go through them.
- `realnet.py#nearest_drawing` (1255; turns a closed drawing to the first stop), `#stops_along` (1210), `#build_lines` (702), `#cmd_geom` (1275)
- `realcorridors.py#build` (677-680: one node for both), `#station_places`, `#run_bounds`
- `realshared.py#track_model` (146-173: `rings`)
- `sim/src/bin/realsave.rs:580` `loop_kinds`
- `realcompare.py#places` and `#pairs`; `realconfig.py#line_key`

`paths` is called only at `calib_tyo.py:238`. Of `shapes` from the extract: `realnet.py:1288` and `realside.py:71`, both unchanged.
No row in `realnet_ends.json` or `realauto_keep/` names one of these lines.

## Deletes
- `calib_tyo.py#paths`: the cut at the least used segment, `use`, and the `riders` argument with its one caller.

## Track rules, goals, edit time, derived state
0 rule rows added or removed. No refusal added. No edit or preview code. Derived state: none.
Stops and waypoints: real networks have no waypoints, so nothing to match.

## What the player will see
In a new game from one of these eight networks, trains on the line run all the way round, and the gap has track. The Terminals at its two ends go if no other line ends there. Madrid's ML4, Hiroshima's L and Singapore's Circle Line
loop are one line each, where they were two. Games already started keep what they have. No new text.
Changelog, when the networks ship: "the Yamanote Line, Madrid's ML4, Wuhan's Line 12 and five other ring lines in real networks run all the way around".

## Not asked for
- Shanghai 4, Xi'an 8, Zhengzhou 5 and Moscow 14 are each two lines round the same ring, listed from two different stops. Turning every ring to one starting stop would make each one line. Do it too, in a later rebuild?
- Istanbul's T3 and Lisbon's 12E run one way round in reality. Should a ring mapped in one direction only run one way in the game?
- Melbourne's City Circle: keep it at 7.75 trains an hour, or leave it out?

## Tests
- `pipeline/test_realauto_rates.py`, class `Rates`, using its own small extracts: a closed drawing with each stop listed once gives one line that ends where it starts, and so do two directions listed from different stops.
  It must also show that these stay open: a drawing whose ends are 50 m apart; a closed drawing with a stop far off it; one with a stop outside the area.
- Same file: `calib_tyo.paths` on a loop with a branch gives the loop closed and the branch as its own line.

Comments cite `docs/architecture.md`, "Real networks".

## Done when
- The tests pass: `venv/Scripts/python.exe -m unittest trainworld/pipeline/test_realauto_rates.py` and `.../test_real_tram.py`; `node trainworld/checks/gates.mjs --change fix`.
- The network step over the 63 closes exactly the lines in the table. **Stop and report** if it closes another or misses one.
- Tokyo, Madrid, Wuhan and Singapore are built in the task's scratch folder, each also with master's code in the same run. Every ring in the table has one station where it closes and no reversal there, no other line stops running, and there
  are no more full places than master's build has. This is the first time these lines are laid: the trial stopped at stop lists.

## Bringing it to players
- **Networks:** `tyo mad wuh sin hij ist lis mel`. Seconds for each on one core, from the 12-31 logs: 146, 29, 17, 11, 21, about 15 (guess), 19, 212. So about 5 minutes without Melbourne, 8 with it, plus the comparison.
- **Alone?** Yes in principle: each network is its own file, and Sendai was replaced alone on 12-31. It needs the same save level as the rest, and a new freeze, because the app is built from one.
- **Melbourne can't go alone.** Its shipped file is laid from its old plan, because a new plan loses trains until T-8572 is in. A ring needs a new plan. So it waits for T-8572.
- **The ship command may hold some:** Madrid, Hiroshima and Singapore each have one line fewer, and Singapore's new build was held once already. Each needs `--accept` with the reason.
- **When: the rebuild after 0.6, with T-8572.** 0.6's data (20261231-152131) is on hold until 0.6 is cut around midday on 1 January. Going sooner means code, a check, builds, a new freeze and the riders check again on eight cities, for eight
  lines. Don't squeeze it in.

## Production files
- `trainworld/pipeline/realnet.py#load_osm#nearest_drawing#closes` (`closes` is new)
- `trainworld/pipeline/calib_tyo.py#paths#cmd_trips`
- `trainworld/pipeline/test_realauto_rates.py`, new tests
- `trainworld/docs/architecture.md`

## Estimate
About 35 lines and two tests. 45-60 minutes with the four scratch builds. Similar: T-8552 (46 lines, same file), T-8551 (76 lines). Builder: Sonnet or Neon; the rule is settled and the expected list is above.

VERDICT: simplest
