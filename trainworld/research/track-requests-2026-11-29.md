# Track requests from players, 2026-11-29

Written by agent trackreq for the orchestrator, Anita and explain05. Research only: nothing filed, no code touched, no replies sent.
Anita's ask (11-29 21:44 UTC): make sure we are aware of every individual track request in the feedback backlog, and whether the 0.5 plan covers it. Her goal for 0.5's track rework: "support every situation that a person might want to run trains like." Her exclusion: the tidal triple track (middle track runs express one way in the morning and the other in the evening) does not need support.

## Totals

- **52 distinct requests** (rows below), made by 116 of the 464 feedback reports from 11-08 to 11-29 plus the people named in the Discord column (channels read 11-09 to 11-29). Counts are reporters, not messages. Discord counts were made by hand from reading, so treat them as close, not exact.
- By status: 8 covered by a stage of the 0.5 plan, 16 partly covered, 21 not covered, 6 already in the game, 1 out by her word.
- Starting point was notes/T-3444-design/research/players.md (about 60 reports in 28 groups, 11-21). Since then: 211 more feedback reports (11-21 to 11-29, 36 of them not yet sorted into board groups) and the Discord bug-reports, general, screenshots and suggestions channels. Every report in notes/board-reports.jsonl was read; the groups in notes/board-requests.json (g003, g009, g010 and so on) are the backbone of the feedback side.
- The tidal row is the only one out by her word. No report in the three sources asks for it. The plain three-track requests (1794605160, Discord Hiley and Tizzy) are their own row and are covered.

## Status words

- **COVERED**: a named stage or task in notes/T-4758.md "The order" delivers it in 0.5.
- **PARTLY**: the main case is covered, or it is in the game with a known gap; the gap is in the last column.
- **NOT COVERED**: no 0.5 stage does it. Some are filed for after 0.5 (P3 tasks): that still counts as not covered for 0.5.
- **IN GAME**: works today (live v0.4.7 or master); reports keep coming because it is hard to find or an old version was played.
- Feedback ids are the first 10 digits of the thread id; `python trainworld/tools/ops/feedback.py <id>` needs the full id from the inbox list.


## 1. Track counts, directions and stations on several tracks

| # | Layout the player wants | Feedback | Discord | Status | What the plan does |
|---|---|---|---|---|---|
| 1 | **Direction-paired four track (AA/BB).** Four tracks side by side running A A B B: both tracks of one direction together, so locals and expresses change across one platform. Includes choosing NNSS or NSNS on four tracks, and a double joining the outer pair. | 8 (11-12 to 11-28) (1794485386, 1794589078, 1794711765, 1794752820, 1794852386, 1795314474, 1795370323, 1795868869) | 3 people, 11-19 to 11-22 (a suggestions post "Change how quad track segments work", 4 replies; ttcm in general) | COVERED | Stage E T-4775 (directions from what connects), F T-4776 (4 button as one piece), G T-4674 (double into any two tracks), T-3969 (flying split). Open: choice 16 (outer double drawn first; a By direction picker on the 4 button, T-4795, waits for her) |
| 2 | **One station across all four tracks in one click.** A four-track main line with one station box over all four tracks, not two stations side by side (players report only two fit before an error). | 2 (11-11 to 11-22) (1795314474, 1794397577) | 4 people, 11-22 to 11-29 (ttcm, Nov, kinkajou2590, dart157) | COVERED | T-4770 (stage 1), T-4774 (stage C track count), T-4776. Old saves keep two-pair quads, so one station per pair there |
| 3 | **Lines use every track after upgrading to four.** A double upgraded to four tracks: the line (and its money figure) should run over all four, not stay on one pair. | 3 (11-10 to 11-14) (1794302077, 1794672888, 1794397577) | 0 found | COVERED | T-3970 (one line over several tracks, replaces the hidden twin) and T-3335 (panel reads the whole line); live today: the hidden twin line, T-3333 |
| 4 | **Three tracks.** Three tracks side by side, the middle one running both ways (an express or reversible-free middle track), with stations on all three. | 1 (11-13) (1794605160) | 3 people, 11-20 to 11-22 (Hiley asks how; Tizzy writes it "Aa/bB"; Morpion lists 3-track levels) | COVERED | Add a track to any count up to 16 (master, T-4085); station count 3 (stage C); middle track both ways falls out of stage E. Drawing 3 in one stroke is T-3968, after 0.5 |
| 5 | **Tidal middle track (one way in the morning, the other in the evening).** Three tracks where the middle one flips direction by time of day. | 0 | 0 found | OUT BY HER WORD | Her 11-29: we don't necessarily have to support it (too NYC-specific). No report in the inbox or Discord asks for it; the three-track requests want a plain three-track. |
| 6 | **Six or eight tracks.** Six or eight parallel tracks through a major station or heavy urban section. | 0 | 4 people, 11-15 to 11-16 (Sextuple and Octuple tracks post, 9 messages; "Stations should have more tracks") | PARTLY | Add a track up to 16 and the station count up to 16 are in 0.5 (T-4085, stage C). Drawing 6 or 8 in one stroke is T-3968 (P3, after 0.5) |
| 7 | **One-direction stops and platforms on single track or one track of a bundle.** A station on one track only: a stop that one direction serves, split double into two singles with a one-way station on each, a single-direction platform on single track, a tram stop placed beyond the junction on one track of a double. | 6 (11-14 to 11-27) (1794643954, 1794894256, 1794752820, 1794770049, 1795803828, 1794736223) | 6 people, 11-13 to 11-27 (NewModelArmy x3 on trams, Demi, _zM, Marcasia split platforms per level, aevrin) | COVERED | T-4770 and T-4772 (stages 1 and 2b: a station of one-way tracks is served once, platforms read each track's way), T-4817 (shift-click one-way stop, building), T-4748 landed. T-4715 (tram stop past a junction) is P3 after 2b |
| 8 | **Terminate at either side of a one-way platform.** A line ending at a one-way platform should turn back whichever side the train arrives on. | 1 (11-26) (1795725106) | 1 person, 11-26 (EagleLord) | PARTLY | Stage 2b rewrites turns at termini (one pick at a buffer-stop terminal) and T-4798 adds turnback crossovers; neither names this case, so it needs a test |
| 9 | **One-way single track capped at 12 trains an hour.** A single track used one way only should carry metro-level frequency to feed a cross-platform station. | 2 (11-14 to 11-15) (1794643454, 1794736223) | 0 found | PARTLY | Her 11-15 reply: "that shouldn't be happening", asked if every segment was one-way; the player then could not place one-way stations. Probably the one-way station problem that T-4770, T-4772 and T-4817 fix; not tested as a cap case |
| 10 | **Two-way single track capacity feels half of real.** Single track with short sections (Lausanne M1/M2, branch lines) should allow 7.5 or 2 minute headways. | 0 | 2 people, 11-28 (Max Xiong, Asher) | IN GAME | Her 11-28 reply: deliberate, room to raise if asked; T-4662 already cut the margin to 120 s. No open task |
| 11 | **Running side per mode or per line.** Trains right-hand while buses and trams run left (Indonesia); metro right-hand and national rail left-hand in one game; Australian up and down tracks. | 3 (11-18 to 11-26) (1794971847, 1795575920, 1795682758) | 0 found | NOT COVERED | One side per game is in (T-3297, also covers trams and buses, her 11-12 call; 1794475501 asked for exactly that). Per mode or per line has no task |

## 2. Joins, junctions and crossings

| # | Layout the player wants | Feedback | Discord | Status | What the plan does |
|---|---|---|---|---|---|
| 12 | **Single and double joins.** A double that parts into two singles for a stretch and rejoins; two singles into one double; a single branching straight off a double; extending a single from one track of a double. | 7 (11-12 to 11-24) (1794469823, 1794498471, 1794536610, 1794547102, 1794816701, 1795532704, 1795063545) | 6 people, 11-11 to 11-27 (Kaito_Kiddo, NewModelArmy, cookie, Xaghoja, Rongrong_Neu x3) | PARTLY | T-4674 (stage G: a double into any two tracks, parting into singles) covers the main case. Outside 0.5: T-3353 (second single from a double refused, P3), T-4727 (single can't branch straight off a double, P3). Trains stopping near a single/double merge (1795532704) has no task |
| 13 | **Join track to the front of a station.** Track joining a station box at its end, not its side (Hiroshima station). | 1 (11-16) (1794811284) | 0 found | NOT COVERED | Group g073 open, no task |
| 14 | **Switchback station.** A station where trains enter, reverse and leave on a branch; an X of track is read as a Y and refused. | 1 (11-24) (1795489167) | 0 found | NOT COVERED | No task; T-4798 lays turnback crossovers but does not name this |
| 15 | **Crossovers between tracks.** A train changes track mid-run at a crossover, a turnaround uses a built crossover, scissors at a four-track end. | 0 | 3 people, 11-16 to 11-22 (cookie, phoebe, ttcm) | COVERED | T-3974 (crossover = single drawn between tracks), T-4798 (turnback crossovers with the stop edit), T-3975 (Build crossovers offer), T-4793 (long-way offer) |
| 16 | **Junction near capacity is penalised too much.** At 24 of a junction's 25 trains an hour delays should be small. | 1 (11-28) (1795866999) | 0 found | PARTLY | T-4794 puts trains per hour in the junction hover; the delay curve itself is not on any task |
| 17 | **Flat tram crossings and rail at road height.** Several tram lines crossing each other at street level (Hiroden diamonds); rail or tram on a road bridge at 0 m. | 2 (11-18) (1794988241, 1794988701) | 0 found | NOT COVERED | g089 (tram diamonds) has no task. Street tram track already crosses water at ground level (T-3003 done, T-3106); off-street tram and rail still ramp onto a bridge, which is what 1794988701 asks to change |
| 18 | **Tracks one level apart cannot cross.** Crossing at another height refused although tracks differ by one level; the crossing button does nothing. | 2 (11-26 to 11-27) (1795716802, 1795755139) | 1 person, 11-22 (myworld3 "why can't ramps go under") | NOT COVERED | No task; may be the ramp room rule (160 m per level, T-4379 reworded the refusal) or a bug |
| 19 | **Road over or under a rail level crossing.** Replace a level crossing with an overpass or underpass for the road. | 1 (11-28) (1795868869) | 0 found | NOT COVERED | No task |
| 20 | **Signals, signalling upgrades, signal stations.** Buy capacity with signalling (30 trains an hour with merges); a signal station where trains wait or pass and nobody boards. | 2 (11-14 to 11-28) (1795847053, 1794642959) | 0 found | NOT COVERED | No signals by design (research/track-systems-comparison.md); nothing filed. A no-boarding passing stop is nearest T-4333 (board-only or disembark-only stops, P3) |

## 3. Passing and overtaking

| # | Layout the player wants | Feedback | Discord | Status | What the plan does |
|---|---|---|---|---|---|
| 21 | **Station layouts for passing.** (a) Four tracks, two platforms, so locals wait on the outer tracks at a major stop. (b) Six tracks, three platforms. (c) Single-track station with two platforms and three tracks, crossing and letting a limited express through. | 5 (11-11 to 11-27) (1795013423, 1795501678, 1795576042, 1795789663, 1794397577) | 4 people, 11-10 to 11-25 (Jay, Bulest, dart157, arcades) | COVERED | T-3972 (passing tracks are real track, one track each way outside with a platform), T-4796 (button at any station, 4 becomes 6), stage C counts. (c) is not named; it needs Add a track plus a count of 3 at a single-track station (T-3971 real loops) |
| 22 | **Overtaking works as drawn.** The local leaves first or pushes the express aside; the express waits for the local ahead at a station it passes; up trains not passed while down trains are; no passing in rush hour; a passing track gone unused. | 7 (11-12 to 11-27) (1794480997, 1794589078, 1794707957, 1795345600, 1795769075, 1795654684, 1795579367) | 5 people, 11-15 to 11-25 (Fニキ x2, dart157, Zui, arcades) | PARTLY | T-3971 and T-3972 rebuild overtakes on real tracks (T-2231 times must hold). Nothing replays these seven reports; T-2240 (express still queues on an overtake pair, P3) is open. g021 merged into T-3346 |
| 23 | **Trains pick whichever track is free.** A train enters a free siding when the platform is busy; the game directs a train to siding, main line or any free track at each station. | 2 (11-25 to 11-29) (1795619113, 1795948767) | 0 found | NOT COVERED | Differs on purpose: a line keeps its platform, no free-platform choice (research/track-systems-comparison.md) |
| 24 | **Say per line or per station which track is used.** Keep expresses on the through tracks and locals on the sidings; mark stations where passing is always required. | 2 (11-23 to 11-29) (1795403336, 1795948767) | 0 found | PARTLY | T-3973 (track purpose: Any line or Only for chosen lines) does it per line; per-station forced passing has no task |

## 4. Platforms and stations

| # | Layout the player wants | Feedback | Discord | Status | What the plan does |
|---|---|---|---|---|---|
| 25 | **Island platforms, platform types, per-platform direction.** Two island platforms across four tracks; an island that spreads the tracks; Spanish solution (doors both sides); a direction set per platform. | 3 (11-22 to 11-23) (1795356382, 1795358726, 1795467254) | 4 people, 11-15 to 11-20 (nj_yzf, Tizzy, Zui, TheRedhead43) | PARTLY | In game: Side, Island and Single templates (T-3963). Per-platform direction follows the track's way (stage E). Spread islands T-3976, Spanish-solution sides T-3977, tapering T-3979: all P3, after 0.5 |
| 26 | **Choose which tracks or platform a line stops at.** Stop on the middle pair or the outer pair of a four-track station; a line per platform. | 1 (11-29) (1795948767) | 3 people, 11-15 to 11-19 (dart157, Zui, ttcm "dim routes when selecting a platform") | COVERED | Stages 2b and 3 (T-4772, T-4773: routing aims at platforms, one Pick platforms button per platform) |
| 27 | **Station complex edits.** Detach a station from a complex; same-name adjacent stations count as one in operations; stations in a complex keep different names. | 5 (11-19 to 11-27) (1795285403, 1795744410, 1795477868, 1795061964, 1795130903) | 0 found | PARTLY | In game: names bound to the complex by choice (T-3759). Detach and counting same-name neighbours as one have no task |
| 28 | **Station circle size and shape.** Change the circle's size and shape. | 1 (11-18) (1795024290) | 0 found | PARTLY | Size slider is in (T-1565); shape is not |
| 29 | **Station buildings less rigid.** Free-shaped station buildings; a toggle for snapping to existing structures. | 1 (11-25) (1795586418) | 1 person, 11-20 to 11-27 (qqqq, 3 messages) | NOT COVERED | No task |
| 30 | **Place stations before track.** Put stations down first, then route the track between them. | 1 (11-19) (1795110885) | 1 person, 11-21 (qqqq: drag a station anywhere to see demand) | NOT COVERED | g123 open, no task |
| 31 | **Platform lengthening and long platforms.** Lengthen over the old track or the free direction; more than 4 cars on high speed. | 3 (11-10 to 11-12) (1794339611, 1794342410, 1794496962) | 0 found | IN GAME | Fixed (T-3286, T-3078) |
| 32 | **Trains longer than the shortest station.** Run a 10-car train on a line where one station fits 8 (sandbox). | 0 | 1 person, 11-19 (佐々木マコ) | NOT COVERED | No task |
| 33 | **Station upgrades in bulk, staffing.** Several waiting rooms at once; extend several stations' platforms in one payment; staff or no staff and a station master. | 2 (11-19 to 11-25) (1795058941, 1795579793) | 1 person, 11-29 (kinkajou2590) | PARTLY | Expand all platforms on a line is in (T-751); the rest has no task |
| 34 | **Depots, yards and layup tracks.** A yard beside a terminus or on the line where trains are stored overnight; depot capacity limits fleet size; trains stored on the express tracks at night. | 3 (11-11 to 11-24) (1795138031, 1795486820, 1794405502) | 3 people, 11-24 to 11-26 (Yard/Depot/Layup post; breadjamin, Tizzy, Alisa) | NOT COVERED | No task; yards and freight are marked out of scope in research/track-systems-comparison.md |
| 35 | **Board-only and disembark-only stops.** Stops on an intercity line that only let people board or only let them leave. | 0 | 5 people, 11-21 (alfie, Yazawa Ranko, Max Xiong; 14 messages) | NOT COVERED | T-4333 (P3); needs her design call, her 11-21 answer was "doable" |

## 5. How lines and trains use the track

| # | Layout the player wants | Feedback | Discord | Status | What the plan does |
|---|---|---|---|---|---|
| 36 | **Loops and circle lines.** A circle line that runs round one way; clockwise and anticlockwise services; a balloon or lollipop; a figure-6 line; a loop made of one-way singles; trains reverse at a loop's terminus instead of looping. | 11 (11-12 to 11-26) (1794467174, 1794776461, 1795362571, 1795448206, 1795595506, 1795701887, 1795121327, 1795314340, 1795443663, 1795507461, 1795063545) | 8 people, 11-20 to 11-29 (Kathens, aevrin, Yazawa Ranko, Edison, El Porche, kinkajou2590, pissbomb, Windowsy) | IN GAME | Right-click closes a loop (T-3840, T-4374); balloon loops are in the docs. T-4810 (trains vanish at a loop terminal) is being fixed. The lollipop and figure-6 cases are unconfirmed; none is part of the track rework |
| 37 | **Terminal turnback on a tail track.** Trains pull out of the platform onto a pocket or storage track beyond the terminus, idle there, and come back; custom turn and dwell time; short turns on pocket tracks. | 2 (11-10 to 11-14) (1794284281, 1794642959) | 5 people, 11-16 to 11-19 (Noyaxae, Tizzy, 佐々木マコ, dart157, cookie; 14 messages) | PARTLY | T-4798 lays a turnback crossover with the stop edit and T-3971 makes loops real track, so a tail track can be drawn; no "designated turnback section" and no custom turn time |
| 38 | **Y line with branch terminals.** One route splitting at a T-junction into two terminals, trains turning back at each. | 2 (11-14 to 11-15) (1794721573, 1794631270) | 0 found | PARTLY | Needs T-4798 turnback crossovers; the line-shape side is under the next row |
| 39 | **One line with branches; interlining.** A single line with several routes, drawn as one coloured stroke on shared track (London District, Metropolitan); a route that starts as one and becomes another. | 4 (11-14 to 11-29) (1795640164, 1795640739, 1795936417, 1794631270) | 3 people, 11-22 to 11-29 (phoebe, TheRedhead43, cca: today they use separate lines in a group) | NOT COVERED | No task; g187 open. Lines sharing track and end stations already work in game |
| 40 | **Through running across lines, operators and modes.** Several lines continuing onto each other's track; gauge and power differences; trams running onto rail at train speed (tram-train capped at 70 km/h today). | 3 (11-15 to 11-20) (1794751467, 1794742336, 1795194316) | 2 people, 11-26 to 11-28 (rayan54 tram-trains, IYONOTAMI) | PARTLY | Lines can share track in game; gauge, power and tram-train speed are not modelled; no task |
| 41 | **Split and join trains at a station.** A train divides at a stop into two destinations, or two join into one (TGV, Shinkansen, JR West). | 1 (11-21) (1795245615) | 4 people, 11-16 (Muffin, Coyote_Country, lekker puh, A****) | NOT COVERED | g132 open, no task |
| 42 | **Stop twice at one station, exact stop order.** A line calling at the same station twice; stops entered in running order with waypoints. | 0 | 2 people, 11-20 (佐々木マコ, Morpion) | NOT COVERED | T-3980 and T-3981 (P3), T-2920 (P4, stop twice in one complex): all after 0.5 |

## 6. Building and editing track

| # | Layout the player wants | Feedback | Discord | Status | What the plan does |
|---|---|---|---|---|---|
| 43 | **Edit, move or reshape built track and stations.** Add vertices after drawing; move a built track or station; smooth a curve without deleting and reconnecting stops. | 4 (11-08 to 11-15) (1794157966, 1794158060, 1794274226, 1794782422) | 1 person, 11-19 to 11-21 (Lenskha, 2 messages) | PARTLY | In game: edit blueprints, delete, pick track under a station (T-3629), rebuild a level or count. Moving built track has no task |
| 44 | **Select, delete or build many at once.** Delete several stations, lines and tracks; select a range or area of track; build only part of a plan. | 5 (11-11 to 11-29) (1795235556, 1795502601, 1795971835, 1795157714, 1794393599) | 0 found | IN GAME | Select tool with Delete (T-3638) removes a set of track; T-3026 hint exists. Players keep asking, so it is hard to find. Deleting lines or stations in one go is not confirmed |
| 45 | **Upgrade single to double and back.** Turn built single track into double without rebuilding, trams too. | 4 (11-12 to 11-17) (1794494649, 1794586572, 1794617845, 1794923198) | 1 person, 11-16 (Coyote_Country, speed up or down) | IN GAME | Select the track, pick the one-line or two-line icon, Rebuild (T-3321, wiki levels-and-tunnels) |
| 46 | **More levels, shorter ramps.** More levels above and below ground (-4, a Union Jack hub at Chongqing), a ramp that spans several segments, half levels, tunnels deeper than 5. | 4 (11-13 to 11-28) (1794709978, 1794538106, 1795868869, 1795747855) | 5 people, 11-28 (Another track level or two, 6 messages; Max Xiong, 佐々木マコ on ramps) | PARTLY | "Any level" (-30 to +30) is in master (T-4711). Tram ramps are already 100 m a level against 160 m for rail (T-3027, T-3002). Shorter rail ramps, ramps spanning segments, half levels: T-4754 (P3, 0.2 level steps) at most. View by height has no task |
| 47 | **Tunnel depth ignores the terrain.** A mountain tunnel should hold a set altitude, not a fixed depth under the surface (rollercoaster). | 1 (11-24) (1795489167) | 0 found | NOT COVERED | No task |
| 48 | **Curve radius, speed and slope limits.** Allow a 27 m curve; target speeds above 320; a maximum gradient; cost by speed; steeper rubber-tyred metro. | 5 (11-10 to 11-21) (1794335553, 1794302659, 1794478439, 1794467134, 1795220116) | 6 people, 11-15 to 11-25 (slope mechanics, Higher target max speed, Construction costs by speed, rubber-tyred) | NOT COVERED | No task (g023 open). Changes what players can build, so it waits for her word |
| 49 | **Space between parallel tracks.** Set the distance of "create parallel track" (as close as quad, or wider); a double with tracks farther apart. | 0 | 2 people, 11-20 to 11-28 (TheRedhead43, nj_yzf) | NOT COVERED | Stage F fixes spacing (12 m, 16 m, 20 m); no adjustable setting |
| 50 | **Snap to abandoned or unfinished track.** Show abandoned lines, snap to disused rights of way and to lines under construction. | 3 (11-15 to 11-22) (1794769140, 1795174139, 1795389654) | 3 people, 11-20 to 11-24 (Kathens, weik!, Max Xiong) | NOT COVERED | g068 open, no task |
| 51 | **Copy and paste track or lines between saves.** Copy track, lines or a whole layout from one save into another. | 1 (11-28) (1795841062) | 3 people, 11-22 to 11-27 (phoebe, weik!, HeheBoi420) | NOT COVERED | T-3982 is station layouts only |
| 52 | **Hide built track or levels.** Hide the built railway or one level to draw on top of it. | 1 (11-26) (1795689075) | 1 person, 11-27 (Marcasia; Anita answered) | IN GAME | Track levels in Settings and the eye in the lines list (T-4400, T-4406) |

## Not covered by 0.5, most asked first

Count is feedback reporters plus Discord people. Tasks named are filed but outside 0.5 or not filed at all.

1. **Curve radius, speed and slope limits** (row 48, 11). No task (g023 open). Changes what players can build, so it waits for her word
2. **One line with branches; interlining** (row 39, 7). No task; g187 open. Lines sharing track and end stations already work in game
3. **Depots, yards and layup tracks** (row 34, 6). No task; yards and freight are marked out of scope in research/track-systems-comparison.md
4. **Snap to abandoned or unfinished track** (row 50, 6). g068 open, no task
5. **Board-only and disembark-only stops** (row 35, 5). T-4333 (P3); needs her design call, her 11-21 answer was "doable"
6. **Split and join trains at a station** (row 41, 5). g132 open, no task
7. **Copy and paste track or lines between saves** (row 51, 4). T-3982 is station layouts only
8. **Running side per mode or per line** (row 11, 3). One side per game is in (T-3297, also covers trams and buses, her 11-12 call; 1794475501 asked for exactly that). Per mode or per line has no task
9. **Tracks one level apart cannot cross** (row 18, 3). No task; may be the ramp room rule (160 m per level, T-4379 reworded the refusal) or a bug
10. **Flat tram crossings and rail at road height** (row 17, 2). g089 (tram diamonds) has no task. Street tram track already crosses water at ground level (T-3003 done, T-3106); off-street tram and rail still ramp onto a bridge, which is what 1794988701 asks to change
11. **Signals, signalling upgrades, signal stations** (row 20, 2). No signals by design (research/track-systems-comparison.md); nothing filed. A no-boarding passing stop is nearest T-4333 (board-only or disembark-only stops, P3)
12. **Trains pick whichever track is free** (row 23, 2). Differs on purpose: a line keeps its platform, no free-platform choice (research/track-systems-comparison.md)
13. **Station buildings less rigid** (row 29, 2). No task
14. **Place stations before track** (row 30, 2). g123 open, no task
15. **Stop twice at one station, exact stop order** (row 42, 2). T-3980 and T-3981 (P3), T-2920 (P4, stop twice in one complex): all after 0.5
16. **Space between parallel tracks** (row 49, 2). Stage F fixes spacing (12 m, 16 m, 20 m); no adjustable setting
17. **Join track to the front of a station** (row 13, 1). Group g073 open, no task
18. **Switchback station** (row 14, 1). No task; T-4798 lays turnback crossovers but does not name this
19. **Road over or under a rail level crossing** (row 19, 1). No task
20. **Trains longer than the shortest station** (row 32, 1). No task
21. **Tunnel depth ignores the terrain** (row 47, 1). No task

## Partly covered: what is left over, most asked first

1. **Single and double joins** (row 12, 13). T-4674 (stage G: a double into any two tracks, parting into singles) covers the main case. Outside 0.5: T-3353 (second single from a double refused, P3), T-4727 (single can't branch straight off a double, P3). Trains stopping near a single/double merge (1795532704) has no task
2. **Overtaking works as drawn** (row 22, 12). T-3971 and T-3972 rebuild overtakes on real tracks (T-2231 times must hold). Nothing replays these seven reports; T-2240 (express still queues on an overtake pair, P3) is open. g021 merged into T-3346
3. **More levels, shorter ramps** (row 46, 9). "Any level" (-30 to +30) is in master (T-4711). Tram ramps are already 100 m a level against 160 m for rail (T-3027, T-3002). Shorter rail ramps, ramps spanning segments, half levels: T-4754 (P3, 0.2 level steps) at most. View by height has no task
4. **Island platforms, platform types, per-platform direction** (row 25, 7). In game: Side, Island and Single templates (T-3963). Per-platform direction follows the track's way (stage E). Spread islands T-3976, Spanish-solution sides T-3977, tapering T-3979: all P3, after 0.5
5. **Terminal turnback on a tail track** (row 37, 7). T-4798 lays a turnback crossover with the stop edit and T-3971 makes loops real track, so a tail track can be drawn; no "designated turnback section" and no custom turn time
6. **Station complex edits** (row 27, 5). In game: names bound to the complex by choice (T-3759). Detach and counting same-name neighbours as one have no task
7. **Through running across lines, operators and modes** (row 40, 5). Lines can share track in game; gauge, power and tram-train speed are not modelled; no task
8. **Edit, move or reshape built track and stations** (row 43, 5). In game: edit blueprints, delete, pick track under a station (T-3629), rebuild a level or count. Moving built track has no task
9. **Six or eight tracks** (row 6, 4). Add a track up to 16 and the station count up to 16 are in 0.5 (T-4085, stage C). Drawing 6 or 8 in one stroke is T-3968 (P3, after 0.5)
10. **Station upgrades in bulk, staffing** (row 33, 3). Expand all platforms on a line is in (T-751); the rest has no task
11. **Terminate at either side of a one-way platform** (row 8, 2). Stage 2b rewrites turns at termini (one pick at a buffer-stop terminal) and T-4798 adds turnback crossovers; neither names this case, so it needs a test
12. **One-way single track capped at 12 trains an hour** (row 9, 2). Her 11-15 reply: "that shouldn't be happening", asked if every segment was one-way; the player then could not place one-way stations. Probably the one-way station problem that T-4770, T-4772 and T-4817 fix; not tested as a cap case
13. **Say per line or per station which track is used** (row 24, 2). T-3973 (track purpose: Any line or Only for chosen lines) does it per line; per-station forced passing has no task
14. **Y line with branch terminals** (row 38, 2). Needs T-4798 turnback crossovers; the line-shape side is under the next row
15. **Junction near capacity is penalised too much** (row 16, 1). T-4794 puts trains per hour in the junction hover; the delay curve itself is not on any task
16. **Station circle size and shape** (row 28, 1). Size slider is in (T-1565); shape is not

## Seen and left out (not track, station or platform requests)

Counted from the feedback reports by keyword, so rough: timetables, service patterns and weekday or weekend schedules about 38; demand, intercity trips and ridership about 58; fares 12; other modes (monorail, cable car, BRT, bus types, ferries, trams as a mode, aviation) about 70; freight 3 (plus 2 Discord threads); loading, memory and crash reports about 39; real-network and zone data errors and map-display bugs the rest. Their groups are in notes/board-requests.json. Two of the left-out kinds touch track and are worth a look by whoever owns them: separate track kinds for metro and conventional rail (g008, T-4335 and T-2201 are filed) and per-station dwell and turn times (g159).

## Limits of this sweep

- The feedback side holds the first message of each thread plus the player's later messages (board-reports.jsonl); Anita's replies were not read except where a row says so (1794643454, 1794811284, 1795725106 fetched; Discord replies are in the channel text). Long reports were read in full for track words.
- Bug reports about track behaviour (trains stuck at a single/double merge, trains drawn off the track, one-way tram ghost stations) are in the rows only where the same layout is also asked for; the rest belong to the bug lists (T-4810, T-4817, T-4748).
- The plan column reads notes/T-4758.md and TASKS.md as of 11-29 21:50 UTC; stages 1, 2a and C were being built, T-4817 and T-4810 taken.
