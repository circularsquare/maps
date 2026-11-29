# Track systems: other games compared with ours

The second half of Anita's 11-29 question ("have another agent look at what other games do versus what we are doing /
planning"). It compares trainworld/research/track-systems-survey.md, with the earlier track-drawing-study.md,
rail-game-study.md and notes/T-3444-design/research/games.md, against master on 11-29 (docs/track-and-service.md 6.1
and 6.2, which win where SPEC.md 6 lags), 0.5 (notes/T-4758.md, T-4770 to T-4776) and the open track tasks. Written
2026-11-29 by agent compare; research only, no code read beyond the docs, nothing filed in TASKS.md.

## For Anita

**Where we already match the deep games.**
- Every track is its own single track with its own direction, as in NIMBY Rails, but a double or a 16-track run is
  still drawn and saved as one piece. Laying parallel track is what NIMBY's developer and Transport Fever 2 players
  complain about most; for us it is one stroke, or Add a track.
- A station is a set of platforms whose count and length are its capacity, as in every game surveyed. A station on
  open ground brings its own track, as Cities: Skylines II's do.
- One-way track, AA BB and AB AB four-track and stations on any number of tracks (0.5) cover NIMBY's four-track guide.
- Capacity is trains an hour per track, platform, turn and junction: the arithmetic NIMBY's guide teaches.

**Where we differ on purpose, and whether it still holds.**
- No signals. Holds: signals and deadlocks are the top complaint in OpenTTD, Simutrans, Factorio and Workers &
  Resources. A flat junction costs waiting time instead.
- A line keeps its platform each way instead of trains taking a free one. Holds: the Transport Fever 2 and Railway
  Empire complaints are about assigning platforms by hand and trains queueing; ours are picked for you and nothing jams.
- Terminal and passing tracks are station upgrades, not track you lay. Holds: it is Mini Metro's "capacity is a number
  on the station".
- No automatic crossovers. Half holds: it avoids surprises, but NIMBY lays scissors at station ends and Subway Builder
  places crossovers itself. Our answer (turnback crossovers with the stop, the Build crossovers offer) is planned, but
  queued behind the passing-track stages.
- Directions worked out from what connects (0.5). None of the surveyed games does this. Holds only if each track's direction shows: in
  Simutrans a wrong-way signal kills a route and is found only by looking.

**What they support that we don't.**
- Signals, path reservation, trains picking a free platform, train limits: few of ours would miss them; among our
  60 or so track reports the one "signal station" is a stop with no boarding.
- A crossover piece: players would miss it. In 0.5 a line changes tracks mid-run only over a single track drawn by hand.
- Bezier track and fractional levels are filed (T-3692, T-4754); freight and yards are out of scope.

**Ideas worth taking.**
1. Show each track's direction where it isn't the usual one, the hover saying what set it. 1-3 h, before 0.5.
2. Crossovers sooner: the design docs show crossovers as single track and the offer needing nothing from the passing
   stages (the orchestrator to confirm). 8-12 h, right after 0.5.
3. Say when a line takes a long way round. I found no notice in the docs or the game's strings when a line takes a
   longer way because no crossover joins two tracks; the offer could fire then too. 1-2 h on top of 2.
4. Trains an hour in the flat junction and full-track hovers, as the reversal icon has. 2-4 h, after 0.5.
5. If the Side by side and By direction picker comes with the 4-track button, its hovers say what each is for. Under
   1 h; otherwise on a wiki page after 0.5.

**What to avoid.**
- Signals in any form, "choose" signals too: Simutrans trains go "across the map and back" for a free platform.
- Tracks drawn as children of other tracks (NIMBY): keep a bundle one piece.
- Hiding usable platforms when picking stops, as NIMBY's line editor did: show every one.
- Station layouts that are hard to change once built round (Simutrans, Cities: Skylines II).
- An advanced mode: show depth only where it exists, as the station track count does.

## Detail

### Sources and how sure

The survey's tags carry through: most game facts are [SEARCH] (a search summary) or [PLAYER] (one or a few players),
fewer [PAGE] (a page fetched and summarised); nothing here rests on its "not found" list. Subway Builder, platform
choice and Railway Empire's platform complaints come from notes/T-3444-design/research/games.md (11-21, mostly search
summaries, dated 11-27, which wrote game names as descriptions: "the subway-building game" is Subway Builder, "the 3D transport
game" Transport Fever, "the rail tycoon games" Railway Empire). Our own players' reports: research/players.md in the
same folder (about 60 track reports in 28 groups, 11-21).

One conflict: the survey found no game that builds AA BB or AB AB quad track for you; games.md has Subway Builder's
"quad-express" station layouts (v1.4.0) and the Cities: Skylines Metro Overhaul mod's 4-track express and dual-island
stations. Both are station pieces, not drawn four-track runs, so the two agree: four-track stations come ready made in
two games, four-track running line found in none.

### The matrix

| What | Other games | Master, 11-29 | 0.5 | Later |
|---|---|---|---|---|
| Track shape | Tile grid (OpenTTD, Factorio's arcs on a grid); control points and splines (NIMBY 1.9); free-drawn (TF2, CS) | Straights and circular arcs at clicked corners, two clicks a segment, curves laid for a target speed | same | Bezier as a setting (T-3692) |
| Parallel track | NIMBY: child tracks offset from a parent, "the usability of laying parallel track" its known cost; TF2 snaps a second track beside; Parallel Tool is a mod | One stroke draws single, double or 4 tracks; Add a track up to 16; drawing beside track at 12 m | 4-track button as one piece (T-4776) | any count in one stroke (T-3968) |
| Direction | Two-way until signals say otherwise (OpenTTD, Simutrans, NIMBY, RE2, TF2); one-way track type (CS1, CS2) | Double runs by the running side; single two-way unless set or decided by its joins; one track of a double can be reversed | 3+ track bundles take ways from what connects in (T-4775) | |
| Signals | Block, path, chain, choose, pre-signals; the hardest part of every deep game | None (SPEC 2.1): trains never block, capacity is worked out from timetables | same | |
| Capacity | NIMBY's guide: occupancy time (12/h at 5 min; mixed speeds 12 to 6); network models: node plus per-platform hybrid | Occupancy per track section, platform, turn place, junction move, flat crossing; queueing delay; over-capacity trains wait at line ends | same | |
| Station | Platforms joined by touching (NIMBY, Simutrans); modular modules up to 25 wide (TF2); prefabs with upgrades (CS2) | Platforms on a piece's tracks, any count since T-4517; templates Side, Island, Single; joined by overlap or Join to station; on open ground with its own track | track count stepper (T-4774); any mix of directions (T-4770) | islands that spread the tracks (T-3976), tapers (T-3979), copied layouts (T-3982) |
| Platform choice | Fixed per line (TF2, RE1); by signals to a free one (OpenTTD, Simutrans); by name and priority (Factorio); Subway Builder 1.7: "trains no longer wait for an occupied platform when another platform is free" | Each way's platform picked at the stop click and kept; terminal pools turns over all platforms; passing tracks pool two | kept per line, picked by first arrival with a 20 s leeway to the least used (T-4772); a button per platform (T-4773) | one line over several tracks (T-3970) |
| Junctions | Built by hand everywhere; OpenTTD's Junctionary catalogue; flyovers by hand | Flat by default; with the ramp switch a double branching off double is laid as a real flyover | same | flying split for AA BB (T-3969) |
| Crossovers | NIMBY: scissors only from the station tool in 2x mode, else by hand; OpenTTD files it "unuseful"; Subway Builder places them at stations and offers scissors anywhere | No crossover tool; old saves keep theirs; a single drawn by hand from one track to another (Connect, T-4067) | same | single with the S laid for you, turnback crossovers with the stop (T-3974), Build crossovers? (T-3975) |
| Reversal | Factorio trains forward only; OpenTTD a setting; CS2 both ways | At stops and track ends, holding a turn place: 15/h, 30/h with a terminal; loops and balloons | same | |
| Passing | TF2 guide: passing loops, bypasses; NIMBY timed overtakes on a passing track | Passing tracks upgrade; slower lines wait for faster ones at it; following loss elsewhere | same | real loops and passing tracks (T-3971, T-3972) |
| Track for some lines | JGR routing restrictions; NIMBY balises | none | none | Any line or Only for chosen lines (T-3973) |
| Automatic help | NIMBY auto double track and station signals, switchable; CS2 stations make their own switches; OpenTTD station tool | Double by default; station on open ground; flyovers; ways from joins | ways from connections; one click across 4 tracks | crossover offer, copied layouts |
| Teaching layouts | OpenTTD's Junctionary and station types; NIMBY's four-track guide | wiki "Tracks" page | | |
| Levels | NIMBY ground, +1 to +3, -1 to -3 and beyond | -3 to +3 by default, to +-30 in Settings | | 0.2 steps (T-4754) |

### Notes behind the top section

**Fixed platforms.** Transport Fever 2 binds each line to one terminal ("micromanagement hell", a player) and Railway
Empire 1 players called the lack of free-platform choice a "dealbreaker". In both the player assigns by hand and trains
queue behind a busy platform. Ours picks for the player and counts a platform as dwell plus 60 s a train (40 an hour at
a 30 s dwell), so one line rarely fills one; terminals already pool turns over every platform. What we lack is one line
spreading over two platforms its way at a through station; T-3970's patterns would do that if players ask.

**AB AB against AA BB, worked out from 6.2's rules (no doc states it).** NIMBY's guide says speed-paired (fast pair beside slow pair, our two doubles
side by side) "should generally be avoided". In our capacity rules merges and diverges are free and only crossing moves
cost (120 s each). Where 4 tracks meet a double: AA BB merges each direction's two tracks with no crossing (in 0.5 by
hand-drawn merges, since T-4674 joins only two tracks at an end), AB AB has the one crossing pair of a double Y. Where
the express pair branches off: on today's two-piece quad a pair branches like a double off a double (I did not check
that the ramp switch's flyover works off a one-piece 4), AA BB must cross a local track until T-3969's flying split. So the verdict carries over
for lines that rejoin, not for pairs that branch. Her 11-29 calls (ways from connections, no assumed AB AB) already give
AA BB when it is fed that way; nothing to reopen. Idea 5 only names the trade in the hovers.

**Crossovers between now and release 2.** Before stage 8 a refusal for lack of crossovers says to draw a single between
the tracks (03-tools.md); the tool lays no S. Every 0.5 multi-track feature (AA BB fed by two singles with Connect,
stations on 6 tracks, a line on the far tracks of 4) leans on that. In TASKS.md T-3974 waits on T-3973, which waits on
T-3972, T-3971 and T-3970. Reading 05-sim.md, crossovers as single track need the new model (built) and nothing from
passing or purpose, except that the placer should skip tracks a purpose closes to the line (T-3973), a check that can
be added when purpose lands.

**The long way round.** 6.1: a line whose stops lie on tracks with no way between them "is refused ..., unless a longer
way around exists, which it then takes". No doc says the player is told. It is our version of Simutrans' choose-signal
trains going "across the map and back" and NIMBY's terminus with two stops, where "trains choose a long way round".
T-3975's placer is designed to run a second search with every in-bundle move allowed; running it also when the found route is
much longer than that search's (say 1.5 times the time, or 2 minutes more) turns a silent detour into an offer.

**Directions worked out from connections.** Factorio reads direction from where signals stand and Cities: Skylines
from the track type; none works it out from connections. We already do it for single track (6.1 "The way single track
runs"), with chevrons on one-way single track and a badge for one-way track no train can use. T-4775 extends it to
bundles, where a track running against the running side is a change the player made indirectly. The map should show it
the way it shows one-way single track, with "Set by the track it joins" in the hover, so a surprise is visible.

**Capacity numbers.** NIMBY's guide is praised for plain arithmetic, and Mini Metro for its focus on capacity. Our
reversal icon's hover says "Reversing here limits {line} to 15 trains per hour"; the flat junction badge only says what
it is, and full track says "Track at capacity in the morning peak". A trains-an-hour figure there would show why a
flyover or more tracks help (the junction inspector's flyover price already gives the waiting it saves).

### Complaints elsewhere and our nearest risk

| Complaint (game, tag) | Our nearest risk | Where we stand |
|---|---|---|
| Deadlocks, signals hard to learn (OpenTTD, Simutrans, Factorio, W&R; PAGE and SEARCH) | none: no signals | keep |
| Wrong-way signal makes a dead route found only by looking (Simutrans, SEARCH) | a direction set or worked out where the player didn't expect it | badge for unusable one-way track exists; idea 1 for bundles |
| Choose signals send trains across the map (Simutrans, PAGE); terminus with two stops runs the long way (NIMBY, PLAYER) | a line quietly taking a longer way | idea 3 |
| Alternative platforms fragile, paths that don't change (TF2, PLAYER; NIMBY) | stale platform picks | T-4772: the stored path wins, picks follow it |
| Line editor hid the usable platform (NIMBY, PLAYER) | Pick platforms leaving one out | T-4773 shows one button per platform per way |
| Parallel track drifting, hard to lay (NIMBY DEV, TF2 PLAYER) | bundle parts drawn apart | bundles are one piece; keep it |
| Hard to extend a station once built round (Simutrans, PAGE); platform refusing a line until rebuilt (CS2, SEARCH) | a track added through a station gets no platform until placed over | the platform picture adds one; fine |
| Quad lines using only the outer tracks (CS1 mod, PLAYER) | lines bunching on one pair | 0.5 picks spread lines; T-3970 later |
| Mods breaking on updates (CS1) | none | |

### Candidate tasks (not filed)

| # | Kind | What | Size | When | Done when |
|---|---|---|---|---|---|
| C1 | change T-4775 | Chevrons on every bundle track whose way is not the running side's, hover saying what set it ("Set by the track it joins", or the player's) | 1-3 h | before 0.5 | AA BB made by connections shows its arrows on all four tracks at the zoom the tracks part |
| C2 | move T-3974, T-3975 earlier | Take them off the {after} chain behind T-3970 to T-3973 (the design docs show no dependency; the orchestrator confirms); the placer's purpose check is added with T-3973. Stage 8a also removes the internal turn moves and rebuilds the sandbox starts with their crossovers, so it is not small | 8-12 h | right after 0.5 (in it only if hours allow) | a line on the far tracks of 4 gets "Build crossovers?" and runs after one click |
| C3 | change T-3975 | The offer also fires when crossovers would make the route much shorter than the one found | 1-2 h | with C2 | a line forced round a loop by a missing crossover is offered one |
| C4 | new | Trains an hour in the flat junction or crossing hover and the full-track hover, worded as the reversal icon's | 2-4 h | after 0.5 | strings reviewed by her; the figure matches the capacity dot |
| C5 | change T-3968 / T-4776, only if the layout picker ships in 0.5 | The Side by side and By direction hovers say what each is good for (by direction: rejoining and changing across the platform; side by side: a pair branching off); else this goes on C6's page | under 1 h | with the picker | her review of the two strings |
| C6 | new | A wiki page on four tracks and busy stations, NIMBY's lessons in our terms (AB AB against AA BB, terminals, flyovers) | 1-2 h | after 0.5 | page linked from the Tracks page |
| C7 | maybe | A line spreading over every platform its way at a station, on T-3970's patterns | 3-5 h after T-3970 | only if players ask | |

### Not relied on

The survey's own "not found" list: how Transport Fever 2 and Workers & Resources store track, Simutrans tracks per tile,
any game laying a whole station throat, A-Train's mechanics, Reddit opinion.
