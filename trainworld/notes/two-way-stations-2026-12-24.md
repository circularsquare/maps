# What players mean by "two-way track in stations" (2026-12-24)

Read-only look, for Anita's 12-24 question. Read: Discord 12-16 19:50 to 12-24 19:35 (1,753 messages in bug-reports, screenshots, general, suggestions),
192 in-game reports from about the last 8 days, their pictures, notes/player-bugs-2026-12-24.md. Game behaviour is from the docs, texts and some code;
nothing was tried in the game and no player's save was opened. In-game reports are anonymous, so counts that include them are "up to".
Groups are sorted by what the words and pictures show. The step-by-step causes are my reading.

**Short answer.** Two players use the words "two-way track" about a station: trains can't get into it (group B). The larger complaint nearby is that
a line's last station uses one platform for arriving and leaving (group A). Nobody says a station's track became two-way by itself.

## What they say
**A. The last station uses one platform; they want both (up to 17: 10 in-game, 7 on Discord).**
- Wants both used, or several picked: 1797510875, 1797611509, 1797903071, 1798079712, 1798104458, 1583371345612374110, 1584204600318238764, 1585585479615783064.
- "Any platform" is chosen and one is used: 1798141644; 1797729540 (picture with A lit). "Do the developers think a terminal has only one platform?": 1798149245.
- **Has the Terminal upgrade and still gets one platform or 15 trains an hour:** 1797671562, 1797772809, 1583919420516864131 (same player as 1583371345612374110), 1584334823282184302.
  The first ran the 12-15 beta, and the 12-19 sweep calls it fixed by T-7005. The others came on 12-19 and 12-20; cause not known.
- Rebuilt the station to force two platforms, and trains then ran a double-length trip: 1585587572443451560, 1585815945169866855.
- Two lines share the end, each takes one platform, they expected one northbound and one southbound: 1585696589337333952. Exact platform refused at an end: 1583937610491891814.

**B. Two-way track meets one-way track; the game says unreachable and not why (7: 5 on Discord, 2 in-game).**
- 1585781106605564137 (picture, Coney Island: three tracks up and three down turn into six two-way tracks before the platforms), 1585796851745955862 ("same issue", after a rebuild).
- A single joined to a double: 1584624033016586312, 1583124352969212136 (0.4 always added the crossover), 1583124663611957360, 1797687446, 1797702632.
- 1585793463906074637 (same player as 1584624033016586312) fixed it by adding a switch and putting the stops back.
- A day before the window: 1797419782 set the tracks round a junction to both ways and the line still didn't run.

**C. Four tracks look joined, but an up track meets a down track (5: 3 on Discord, 2 in-game).** 1798150300, 1583878972175945855, 1583537390931419348, 1583423202665963634, 1797494463. This is T-7736.

**D. Can't tell which platform or direction is which (about 6).** 1585575505938227362 (picture: 8 tracks, about 18 arrow circles), 1585801727007916196, 1583931660385259605,
1585677785140170774, 1797952852 (Direction view colours differ from the panel's, none for colour-blind players), 1797555186.

**E. One-way stops (3 or 4).** 1797512827, 1584813289790247074, 1585125793405870233 (didn't know shift-click), 1584386628330332230.

**F. Wants two-way track in a station to do more (2).** 1798104419 (three tracks, a middle one shared by both directions; T-7134), 1797980686 (asks for a single that runs both ways, which exists).

**Nobody described:** a new or longer station changing directions; a crossover making track two-way; wanting one way and finding two-way. 0.4 saves: one player blames the
conversion at a single branch (1585699782184280097, also in B); one says only express tracks got a platform in conversion (1583924668090556446).

## The lead: a platform on one track only, served both ways
No player describes trains running on, turning round and coming back for this reason. Nearest is one player (1584966340589125794, 1585006200997679217, 1585425164831825971): a new
double through a station with a platform on one track, alert "Runs the same track twice". They worked out that a double needs two platforms. No detour is mentioned.
1585799175000428756 has a 100+ km detour with no known cause; don't count it. T-7764 stands on its own measurements, not on player words.

## Where the game misleads them
**A.** 1) They build two platforms and end a line there. 2) The A circle lights: "Any platform", "Turn back on any platform". 3) Trains use one. 4) The hover says "turning at 99% of
capacity, 15/15 trains per hour" and not that one platform is in use, or why. They expect trains to arrive on one side and leave from the other. The game uses both only with a
Terminal, crossovers that join the platforms, and no picked platform. "Any" means the game chooses. Both platforms can only be had by not picking, which nothing says.
**B.** 1) They lay a two-way single or two-way station tracks against a one-way double. 2) Trains can get in, but going back they meet the double's wrong-way track. 3) The stop says
"Unreachable stop"; the joint has no mark. 4) Where a hint shows, it is "Reverse the one-way track or set it to both ways.", so they make more track two-way, which alone may not
give trains a way back. What helps is a crossover between the double's tracks. 0.5 lays one only when a line needs it, so the bare junction looks finished.
wiki/read/tracks.md ("Single-lead junctions") says the single still reaches both tracks; players say otherwise. Not checked in the game.
**D.** The map draws arrows on one-way track; two-way track has none outside Direction view, so it looks like missing information. Picking platforms puts two circles on each
two-way track. Platforms set to boarding or disembarking only have small arrows of their own that look like directions.

## Rules these touch (docs/track-rules.md, in full)
- R12: "Setting a track's direction changes only its direction without re-laying track or changing its joins; no track's direction changes to let a train turn."
- R17: "A platform serves one direction only when every track it touches runs one way."
- R24: "A train stops only at a platform serving the track and direction it arrives on."
- R58: "A paired track end or one-way single that no train move uses, either way, at a two-sided non-station node shows the converging or diverging badge."
- R67: "Clicking another platform of the station or its R44 partner moves that run's stop there, or adds one on another unstopped pass; exact lines move only automatic stops, else add."
- R93: "At a turning end with multiple places and arrival buttons, A opens the end to any platform and clicking it lit removes the stop (R22, R67, R71)."
- D1: "The game lays new crossovers only where the line has no round trip without them, or one saves more than 20 s."
- D2: "A Terminal station always gets arrival-side scissors on the arrival track and its partner, whatever the cycle needs."
- E30: "A turn stands on its arrival platform track, and on its partner too where a line ends unpicked at a Terminal and scissors or a branch join them."

## Ways to make it clearer, simplest first
1. **Say how many platforms the end uses, and why.** On the A circle and the 15/15 hover. Words only; E30 and R93 stay. Small. Could break: a wrong reason, if the text guesses instead of
   reading the route. Draft: "Turn back on any platform" -> "Trains turn on one platform. Build a terminal to use both." where there is none; with a terminal, name the missing
   crossover or the picked platform.
2. **Say why a stop is unreachable, and mark the joint.** T-7736's step 1 already plans the mark, stations included; check it covers a two-way track meeting a one-way one. No rule
   changes (R12 and R58 stay). Medium. Could break: naming the wrong joint. Drafts: "Unreachable stop" -> "Trains can get in but not back out. Add a crossover." only where that is the
   cause; "Reverse the one-way track or set it to both ways." -> "Reverse the one-way track, or add a crossover so trains can get back."
3. **Draw "< >" on two-way track wherever one-way arrows are drawn,** and make boarding arrows look different. No rule. Small. Could clutter big stations.
4. **One circle per platform** at a stop trains pass through, with the direction worked out by the game; two only in exact stops. R24, R67. Medium. Could break lines that stop twice at a platform.
5. **Lay the crossover as soon as a two-way single joins a double,** as 0.4 did. Changes D1, so her OK. Medium. Adds cost and crossovers some players don't want.
6. **Line ends use both platforms without a Terminal** wherever a crossover joins them. Changes E30, perhaps D2, so her OK. Medium to large. The Terminal then needs another
   benefit, and capacity and timetables change in every save.

**Pick: 1 and 2, then 3.** They change no rule and cover A and B. Option 6 is what group A really asks for, and is Anita's call.

## Left over
- Three reports with a Terminal and one platform in use (1797772809, 1583919420516864131, 1584334823282184302) need a look on a save: a picked platform, a missing crossover, a route
  kept from an older version (as in T-6965), or a bug. Better words won't fix them if it is a bug.
- The wiki's "Single-lead junctions" lines need checking against the game.
- R17's shared middle track is T-7134; stations with a platform on one track only are T-7764.

## Added later on 12-24: a line that ends where another line runs on (London, Edgware)
A player on X: trains go past the platform instead of ending there, then the game says the single track is busy. By reading the live version (d85d89fc7) and master, which agree on all
of this; the save wasn't seen and no test was run. The picture shows the hover on single track north of Edgware, with trains of the line beside it.
- **How the end is chosen** (`net/cycle.rs`, top comment): the quickest whole round trip wins. It counts running time, the turnaround, any second stop at the platform, and 20 s for each
  crossover not built yet. How busy track is, or that it is single, isn't counted. The one thing another line changes is a 1.5 s lean between platforms (`platgoal.rs` `aimed_platform`).
- **When trains go past:** when they can't get from the arriving track to the leaving track at the platform. Past the station they may reverse a train length plus 40 m beyond a switch, also
  on two-way single track (R27), then come back through the station. The single track then carries those trains too, which is what the hover counts.
- **With a crossover before the station** they turn at the platform: going past means running out and back and stopping a second time. In a test the crossover before the platform saves
  over 20 s at either end of a line (`t7404_a_turn_past_the_platform_costs_what_it_was_quoted`).
- **Does the game lay one?** Yes when the player edits the line's stops, "Auto-build crossovers" is on (it is by default), one fits, and it saves over 20 s (D1, R80). No when track is drawn past
  the station: the line is only routed again over track that exists (`world/impact.rs` `rederive_ops`). A line an edit doesn't touch keeps its route (R32). A converted 0.4 line that can turn
  keeps its turn unless that is over 450 m past its last stop (docs/track-and-service.md).
- **Fault or confusing?** Proven: turning past a station is allowed on purpose (T-4863), and the choice ignores busy track. Not proven: why this line has no crossover. Guesses: the route is kept
  from 0.4 or from before the new track, there was no room, or the setting is off. I'd call it confusing, with a real gap: nothing offers a crossover when new track changes how a line can turn.
- **Others with the same complaint (2 players, both already counted above):** 1583177778486976612 ("why can't I terminate a train at a through running station without it continuing past the end of
  the platform"), 1583937610491891814 and 1585778466278604830 (one player, Coney Island: turns two stations further on); 1585695425115988202 (S2 runs on after its last stop). T-7497 is about ends with
  no room for a crossover. The bug notes guess that or T-7506 for both; not checked on their saves.
- **What the player can do:** on the double track just before the station, on the side its trains come from, draw a short single track from one track to the other, then construct it. A running
  line moves to it once it is constructed, if the trip gets at least 1 s quicker (`t7337_running_line_takes_drawn_crossover_when_constructed`, also in the live version). It needs double track there
  and room clear of the platform. The test covers one diagonal; if trains still go past, drawing the other one as well makes an X.
- **Possible follow-up:** after track is drawn past a line's last stop, offer the crossover the stop edit would lay. Today the offer comes only after an edit to the line (`wasm/detour.rs`).
