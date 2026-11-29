# Track systems in other train games: a survey

Survey for Anita's 11-29 question ( "how the system we're building for track compares to other train games that put an
emphasis on track ... how they organize track and how they support complex track / station configurations"). This file
is the survey only. A second agent compares it with our game.

Researched 2026-11-29, 35 web searches plus page fetches. **How to read the tags.** Every fetch went through a
summarising tool, so a quote is the tool's rendering of the page, not my own reading.
**[PAGE]** the page was fetched and summarised. **[SEARCH]** only a search-result summary, page not opened.
**[PLAYER]** one or a few players say so. **[DEV]** the developer says so. **not found** I looked and the web
did not say. Nothing here is from memory; where I know something I could not retrieve it is left out or marked.
Blocked: tt-forums.net (bot wall, so all its claims are [SEARCH]), the Workers & Resources wiki (403), the
Transport Fever 2 manual pages (404), SteamDB and Reddit (no results). Steam thread links are as the search tool gave them.

Already covered, not repeated: NIMBY Rails' track model, parallel tracks, platforms, terminals and scissors are in
trainworld/research/track-drawing-study.md; its world scale is in trainworld/research/rail-game-study.md; Subway
Builder is in the same study. The NIMBY section below holds only what is new.

## Summary

### Main patterns

1. **Three ways to hold track.** A tile grid with a few track pieces per tile (OpenTTD, Simutrans [partly confirmed],
   Factorio on a grid of connection points). A free-drawn path of control points or splines (NIMBY Rails; Transport
   Fever 2, Workers & Resources and Cities: Skylines are drawn freely too, but I could not confirm how they store it). No track at
   all: a line is a list of stops (Mini Metro). Free drawing has a cost: laying a second parallel
   track is a known pain (NIMBY's developer says so; the Parallel Tool that Transport Fever 2 and Cities: Skylines
   players use is a mod).
2. **Two-way is the default, direction comes from signals.** In every game with signals, track carries trains both
   ways until the player marks it. Direction is set by one-way signals (OpenTTD, Simutrans, NIMBY, Railway Empire 2,
   Transport Fever), by reading a block's signals (Factorio), or by a track type (one-way track in Cities: Skylines).
   Opposed signals on one track make it two-way in Factorio.
3. **Signals are where the games get hard.** OpenTTD, Simutrans, Factorio and Workers & Resources each have wiki or guide text on deadlocks, and players of
   each (plus Transport Fever 2) describe signals as hard to learn or failing without warning. The common fix is a "look ahead" signal (path signal in OpenTTD, chain
   signal in Factorio, long-block or choose signal in Simutrans).
4. **A station is a bundle of platforms; the platform count is the main capacity dial.** NIMBY (longer and more
   platforms raise passengers handled, [SEARCH] of Steam threads), Simutrans (adjacent platform tiles join into one
   stop, more platforms mean more capacity [PAGE]), OpenTTD (add platforms when trains queue [PAGE]), Cities:
   Skylines II (stations are upgraded with more platforms [PAGE]), Transport Fever 2 (modular station up to 25 tracks
   wide [SEARCH]).
5. **Platform choice has three styles.**
   - Fixed per line: Transport Fever 2 gives each line one terminal and "vehicles don't choose among eligible
     platforms" ([PLAYER], Steam thread). NIMBY has an "alternative platform" setting, and players report confusing results
     (track-drawing-study.md).
   - Chosen by signals: Simutrans choose signals send a train to an empty platform; OpenTTD pre-signals and path
     signals do the same. Both can send a train a long way round: Simutrans "trains don't find the best path"
     [PAGE].
   - Pooled by name: Factorio trains take the highest-priority free stop of the same name, then the closest; a
     per-stop train limit stops pile-ups [PAGE].
6. **Automatic helpers sit on top of a manual layer that can be switched off.** NIMBY: automatic double track and
   entrance/exit signals at stations, which can be disabled for manual work [PAGE, store]. Cities: Skylines II:
   station pieces carry pre-built track that makes switches by itself [PAGE]. Railway Empire 2: an auto-spaced
   signal tool [SEARCH]. Factorio: a rail planner [PAGE]. The only whole-station builder I found is OpenTTD's station tool (pick track count, length, orientation) [PAGE];
   no game lays throat tracks, crossovers or signals for a station from one choice (A-Train: not found).
7. **Complex layouts are taught as named patterns.** OpenTTD's wiki has a catalogue of junctions (Junctionary:
   cloverleaf, spaghetti, braided, roundabouts, fly-over variants) and a set of station types (terminus, ro-ro, bag
   station, 4x wide terminus) [PAGE]. NIMBY's guide names four-track corridors by which tracks sit beside each other
   (see below) and gives capacity arithmetic.
8. **Capacity arithmetic is simple where games write it down.** NIMBY: one train per 5 minutes is 12 trains/hour on
   open track; a junction held 3 minutes per train is about 20/hour; mixed-speed traffic drops 12 to 6 [PAGE].
   Real-world network models say the same shape: a station's capacity "depends heavily on the actual microscopic track
   layout" and cannot be judged from a node alone [SEARCH, see end of file].

### The four-track vocabulary (NIMBY Rails wiki, the only source I found)

The wiki uses F/S for fast/slow and U/D for up/down. The A/B reading is mine: A is one direction, B the other.

- **Direction paired**, order FU-SU-SD-FD or SU-FU-FD-SD: tracks of the same direction sit together, so A A B B.
  Pros: easy switching between fast and slow, slow lines can branch off the outside, a terminus for the slow lines is
  easy when the slows are inside. Cons: junction conflicts are medium, reversing at big stations "usually requires flyovers
  for maximum capacity" when fast tracks are outside.
- **Speed paired**, order FU-FD-SU-SD: tracks of one speed sit together, so A B A B. Pro: simple at-grade
  junction on one side where only one pair needs to branch. Con: going from slow to fast is "basically not
  possible" without crossings or flyovers; "the use of speed paired quad tracks should generally be avoided"
  (cited example: Didcot).
- **Route paired**: two independent double-track routes; weaving between them causes many path conflicts.
- Weaving at the quad entry (diverging tracks brought off between inner and outer lines) adds "only one extra bridge".

Source: https://wiki.nimbyrails.com/Track_layout_guide [PAGE]. The page says it is under construction; its Y-junction
sections are empty. Two things Anita named are not in any source: I found no game that builds an ABAB or AA/BB quad for
you, and no game with a wiki page on crossovers as a piece (OpenTTD's Junctionary lists "Crossover" under "Unuseful"
junctions without saying why).

### Ideas most worth knowing for a global, low-fidelity map

These are what other games do, stated plainly; whether they fit is for the comparison.

- **Mini Metro drops track.** A line is a list of stations; lines cross only at stations; capacity is on the station
  (small by default, bigger as an upgraded interchange) [SEARCH]. It is the one game in the set that has no layout
  problem at all, and it is praised for its focus on capacity.
- **Capacity is mostly a number per station and per junction.** Where games explain it (NIMBY), they use occupancy
  time, not geometry.
- **Pooled platforms by name or by group** (Factorio) and **a platform per line** (Transport Fever 2) are the two
  simplest platform rules; routing signals to free platforms (Simutrans, OpenTTD) is the costly one and the most
  complained about.
- **Station pieces that bring their own switches** (Cities: Skylines II) skip the throat layout.
- **Train reversal is its own question.** Factorio automatic trains "drive forward only", so every terminus needs a
  loop or two-ended trains; OpenTTD has a "Train reversing" difficulty setting that decides whether trains turn at
  stations; Cities: Skylines II trains "can drive forwards and backwards", so a switch forms when two-way and double
  tracks meet [PAGE].
- **Forced long station design decisions** are a recurring complaint: Simutrans stations are hard to extend after
  track is built round them [PAGE]; Cities: Skylines II players report a station platform refusing a line until rebuilt [SEARCH].
- **A signal-free game is possible but nothing I read documents one** except Mini Metro and the Cities: Skylines II
  pages, which do not mention signals (not confirmed that it has none).

## OpenTTD and JGR's Patch Pack

**Track model.** Tile grid. A rail tile holds track bits: X, Y (the two diagonals), and four corner bits UPPER,
LOWER, LEFT, RIGHT; UPPER+LOWER and LEFT+RIGHT are named as parallel pairs, X+Y a crossing. A source comment says all bits
interact except the parallel pairs [SEARCH, OpenTTD source docs: https://docs.openttd.org/source/d3/ddf/track__type_8h_source].
So a tile holds up to two parallel tracks plus crossing diagonals. JGR adds "Multiple rail types per tile" and a polyline
track tool [PAGE: https://github.com/JGRennison/OpenTTD-patches].

**Direction.** Two-way by default. Path signals (the "preferred method") are red until the train can reserve a
route to the next safe waiting place; a one-way path signal blocks the back side; with one-way signals a train
"will pick the track heading towards its destination", with two-way it takes the easiest green direction
[PAGE: https://wiki.openttd.org/en/Manual/Signals]. The pathfinder penalises going through the back of a signal or the
diverging leg of a junction [SEARCH].

**Stations and platforms.** The station tool takes track count, platform length and orientation
[PAGE: https://wiki.openttd.org/en/Manual/Building%20railway%20stations]. Wiki layouts: single, double and four-track
terminus; ro-ro (enter one end, leave the other); through stations (double one-way, double two-way, multi-track with
dedicated platforms); bag station (turn inside, one train per direction); a combined terminus/ro-ro that needs the
"Train reversing" setting at "At end of lines and at stations" [PAGE: https://wiki.openttd.org/en/Manual/Railway%20station].
The double two-way through station "is prone to deadlocks" when several sit close together and works only with path
signals [PAGE]. Platform choice: all platforms full means a train waits at the two-way signal nearest the entrance; an
entry pre-signal sends it to a free platform and holds it outside when none is free [PAGE: Signals]. The wiki has no
platform-count limit. Brianetta's guide: quiet lines two platforms, busy lines four; a 4x terminus handles heavy
traffic "with little waiting" but needs a lot of space; crossover termini make trains wait far more
[PAGE: https://wiki.openttd.org/en/Community/Essays/Brianetta%27s%20Railway%20Guide]. A 2x/4x quad is built as two
interlaced two-platform termini joined by bridges.

**Complex junctions.** Junctionary catalogues 3-way, 4-way and "enormous" multi-track junctions (cloverleaf, spaghetti,
braided, star, tetrathorp, fly-over/under) and says "build as few directions as possible" because each extra
direction forces sharper turns and more bridges and tunnels [PAGE: https://wiki.openttd.org/en/Community/Junctionary/].
No capacity figures per design.

**Automatic versus manual.** Everything is manual except path reservation and train routing; dragging signals along track
auto-fills them (implied by a JGR setting about "auto-fill signal dragging" [PAGE]). JGR adds programmable
pre-signals, no-entry signals, routing restrictions, realistic braking (trains reserve their stopping distance),
freight through-load for trains longer than the platform, stations under bridges, and signals in tunnels and on bridges
[PAGE: JGR readme list].

**Praise and complaints.** Wiki and forum: path signals handle "a sophisticated network", some players use them
everywhere; others report jams anyway ("jams still happen in large networks with many trains") [SEARCH of tt-forums
and wiki]. The wiki's deadlock page: deadlocks "should be avoided at all costs" and are hard to foresee
[PAGE: https://wiki.openttd.org/en/Manual/Deadlock]. Run-through stations with a terminal track cause routing problems;
a "take the terminal" order flag was suggested but is not built [SEARCH, tt-forums, blocked]. I found no praise text
about the station tool itself.

## Simutrans (base game and Simutrans-Extended)

**Track model.** Tile-based; the in-game help says track is laid by clicking two points, and slopes only along the
slope [PAGE: https://translator.simutrans.com/data/web/0/help/en/railtools.html]. A walkthrough measures carriages per
tile [PAGE: https://blog.firedrake.org/archive/2014/12/Track_and_Station_Design_for_Simutrans.html]. Whether a tile can hold two
tracks: not confirmed.

**Direction.** Signals, one-way signals and RailClose; clicking the same spot cycles two-way and the one-way options.
Right-hand driving by default [PAGE]. A one-way signal "does not separate blocks" [PAGE: Signal guide,
https://sourceforge.net/p/simutrans/wiki/Signal%20guide].

**Stations and platforms.** A platform is built on track, not on bends or junctions. A platform not next to an existing
stop makes a new stop; platforms on adjacent track join into one multi-platform stop with more capacity and catchment;
extension buildings beside a stop also join it [PAGE: railtools]. Station catchment is computed from the whole station's
footprint [SEARCH]. Catchment is two tiles by default per the official wiki; by pakset 5x5 or 9x9; Extended uses far larger passenger and mail catchments [SEARCH].

**Platform choice and signals.** Signal types: normal block, pre-signal, long-block (for bottlenecks with several
stations on one track), choose signal (picks an empty platform, waits when none is free), end of choose, one-way.
"Trains will not attempt to change their route if they encounter an occupied block" even if a parallel track is
empty. Choose-signal trains "would go across the map and back" to reach a free platform. Opposing trains on a bottleneck
deadlock unless long-block signals are used and "a deadlock the player needs to resolve manually"
[PAGE: Signal guide].

**Automatic versus manual.** Everything manual; "Ctrl activates the multiple signal builder" [PAGE: railtools]. Station
design advice: pick the maximum train length first; platform stacking via elevated tracks adds platforms upward; "fiddly" to build compact
layouts [PAGE: blog].

**Praise and complaints.** Hard to learn: signals "take significant effort to understand" (a civil engineer on the forum);
signals facing the wrong way can make a track one-way with no possible route, found only by looking; documentation
weak; interface dated [SEARCH, forum and aggregators]. Praise: depth, stability, "rewarding once it clicks"; OpenTTD
players say the extra realism is worth the effort [SEARCH]. Extending a station after building round it is "hard
work" [PAGE].

## NIMBY Rails (new material only)

For model, parallel tracks, platforms, terminals and scissors see track-drawing-study.md.

- **Capacity guide.** See the four-track vocabulary and capacity numbers in the summary. The guide expects "quad
  tracking" beyond about two slow and two fast trains per hour; "keeping a simple setup with only two service patterns
  usually provides a good balance" [PAGE: https://wiki.nimbyrails.com/Track_layout_guide].
- **Station approaches guide** is a stub: why approaches are hard (signal safety rules need the heaviest train to stop
  before a junction, so signals sit far from junctions in open country but not at approaches), and it promises
  templates that are not on the page [PAGE: https://wiki.nimbyrails.com/Guide_to_station_approaches].
- **Auto versus manual**: the store page sells automatic double track and automatic entrance/exit signalling at stations,
  with automatic aids that can be turned off in the track editor for detailed station and flying-junction work; "linked,
  complex, programmable signaling" is on the early-access roadmap [PAGE: store.steampowered.com/app/1134710].
- **Player points** [SEARCH of Steam threads]: connecting a station to track needs real track, not extending the station;
  assigning a platform to a line is tricky; longer and more platforms raise passengers handled; a passenger cap of
  10,000 at a time was named.
- Not found: any wiki page on terminals or flying junctions as such (flyovers appear inside the Y-junction and
  fast-slow sections).

## Transport Fever 2 (and Transport Fever)

**Track model.** Not confirmed: the official manual pages returned 404 and no search result describes the storage. Player
reports: a second track placed beside an existing one snaps next to it; track snaps to straight within about 1 degree
and Shift turns that off; the first segment follows the terrain before flattening; the Parallel Tool is a mod
[SEARCH of Steam and Workshop threads]. One player reports parallel tracks drifting out of line after switches are added,
and suspects separately placed segments (single report) [SEARCH].

**Direction.** Signals, one-way and two-way. A guide for the first game: use signals as road traffic does, mix one-way and
two-way, a signal segment at least as long as the longest train, hidden internal signals inside stations
[PAGE: https://www.gamepressure.com/transportfever/making-advanced-railway-systems/z793fe]. Players disagree whether
signals on two-way track help [SEARCH].

**Stations and platforms.** Modular stations: platform modules plus track modules; the width limit is 25 track segments
and 21 long unmodded, with 27 slots counting edge buildings [PLAYER, via search summary]. Every track in a station needs
an adjacent platform; a platform cannot be shared between two tracks, and the developer (as quoted in a search summary)
says use two parallel 2.5 platforms [SEARCH]. Each line gets one terminal; "the developers have never implemented rules
for a given line to serve multiple platforms at once", "vehicles don't choose among eligible platforms" [PLAYER, Steam
thread https://steamcommunity.com/app/1066780/discussions/0/3963662255254682638]. Alternative platforms exist, but a
train takes one fixed path to them that does not change mid-run [PLAYER, thread .../4146194424449801562]. The
first-game guide describes passing loops (fine for "two, maximum three trains"), turnouts before the station entrance
so trains reach either platform track, entry/exit loops so trains need not reverse in the platform, and bypass stations
[PAGE: gamepressure guide].

**Auto versus manual.** Track by hand; switches and signals by hand; named control points pin a route to a platform
[PAGE: gamepressure]. I found no automatic signal placement ([SEARCH] explicitly could not confirm one).

**Praise and complaints.** PC Gamer: a "pleasingly detailed logistics simulation" that is slow at times and lacks the
slickness of Cities: Skylines; Wccftech: "easy and enjoyable", likes the modular system [SEARCH of reviews, text not
opened]. Players: alternative-platform routing fails when two-way signals face the station; fix by putting signals at the
split points [PLAYER]; trains going off route after track or signal edits near an existing route [PLAYER]. Not found:
praise specifically for track tools.

## Factorio (and Satisfactory's signals)

**Track model.** Grid: rails on a two-tile grid; the 2.0 rework put every connection point on integer coordinates "to
make rail planner and signal positions work reasonably simply"; each rail can fork into three others; half-diagonal
pieces and opposite curves joining into S-bends were added; curves are circular arcs [PAGE: https://factorio.com/blog/post/fff-377;
https://wiki.factorio.com/Railway].

**Direction.** Signals divide track into blocks, each holds one train; two-way track needs opposite signals; chain signals
look past the next block so a train enters only if it can leave; the standard deadlock fix is chain signals before shared
track and plain signals after it [PAGE: https://wiki.factorio.com/Rail_signal; SEARCH for the rule of thumb]. Automatic trains
"drive forward only" [PAGE: Railway].

**Stations.** A train stop sits on the right of the track; trains go to the highest-priority stop of the right name,
then the closest by path; a train limit per stop makes full stops get skipped [PAGE: https://wiki.factorio.com/Train_stop].
Waiting areas can be parallel (easier to extend, shared by several stops) or sequential [SEARCH]. How stops group into a
station: not documented on the page. Multi-track stations, AA/BB or ABAB quads: not found on any page I read.

**Auto versus manual.** A rail planner places rail and connects to the target segment, with some layouts not buildable
by it (crossing two straights does not make a switch) [PAGE: Railway]. Automatic signal placement: only a forum wish
[SEARCH]. Schedules, wait conditions and interrupts are fully configurable [PAGE].

**Praise and complaints.** Deadlocks are the main topic; a forum answer says single-track layouts "really don't work
beyond the simplest cases"; too many chain signals reserve many blocks and cut throughput; a junction that looks right can
still deadlock on timing [SEARCH of wiki and forum]. FFF-377 says getting the rail planner to behave with many more
pieces was difficult [PAGE]. Satisfactory has block and path signals with the same shape; mixing
manually driven trains makes path signals act as block signals [SEARCH, wiki]. No Satisfactory complaints found.

## Cities: Skylines and Cities: Skylines II

**Cities: Skylines (1), base plus mods.** Track is placed like roads, free-drawn. The base game has one-way train
tracks [SEARCH of Workshop comments]. Mods fill the gaps: Extra Train Station Tracks, Network Extensions, Metro
Overhaul (quad tracks), Multi-Track Station Enabler (now Advanced Stop Selection), a separate One-Way Train Track mod,
Parallel Road Tool (mod). Complaints [PLAYER, Workshop comments]: a train leaving a double-track station "only uses the
outer tracks of the quads"; quad tracks "function like 3 lane tracks anyway"; textures missing on some quad connections;
mods break after game updates; one-way station tracks do not work well with single-track termini. No vanilla limit on
parallel station tracks found.

**Cities: Skylines II.** Two-way, double and one-way tracks, plus elevated, bridge, tunnel and cut-and-fill; trains drive
forwards and backwards, so "track switches" are created by combining two-way and double tracks; stations come with pre-built
tracks that make switches automatically when connected, "regardless of track type"; stations "can be upgraded with
additional platforms" [PAGE: https://www.paradoxinteractive.com/games/cities-skylines-ii/features/public-cargo-transportation].
Signals: not mentioned on the pages I read (not confirmed that the game has none). Platform choice: a player asked for a
route tool that drags from one side of a station to the other; another said to use one-way track only with a bypass at every
station. Complaints [PLAYER, Steam threads]: trains stuck where one-way track merges into double at switches; a dead-end
cargo station fed by double track queues until it empties; a platform refusing a line until rebuilt [SEARCH]. Flying
junctions and crossovers: not found.

## Workers & Resources: Soviet Republic

All from search summaries; the wiki returned 403. Track model: not found. Signals: a semaphore marks the boundary of
a block and makes a node on the track; none on junction nodes or too close to one; block and chain signals both exist,
with the advice chain on arrivals, block on exits at junctions [SEARCH: wiki.hoodedhorse.com/.../Semaphores, gamepretty
guide]. A second train waits when a platform is occupied; one guide suggests one train per line to avoid problems.
Complaints [PLAYER/guide]: signalling is "ultra-complicated", the tutorial would not let one player place the first signal,
some track sections will not route trains where there are no switches, rail construction is very slow. Praise: a player
who came from Transport Fever 2 had no trouble with signalling. Station layouts, quad, flying junctions: not found.

## Railway Empire 2 (and Railway Empire)

Search summaries only, mostly from the first game's forums. Trains wait rather than collide; signals split track into blocks;
an automatic spaced-signal tool exists and starts at the beginning of a section; single track cannot take signals in the
sequel (one 2023 player); a siding takes traffic one way, so its direction is set; track crossing directly is not available,
with a workaround using two four-track stations and a gridiron [PLAYER]. A Y-junction on double track needs stop signals on
the three approaches [PLAYER]. Model, platform counts: not found.

## Rail Route

A dispatcher puzzle. Manual routing sets switches and signals one at a time; automated routing unlocks later; arrival,
departure and routing sensors automate signal changes; flying junctions were added as traffic grew [SEARCH of RAWG, PC
Powerplay and the dev blog]. Complaints: confusing interface, a weak tutorial per one aggregator while a review praises it
(conflict). Track model and platforms: not found.

## Mini Metro, and non-game network models

**Mini Metro** [SEARCH]: lines drawn between stations; trains run on their own; lines cross only at stations; stations
have fixed capacity, closing when overcrowded; upgrading to an interchange raises capacity and speed. A transit planner told
Vice real systems use T-junctions that load the receiving line badly, which the game does not model. Praised for its focus on
capacity.

**Macroscopic railway models** [SEARCH of papers]: stations, junctions and bridges are nodes and track between them arcs;
the same literature says a station's capacity "depends heavily on the actual microscopic track layout", so a pure node
model cannot assess it, and hybrids keep each platform track as its own point while treating the track between stations as
one. No standard way to abstract platform-track counts was found beyond the UIC 406 capacity method.

## Games dropped or thin

- **A-Train** (V4 and V5, Steam): the store text says "Track laying has been improved" and lists an "offset X junction" that
  is "very handy for your marshaling yards" and for the entrance to "sprawling multi-platform stations"; no
  station tool or automation is described, and the only review text found is a 5/10 that does not mention track
  [PAGE: store.steampowered.com/app/278550; SEARCH]. Everything else: not found.
- **Railroads Online**: a model-railway and logging sim. One player calls the track mechanic weak (two track kinds, four
  switch sets); a third-party editor lists spline types, snapping, switches and crossovers [SEARCH]. Adds nothing for a
  network game.
- **Trainz, Railway Empire 1, Train Valley, Satisfactory trains beyond signals**: not researched.

## Table

Tags in brackets as above. "Quad / flying" means AA/BB or ABAB quad track and flying junctions.

| Game | Track model | Direction | Stations and platforms | Automatic vs manual | Quad / flying junctions | Praise and complaints |
|---|---|---|---|---|---|---|
| OpenTTD (+JGR) | Tile grid, up to two parallel tracks per tile plus crossing diagonals [SEARCH, source] | Two-way default; one-way path signals [PAGE] | Station tool sets track count, length, orientation; terminus, ro-ro, through, bag types; no stated platform limit [PAGE] | Manual; path reservation and routing automatic; signal drag auto-fill; JGR adds programmable signals [PAGE] | Junctionary catalogue incl. fly-overs; 4x terminus guide; no capacity figures [PAGE] | Path signals good, deadlocks still happen [SEARCH]; no station-tool praise found |
| Simutrans | Tile-based [PAGE, blog]; per-tile tracks not confirmed | Signals and one-way signals; right-hand default [PAGE] | Adjacent platform tiles join into one stop; extension buildings; catchment from whole footprint [PAGE, SEARCH] | Manual; choose signals pick a free platform, sometimes across the map [PAGE] | Not found | Signals hard to learn, wrong-facing signal hides a dead network, extending a station is hard; deep and rewarding [SEARCH, PAGE] |
| NIMBY Rails | Control points / splines, single tracks, parallel children [see study] | Signals incl. one-way, path, balise [see study] | Platform pair, stations by overlapping footprints [see study]; more/longer platforms raise capacity [SEARCH] | Auto double track and entrance/exit signals, can be turned off [PAGE] | Direction vs speed vs route paired quads, capacity numbers; flyovers inside Y-junction text [PAGE] | Fiddly parallel tracks and no crossover piece [study]; guides unfinished [PAGE] |
| Transport Fever 2 | Free-drawn; storage not confirmed; second track snaps beside first [PLAYER] | One-way and two-way signals [PAGE, TF1 guide] | Modular station, up to 25 tracks wide; one terminal per line [PLAYER] | Manual; named control points pin routes [PAGE] | Not found; crossover outside station suggested [SEARCH] | Easy and modular vs slow; alternative platforms fragile [SEARCH, PLAYER] |
| Factorio | Grid, integer connection points, 3-way forks, S-bends [PAGE] | Block signals, opposed signals for two-way, chain signals [PAGE] | Same-name stops, priority, train limit; trains forward only [PAGE] | Rail planner; no auto signals found [PAGE, SEARCH] | Not found | Deadlocks are the topic; single track does not scale [SEARCH] |
| Cities: Skylines (1) | Free-drawn; vanilla one-way track [SEARCH] | Track type | Mods for extra station tracks and stop selection [SEARCH] | Mostly mods | Quad tracks via Metro Overhaul; outer tracks used only [PLAYER] | Mods break on updates [PLAYER] |
| Cities: Skylines II | Free-drawn two-way, double, one-way [PAGE] | Track type; trains reverse [PAGE] | Stations upgraded with platforms; auto switches [PAGE] | Auto switches at stations [PAGE] | Not found | Stuck at one-way merges, dead-end queues [PLAYER] |
| Workers & Resources | Not found | Block and chain semaphores [SEARCH] | Second train waits at occupied platform [SEARCH] | Manual | Not found | Signalling very complicated [PLAYER] |
| Railway Empire 2 | Not found | Signals, one-way sidings [PLAYER] | Not found | Auto-spaced signal tool [SEARCH] | Workaround for crossing [PLAYER] | Little text |
| Rail Route | Not found | Manual switches and signals, later automated [SEARCH] | Not found | Sensors automate routing [SEARCH] | Flying junctions added as traffic grows [SEARCH] | UI and tutorial split opinion |
| Mini Metro | None, lines through stations [SEARCH] | Line direction | Capacity per station, interchange upgrade [SEARCH] | Trains automatic | Lines cross only at stations [SEARCH] | Praised capacity focus |
| A-Train | Not found | Not found | Offset X junction for multi-platform stations (store text) [PAGE] | Not found | Offset X only | 5/10 review, no track text |

## Not found, so the comparison does not rely on it

Transport Fever 2 and Workers & Resources track storage. Simutrans tracks per tile. Any game's automatic building of a full
station layout from one choice beyond OpenTTD's station tool. A game that builds AA/BB or ABAB quad track for the player.
Crossovers as a built piece in any game (NIMBY and Railway Empire players ask for them; OpenTTD's Junctionary files
"Crossover" as unuseful). A-Train mechanics. Reddit opinion text for every game (no result came back). Workers &
Resources wiki pages (403).
