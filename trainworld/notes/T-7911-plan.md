# T-7911 plan: click the platforms a line turns back on

**Track lead, 12-29 night: `alone_crossovers` stays (second review of landing 6, last paragraph).** Automatic crossovers off. A crossover accepted for a platform stays the game's own: built on leaving Edit stops, gone when no line needs it.
- The player saw a price and accepted it. Built on leaving, the platform works at once on built track. Waiting for Construct, the line would go on without the platform just picked.
- One offer can hold a crossover the line's own round trip needs and one that only the new platform needs (`offer_way_to_platform`). They must be built together.
- Taken off again before leaving, a platform would leave a planned crossover nobody asked for by itself.
- No task. Reopen if this function has another fault after the three points of that review: then one rule for every accepted crossover, those in the middle of a run too, never for these alone.


**Track lead, 12-29 evening: landing 6's red test (`t7227_one_drawn_leg_gets_its_x`).** Keep the test's track as it is and keep its expected 2 legs. Don't draw a crossover at West. The game should lay one there, by D1's last part ("or one saves over 20 s").
- Run on master in the same scene, 4 km with one leg drawn near East (`artifacts/trainworld/scratch/track-lead/e239.mjs`, `e240.mjs`): over the drawn leg alone, both ways on one track, the round trip is 842 s and a train can come every 650 s. With a crossover at West it is 656 s. At plain stations master lays that crossover as the line is drawn. At Terminals, with the drawn leg, master's line starts at 842 to 849 s, its pairs are laid all the same, and it goes to 656 s and 135 s at Construct. Without the pairs, landing 6 would leave such a line on one track for good.
- So: find why the 20 s half of D1 lays nothing at a Terminal here, and fix that. Not known to me: I read the code and didn't find it. With the crossover at West laid, the line has a track each way and East's second platform needs its second leg, so 2 legs come by themselves. The second platform's ways then have 1 crossover in place of 0: that changed result is approved.
- The same crossover at West was drawn into `terminal_bought_over_a_drawn_leg_makes_its_junctions_real` and `t7227_undo_auto_x_keeps_other_blueprint_node`. Take both out again: they hid the same thing. If one then fails for another reason, stop with what it expected and got.
- Add to the red test: before Construct, the line's round trip at Terminals is at most `XO_TIE_S` longer than the same line's at plain stations.
- **Automatic crossovers off, three drawn Xs filling the 450 m, a platform refused:** accepted. The player chose to lay their own, nothing breaks, and the click says why.
- **D1's crossover beside the platform comes off when one on the double serves the line too, at most 20 s slower:** right, it is what this plan asks.
- Seven crossovers on four plain tracks, six at one end: a picture of that end goes in the report, for me to look at before Anita does.

**Call made mid-build, 12-28 14:27 (orchestrator, to t7911):** Review: FIX 1, 2, 3, all small: C:\Users\anita\projects\maps\artifacts\trainworld\review\t7911-T-7911-code-written-20261228142521562663-opus.md. Do all three (delete EndTurn::spreads and its comment; ui-map.md lines 763 to 778 describe the new model; the old fixture in clockPatchLines.test.ts near 390 gets places). Then finish: agent_cargo.py test --full, typecheck, gates, and the one game run with the picture the plan asks for, two lines at a 6 platform Terminal, with trains standing at their platforms. Your hosted game picks up your latest code with play.mjs reload if your tree has T-8178 (it came to master at 14:10); if it doesn't, hand back and I open a fresh one. Report with the picture's full path and Fate: left: landings 2 to 6.

Order step 1 of `notes/platforms-per-line-design.md`. Read-only plan, 2026-12-28; nothing was run. [R] = read in the code, [I] = inferred, so check it first. Rust paths are under `trainworld/sim/src/track/`, app paths under `trainworld/app/src/`. T-8157 is read as built in `.tw-trees/t8157`. It hasn't landed; landing 2 needs it first (`Run::stands`, `rail_line`, `station_rows`).

## Calls by the track lead, 12-29, on landing 5 (6bd8b2682)
- **Four tracks side by side with no crossover to the free pair: a second line shares the first one's platforms, and that is final.** It isn't left to landing 6. The design says a free pair "if trains can get there", so the game
  buys no crossovers unasked to reach another pair of tracks. The player clicks a free platform and sees the price.
- **Landing 6 adds one case.** As planned it lays only for platforms already picked, and the pick needs a round trip first, so a free pair that trains can get into but not out of is never picked. An older fan has this, with its
  crossover beside the first line's platforms and none on the double. For the best such pair: sketch the list, lay the missing way out with `lay_lit_turns`, then judge the round trip by the same 60 s. One try per new end. With automatic
  crossovers off: not tried. Test: her fan, the first line's crossover beside its platforms, a second line gets a free pair and one crossover. If this needs more than a small addition to `move_end`, stop and ask me.
- **60 s, two side by side at a Terminal, one elsewhere:** as designed. **Nothing with Exact stops:** agreed. The player sets each stop there and clicks the second platform.

## Calls by the track lead, 12-29, on landing 4 (868a49351)
- (True for landing 4 only: T-8169 adds circles there, 12-29 night.) **Between its ends a normal line keeps the plain stop marker**, as built. Choosing a platform there takes Exact stops; platforms already picked stay. Circles everywhere would let one ordinary click make a stop one way. Counted
  on 36 players' saves (`e218.mjs` in the lead's scratch folder): of 690 normal lines one has a platform picked partway along, 2 stops of the 485 where the station had another platform to choose.
- **7 crossovers for four platforms, until landing 6:** fine, since 4 isn't published without 6.
- **Taking a platform off is refused with automatic crossovers off: fine until landing 6, not after it.** R93 says a click on a lit platform takes it off. So landing 6 asks the same question when a platform is added: could the line
  run on this platform alone? If not, that click offers the crossovers it lacks, at their price. Then no order of taking off can end in a refusal. Test for landing 6: four platforms, automatic crossovers off, taken off
  down to each one of the four in turn, every click works. Where a list came from an old save or track was deleted since, the click offers the missing crossovers, and is refused only where none fit.

## Calls by the track lead, 12-28
- **D1's new wording and D2 going**: her yes 12-28: "these changes are fine. yes new crossover rule".
- **Buying a Terminal** lights a second platform for lines whose end was never clicked. Settled: it is what buying one does today.
- **The two reworded messages** go through the normal string review, not a question of their own.
- **Adding a second stop at the last station** with the + in the line's list (Exact stops) stays possible: while that + is on, the station shows today's arrows, not the turn back signs, and a click adds a numbered
  stop. The design keeps this (point 2), and players use it now to run trains on past a station.
- **No Terminal by click** (hers 12-28: "i agree we shouldnt really offer terminal by just clicking second platform"). On a built station an upgrade is paid at once and is final, and a player who only wants
  another platform would buy one by accident. At a station without a Terminal, built or blueprint, a click on another platform moves the stop, as today, and the hover gets a second line: "Build a terminal to use
  more than one platform". At a Terminal, clicks add and take off.
- **No price on the hover:** crossovers show theirs after the click, as now.
- **R93 and R67 in 30 words or fewer** (her yes 12-28), counted as `checks/track-rules.mjs` does:
  - R93, 29: "At a Terminal where a line turns back, clicking a platform adds it, clicking a lit one takes it off, and taking off the last one removes the stop."
  - R67, 30: "Clicking another platform of a station moves the line's stop there; with Exact stops, a platform you picked stays and the click adds another stop (turning back at Terminals: R93)." The draft with "at a
    Terminal" counts 31.
- **Publishing:** 4 and 5 are not published without 6. On 8800 they can be tried one by one.

## Say first
1. **D2 can go, and D1's draft wording loses something.** "Where trains can't turn back on a platform the line uses" leaves out lines with no round trip for another reason (a switch between stops, a loop, a reversal partway). D1 instead, 30 words: **"The game lays new crossovers only where a line has no round trip or can't turn back on a platform it uses without them, or one saves over 20 s."** Her yes 12-28.
2. **`propose_cycle` stays for the line's own round trip and isn't run once per platform.** Three reasons, all [R]: it searches a whole round trip, so an edit would pay one search more per lit platform; it prefers the spot nearest the platform (R80), so six platforms could get a crossover each; it may answer with a turn past the station, which isn't turning on that platform. The 20 s half has nothing to do there [I]: inside 450 m a train runs the same metres whichever crossover it takes, and the 40 km/h cap starts only past 450 m (R73). `lay_turn` is reused.
3. **Exact stops, no Terminal, a platform the player picked: the click keeps adding a second stop, as today.** The track lead leaned to moving it. Anita asked for the opposite on 12-19 (T-7165): "i dont want it to move the stop you already clicked when you click another platform at the same station ... only automatic stops can be moved". So R67 needs no other words, and the `t7165` tests keep their results. The platforms that would add a stop keep today's arrows, one-way check included, since trains run on through the first stop there.
4. **Joined stations:** the list holds platforms of the stop's own station piece. Platforms on the other piece are clicked as today. The save format has room for them.
5. **T-8169's gray symbols and the station panel's picture are their own landing** (last section). `line_platform_users` walks every line's whole route [R]; running it for every line after every edit would bring edit time back.
6. **New refusal:** at a Terminal, a click on a platform is refused where no crossover fits. The hover says so before the click. Approved in the design.
7. **Landing 3 isn't published without 6 either.** From 3 until 5 a new line's end at a Terminal uses one platform until A is clicked, where today it takes the second by itself. Landings 1 and 2 change nothing a player sees and can go out at any time.
8. Ends whose trains turn **past** the station keep today's buttons and one platform until step 2.

## Model
**Invariant: a line's last stop holds the list of platforms its trains turn back on. The buttons, router, crossovers, capacity, riders' marks and drawn trains all read that list, and one finder says whether trains can get in and out of each.**

Nothing simpler works: "one platform or any" (today) can't say three of six. Running today's pair finder once per platform fails because `throat_walk` follows one pair of tracks, and on her 7 tracks two neighbours reach the same track of the double, where a pair ends.

- **Stored:** `RunStop` gets `lit: u16`, one bit per track key (keys are under `MAX_TRACKS` = 16 [R]); it stays `Copy`. `0` = no list: one platform, `place`, as today. Otherwise `place` is the lit platform the line's route comes in on. `Pin::Any` goes; `Pin` is Auto or Pinned, and a click makes it Pinned. `settle_auto` writes `place` on a stop that is Auto or has a list, and leaves the list alone, but for the case under Router.
- **A list belongs to its station.** Whatever gives a stop another `node`, or blanks its `place`, clears `lit`; whatever sets another `place` at the same station keeps `lit` only if that platform is in it. Do it in one
  `RunStop` method that all of them call, and check it in test builds: `lit` is 0, or `place` is set and in it (an old A, every bit set, passes once it has a place). The compiler won't find these, since `..*rs` and plain field
  writes carry `lit` along [R]: `wasm/stopchip.rs#set_stop_pick` (two: one with `..*rs`, one full literal), `runs.rs` near 385, 660, 979 and 1011 (`settle_auto`), `net/cycle.rs#without_plats`, `wasm/platforms.rs#pin_with_twin`,
  `wasm/onetrack.rs` near 263, `passing.rs` near 202. `wasm/copy.rs` near 376 rightly keeps it: the same station under a new number.
- **Only a turning end has a list.** `Circuit::of` and `Circuit::stood` clear `lit` on every stop but the first and last of each lap, so a line drawn on past its old end leaves nothing behind. A circuit can't tell a balloon from a circle (`joined` is false for both [R]), so they never clear a closed lap's ends; `fit_kind`, which knows the kind, clears them on a circle. The shared end stays one stop: `join` and `runs_of` already copy the whole `RunStop` [R].
- **Router:** `Stand.pinned` carries the list; `stand_on` accepts any lit platform; the quickest one becomes `place` in `settle_auto`. If an Auto end's list leaves no route, `route_cycle_in` tries once more without it (only where the search has no time limit), and `settle_auto` then clears it. A Pinned list holds, like any set stop.
- **A blueprint Terminal switched off** (`set_station_upgrade`) clears the lists there: only `place` stays lit, in the same edit.
- **Later steps:** the list is on the stop, not on "an end", and the finder takes (station, tracks, way in, way out).

## Finder: `Network::platform_ways(station, tracks, way in, way out, view)` (new, `net/turn_end.rs`)
For each platform track asked for: one search outward from the station on the side trains arrive, over `linked_ends_at`, ignoring one-way directions. It stops at 450 m or `WALK_LEGS` (16) stretches, whichever is first, or at the line's own turning crossover if that is farther. **Way in** = where it first meets the arriving path; **way out** = where it first meets the leaving path; fewest crossovers, then shortest. Crossovers are ordinary pieces to it, so ones the player placed count the same.
- **`view`** (`net.rs` `View`) says which track, platforms and crossovers count, as `throat_walk` takes it today. `end_turn` asks with the line's own (`View::of_built`), so a running line never turns over blueprint track (R94). Only where that finds nothing does it ask `View::Planned`: a way there means the platform is waiting for construction, and no reason is given, as now.
- Replaces in landing 2, called only by `end_turn` [R]: `throat_scissors`, `throat_branch`, `alt_steps`, `build_alt_way`. In landing 6, still called by D2's code until then: `turn_need`, `throat_crossover`, `other_platform_slot` (but for old saves).
- `EndTurn.alt` becomes `alts: Vec<EndAlt>` (key, track, way in, way out); `places()` = 1 + `alts.len()`; `EndWhy::Set` goes in landing 3. Without a Terminal `alts` is empty (E30).

## Crossovers: `lay_lit_turns` (new, `wasm/turns.rs`), in the place of `ensure_terminal_scissors`
1. Ask the finder about the lit platforms. All have a way in and out: lay nothing.
2. Else walk the lacking platforms' tracks outward to the first stretch where each has come onto the arriving or the leaving track. There `lay_turn` lays only the direction that is missing; the second direction goes across the first as an X (`lay_alongside`). Ask again.
3. For each platform still lacking, nearest first: `lay_turn` between it and the nearest platform that works, starting at the platform.
4. Still lacking: a click is undone and refused with the reason; after any other edit the platform stays lit, unused, and the end says why.

**No room or missing:** `leg_has_room` stays (the check is right that `EndWhy` needs it) and takes the start as an argument in place of `arrival_start`. Steps 2 and 3 list what they try, (tracks, start, direction), in one function `turn_tries` (new, `net/turn_end.rs`), read by the laying and by `end_turn`. A direction where `leg_has_room` fails on every try is `NoRoom`; otherwise `MissingCrossover`. Asked only where a lit platform has no way, as today.

**Automatic crossovers switched off** (Settings): nothing is laid unasked. A click that needs one becomes an offer with its price (`set_offer`, `NeedCrossovers`), as other clicks do now; the offer holds the crossovers these steps laid in the sketch (`Laid::specs`). Landing 4 does the same with today's laying. The case to build for: the line already has a route on its lit platform, so `run_line_turnbacks_core` with crossovers off commits at once and never asks [R]; it must first ask whether the clicked platform has a way in and out, and return the offer if not.

**Order:** as `lay_line` has it today: a line with a path gets this before D1's `lay_input`, a new line after it. So for a new line D1 may first put a crossover beside the platform (R80), then this lays another on the double, and `lay_used` keeps the first because the line's route still runs over it [I]. So add to `lay_used`: where one edit laid both for an end, lay again without D1's, and keep it off unless the line loses its route or takes over 20 s longer. That is D1's own test: one more laying, only in that edit.

**Lays more than needed:** four or more tracks running side by side for over 450 m (one crossover per platform); two groups of tracks that join the double at different places. **Finds none:** a junction, station, curve or slope closer than one crossover's length; a spot where the player deleted the game's crossover (`on_dropped`). The player sees "No room for a turnback crossover at {station}." on the hover, and nothing is laid.

**If D2 goes, at an ordinary two-platform Terminal on a double:** nothing changes with both platforms lit: one direction in, one out, so the same X. With one platform lit, no X is laid any more, only what the line's own turn needs. Built crossovers stay; blueprint ones no line uses go at the next edit there, as now.

## Her case: two lines, a double into 7 tracks (top 4 one way, bottom 3 the other)
`bundle_widen` joins every new track to the nearest track of the double [R], so tracks 1-4 meet the arriving track and 5-7 the leaving one [I: which group is which].
1. **Red gets its last stop.** All platforms are free. It gets the pair with the platform its quickest route takes, say 3 and 4. Both have a way in; neither has a way out. Their tracks come together on the double, so one crossover goes there. If D1 first laid its own beside the platform, that one comes off again.
2. **Blue.** Free pairs are 1-2, 5-6, 6-7. 1-2 works with that crossover already, so it wins. Nothing new is laid.
3. **Blue clicks 6:** it has a way out and no way in. The click lays the other direction across the first, with its price as now. Now all seven work.
4. **Any further click** by either line lays nothing. Clicking 1 and 2 off leaves blue on 6. Red never moves.
5. **If the double starts over 450 m out,** or has no room for a crossover before the merge, step 3 of the laying applies: a crossover beside each such platform, or the refusal.

## Default for a new stop: `pick_free_platforms` (new, `wasm/platforms.rs`)
- **When:** only where the edit gives the line a turning end at a station where it had none and the player didn't click a platform there, or for never-clicked ends when a Terminal is bought. Never while loading, building service or placing a platform, so T-7432 holds.
- **Choice:** two platforms next to each other, by: fewest other lines stopping or passing (`rail_lines_at` for that station only), then fewest ways lacking, then sharing an island (`island_slots`), then nearest the quickest route's platform. Accept if the round trip is at most 60 s over the quickest (`route_cycle_under` with that limit); try three pairs at most, else the quickest platform and the best one beside it.
- **Without a Terminal:** one platform by the same order; `lit` is written only if it isn't the one the quickest route takes.
- **Where it is called:** once the line has a route, before anything is laid for its platforms: in `lay_edit`, and, with automatic crossovers off, where `lay_edit` never runs [R]: `run_line_turnbacks_core`'s other branch (beside `cycle_on_track`) and the end of `apply_offer_inner`. With them off only platforms that already have a way in and out can be picked: a second one if there is one, else one. `set_station_upgrade` asks for a bought Terminal before its `turnbacks_enabled` check, for the same reason.
- A pair lists as Auto. The finder runs once per platform (16 at most).

## Clicks: `wasm/platforms.rs#plan_click`
- **At a Terminal's turning end,** before the one-way check: not lit adds the bit, lit removes it, the only lit one removes the stop. Nothing else on the line changes. Same with Exact stops.
- **At a turning end without a Terminal,** before the one-way check: the click moves the stop, as `move_visit` does now, onto one-way track too. With Exact stops this holds for an automatic end; a picked one stays and the click adds (Say first 3).
- **Signs:** one per platform on the arrival side, the turn back sign on every platform whatever its track's direction, with or without a Terminal. Today's arrows stay where a click adds a stop: while the list's + is on (`stopRowAdd`), and in the Exact case above.
- **Hover's second line** without a Terminal: shown on platforms that aren't lit where the end's reason is `EndWhy::NoTerminal`, which the app already gets. So never at a tram stop, as the game doesn't offer one there [R]. `reach_row`'s fields don't change.
- **Hover where no crossover fits:** today every such refusal comes out as `PlatReach::NoRoute`, "issues.linePath" [R]. Add `PlatReach::NoRoom` (code 4), give it for `Issue::NoRoomForCrossovers` in `reach_of`, and let `stopMarkers.ts#platWhy` say `issues.noRoomForTurnback` for it.

## Save
`LRS1` flag 32 gets a real count and (station, slot) pairs, lit platforms in slot order; the format has the room and always wrote 0 [R]. Flag 4 (picked) is read whether or not flag 32 is set. New `save-levels/T-7911.level` and `LIT_LEVEL`. A save below it is converted once, after its lines have routes (right after `build_old_returns()` and before `rebuild_service()`, `wasm/saves.rs`; 0.4 saves get their return routes only there [R]): each Auto end, and each end with a list, gets the platforms its trains used: at a Terminal its own and the old second one, if the finder reaches it. An end that used one platform gets no list.
- **An old A** (flag 32, count 0) is read as a list with every bit set. It means what A meant, any platform, so the route search and mending while loading behave as before. Read it with `side = EXACT_ONLY`: a list must not hold a broken old end to its saved side, which A never did. `settle_auto` runs first (`world/load.rs`) and pins an exact line's end, but leaves the list, so the conversion still finds it. Nothing else can have written a list below `LIT_LEVEL`, so any list there is an old A. No side record is needed (the check suggested one in `load_table`).
- **A broken line** has no platform of its own: its old A becomes every platform on that side, and it settles when the line runs.
- No crossover is laid and no route changes, so lines keep running (goal Saves 1). Pasted lines take the list through `filter_map`; `world/remap.rs` maps `lit` beside `place` through `stop_place`.

## Capacity and trains
- **`capacity.rs#turn_at`, `build_nodes`:** the mask is all usable lit platforms. Today: one limit for the whole station and one per distinct set. Missing: lines on {1,2} and {2,3} are never held to three platforms together. Add one limit for the union of each group of overlapping sets.
- **The X gets no limit of its own** (track lead, 12-28, after landing 2's builder found that nothing counts it: one line's moves there share a track end, so `moves_cross` never pairs them). The track before it is the limit: every train that turns there arrives on one track and leaves on one, and a track in one direction takes a train per 70 s + v / 0.6 (docs 6.2): 41 an hour at 40 km/h, 34 at 80, 27 at about 130 (the builder's 132 and 128 s) [R]. So with many platforms lit the limit moves from the platforms to that track, and the full mark names the track.
  - The lie: on slow track up to 41 trains an hour pass an X that would take about 30 if it were counted as the game counts a junction (120 s, `CONFLICT_S`). Counting it would also lower the limit of terminals in today's games where several lines share an X, for a difference few players reach.
  - Landing 3's test, in her 7 track case: the line's limit is the arriving track's, not the station's.
- `spacing.rs#end_room` works with any number; the read of `ends[..].alt` near 705 takes the farthest of `alts`. `tripkey.rs` gives an end's places 8 bits [R]: enough.
- **Who gives a train its platform:** `assignBays` in the app. It keeps "own or other" per line in a table lines share, so two lines' "other" can be different platforms. It becomes the real track key: own if free within 30 s, else any free lit one, else the first to be free. `trainGuard` compares those keys.
- **Riders:** T-8157's `Run::stands` gives the route's own platform. `service/build.rs#rail_line` also folds in the end's other lit platforms: boarding is closed only if it is closed at all of them.

## Partners at a line's end: each goes, but the last
| Place | |
|---|---|
| `net/turn_end.rs` `other_platform_slot`, `turn_need`, throat finders | go: the finder |
| `TurnNeed` | stays: two tracks named by the caller; `at` never asks for a partner [R] |
| `xo_room.rs` `throat_walk`, `spot_beside`, `leg_has_room` | the first two stay: `turn_has_spot` asks them about two named tracks for D1. `leg_has_room` stays for `NoRoom`, asked with a start |
| `wasm/turns.rs` `line_turns` (also read by `wasm/crossovers.rs` and `wasm/links.rs#crossovers_brought`: "does this line turn at a Terminal here"), `cycle_has_terminal_scissors`, `ensure_terminal_scissors`, `built_first_scissors`, `line_scissors_in`, `needed_crossovers` | read the finder's ways: "crossovers a line uses" = on its route or on a lit platform's way |
| `wasm/crossovers.rs` `alt_ends_in`, `plan_terminal_scissors_ops` | loop over `alts`; lay for the lit list |
| `capacity.rs` `turn_at` (`1 - side`) | goes: the key is in the list |
| App: `BAY_OTHER`, `spreads`, `walkIn/Out[own, other]`, `lineTails` kinds | go: platform number |
| `runrows.rs` `mirrors`, `pair` | stay: how a double's two directions are drawn |
| `save/migrate_runs.rs` | stays, and takes `other_platform_slot`: only to know what an old save's trains used |

**Partners elsewhere, untouched:** which track a line returns on along a double (`compile.rs`, `perdir.rs`), track pairs and their directions (`tracks.rs`, `addtrack.rs`, `wasm/oneway.rs`), and drawing a double as one stroke (`runrows.rs`, `polylines.rs`, `snapshot.rs`). `track_partner` in `net/conns.rs` and `facing_island_partner` are other things with the same word.

## One line each
Trams: as trains, wherever the stop can take the upgrade. Ferries, buses: untouched. Circles: no end, no list. Balloons: the shared stop holds the list; `share_ends` copies it. Exact lines: same clicks, one number and row; every end is set. Single track ending in two platform tracks: the finder reaches both with no crossover. One-track station: one platform. Waypoints: no change, they have no platforms.

## What the player will see, by landing (each leaves the game working; publish none of 3, 4 and 5 without 6)
| | What | Player sees | Min |
|---|---|---|---|
| 1 | App: bays, tails, guard by platform number, any count | nothing | 80 |
| 2 | Finder, `alts` list, capacity union; the sim still picks the second platform as today | nothing | 85 |
| 3 | `lit`, save level, conversion, `Pin::Any` gone; the A button writes the list | A no longer moves a line to other platforms; until 5, a new end uses one platform until A is clicked | 80 |
| 4 | Signs, clicks, hovers; A and Pick platforms go | the design, but for crossovers and default | 75 |
| 5 | Default pair, on both settings; Terminal bought from the panel | new lines take free platforms | 70 |
| 6 | `lay_lit_turns`; D2 and its code go | crossovers once per throat | 85 |

**Order:** 2 after 1 (both change `line_run_rows`) and after T-8157; the rest one after another.
**Laying as its own landing: yes.** Landing 4 uses every crossover there, whoever placed it; for the rest it calls today's code with (own platform, clicked platform) in place of the partner. Until 6, a player would notice crossovers beside single platforms, or "no room" where one X on the double would do.
Builders: 1 Gemini Neon; 2, 3 and 6 Claude Opus (quiet wrong answers); 4 and 5 Neon. Sizes compared with T-7086 (+353/-175), T-7000 (+209/-118), T-7404 (+295/-159) in `notes/landings.jsonl`.

## Edit time and derived state
Per edited line: the finder once per lit platform beyond the first, 450 m and 16 stretches each; no search of the network. Default: up to four bounded route searches, only in the edit that makes a new end. Laying: only where the finder comes back empty. Load: conversion once per old save. Landings 2, 5 and 6 run `edit-work.mjs` typical, then big, against master; if routes searched per edit rises for edits that make no new end, stop and report. **Derived state: none new;** `alts` is rebuilt with the service, like `alt`.

## Player text (old -> new; the design's hover table is approved)
- `stopMarkers.anyLetter`, `anyPlatform`, `anyOn`, `anyOff`, `exactStops.anyTip`, `toolNotes.platforms`, `endWhy.set`: removed.
- New `stopMarkers.turnOn` "Allow {line} to turn back at this platform", `turnOff` "Disallow {line} from turning back at this platform", `needsTerminal` "Build a terminal to use more than one platform". Reused: "Move the stop to this platform", "Remove the stop at this platform", "No room for a turnback crossover at {station}."
- To review: `endWhy.noRoom` "No room to fit a crossover, so trains turn back on one platform." -> "No room to fit a crossover, so trains turn back on fewer platforms."; `upgrades.terminalMissingCrossover` "A crossover is missing, so trains turn back on one platform." -> "A crossover is missing, so trains turn back on fewer platforms."
- Changelog (landing 4, area track): "at a terminal, click the platforms a line turns back on, as many as you like".
- Rule rows: R93 and R67 as in the calls above; E30, R71, R48 and the lean as approved; D1 as above; D2 goes (one row fewer, goal Track 8); R80 and E7 unchanged. Also `docs/track-and-service.md` (crossovers, Terminal, "Why an end uses one platform"), `docs/ui-building.md` "Pick platforms", `wiki/line-capacity.md` "Turning".

**Not asked for, left out:** advice at a full Terminal with unlit platforms ("Try: let trains turn back on more platforms").

## Deletes
`Pin::Any`, `ANY_PLACE`, `OpenEnd`, `open_end`'s A half, `end_platform_set`, `EndWhy::Set`, the finders above, `EndAlt.legs`, `line_turns`, `ensure_terminal_scissors`, `cycle_has_terminal_scissors`, `platformButtons` and its saved setting, `openEndText`, `BAY_OTHER`, `spreads` flags. No old path stays beside the new one.

## Tests whose result changes (each needs approval)
| Test | Old -> new |
|---|---|
| `plats_tests` `t6901_any_marks_the_platforms_it_uses`, `t6543_exact_end_uses_all_turning_room`, `t6543_normal_end_clears_pick_then_removes`, `t6543_only_turning_ends_with_extra_room`, `t6902_any_end_turns_from_the_quicker_side` | A lit, one click pins -> both platforms lit, a click takes one off, the last removes the stop. Rewrite in place |
| `plats_tests` `t7908_a_switch_leaves_ends_open`; `runs_tests` near 1348; `stop_edit_tests` `t7165_removal_keeps_two_platforms_of_one_station`; `vias_tests` near 1130; `mend_tests` 1282, 1367 | `Pin::Any` -> a list of two, Pinned on exact lines |
| `crossover_tests` `t6200_a_set_end_keeps_its_platform_at_a_terminal`, `t7000_a_terminal_missing_a_leg...` | `EndWhy::Set` -> one lit, no reason; the `end_platform_set` asserts go |
| `turns_tests` `t6215_a_terminal_x_takes_the_partner_track` | goes with `other_platform_slot`; becomes: any two of four platforms lit get their crossovers |
| `t5462`, `t6973` (two), `t7006`; `capacity` `t7000_quad_end...`, `t6542` | same results expected; the quads may pick a neighbour, not the partner, for a new end [I] |
| `answer_tests` `t7326_running_terminal_x_keeps_second_platform_past_blueprint_station`, `t7227_one_drawn_leg_gets_its_x` | `alt.legs` -> the crossover the line itself turns over, one of two at the same two nodes; same result (landing 2; the platform's ways have one crossover in the first, none in the second, whose line goes in and out over one leg) |
| `t6973` and `t7006` (`crossover_tests`), `t7447_a_crossover_at_a_dead_end_gets_its_x` (`turns_tests`), `terminal_bought_over_a_drawn_leg_makes_its_junctions_real` (`answer_tests`) | `throat_crossover` and `line_turns` -> `platform_ways`; same result (landing 6) |
| `stop_edit_tests` `t6966_ghost_rows_are_the_clicks_rows`, `t7163_stop_click_reports_new_reversal_tier` | the filter that skips A's row goes; same result (landing 4) |
| `stopCircleLayout.test.ts` | its checks of A's circle go; the rest stays |
| `curvedTerminus.test.ts`, `clockBays.test.ts`, `networkEval.test.ts` | own/other codes -> platform numbers |

The `t7165` tests in `plats_tests` stay as they are: they have no Terminal. New cases go into those tests, so the count doesn't rise: her 7 tracks into `t7006` (copy its fan; if it doesn't reproduce in 2 runs, stop and report the shape), overlapping sets into `t6542`.
**Done:** `agent_cargo.py test --full`; `npm run check --prefix trainworld/app`; landings 1, 4, 5: one `play.mjs` run with a screenshot of two lines at a 6 platform Terminal; landing 3: the held saves load with every line running and the same trains per line as master; `gates.mjs --change feature`.

## Production files
trainworld/sim/src/track/net/turn_end.rs#*, trainworld/sim/src/track/capacity.rs#turn_at#build_nodes, trainworld/sim/src/track/spacing.rs#*, trainworld/sim/src/track/service.rs#end_places, trainworld/sim/src/track/service/build.rs#rail_line, trainworld/sim/src/track/wasm/crossovers.rs#alt_ends_in, trainworld/sim/src/track/wasm/platpic.rs#station_rows, trainworld/sim/src/track/wasm/polylines.rs#*, trainworld/sim/src/track/wasm/runrows.rs#line_run_rows

## Files of the later landings (each moves up to the block above when it starts)
3: trainworld/sim/src/track/net/turn_end.rs#EndWhy (`Set` goes, the other codes keep their numbers: `MissingCrossover` 4, `NoRoom` 5), trainworld/sim/src/track/runs.rs#*, trainworld/sim/src/track/circuit.rs#of#stood#join, trainworld/sim/src/track/ring.rs#*, trainworld/sim/src/track/net/cycle.rs#route_cycle_in#without_plats, trainworld/sim/src/track/save.rs#*, trainworld/sim/src/track/save/blocks/late.rs#write_lrs1#read_lrs1, trainworld/sim/src/track/save/migrate_runs.rs#*, trainworld/sim/src/track/wasm/saves.rs#*, trainworld/sim/src/track/world/remap.rs#*, trainworld/sim/src/track/wasm/platforms.rs#*, trainworld/sim/src/track/wasm/upgrades.rs#set_station_upgrade, trainworld/sim/save-levels/T-7911.level (new), trainworld/sim/src/track/net/edit.rs#fit_kind, trainworld/sim/src/track/wasm/stopchip.rs#set_stop_pick, trainworld/sim/src/track/wasm/onetrack.rs#*, trainworld/sim/src/track/passing.rs#*
4: trainworld/sim/src/track/wasm/platforms.rs#plan_click#line_platforms#station_platforms, trainworld/app/src/map/stopMarkers.ts#*, trainworld/app/src/map/stopCircleLayout.ts#*, trainworld/app/src/map/lineTool.ts#platformStop, trainworld/app/src/ui/ToolNotes.tsx#*, trainworld/app/src/ui/inspector/ExactStops.tsx#*, trainworld/app/src/game/ui.ts#platformButtons, trainworld/app/src/game/endWhy.ts#*, trainworld/app/src/i18n/messages/en.json#*, trainworld/sim/src/track/wasm/crossovers.rs#run_line_turnbacks_core, trainworld/sim/src/track/wasm/platforms.rs#PlatReach#reach_of
5: trainworld/sim/src/track/wasm/platforms.rs#pick_free_platforms (new), trainworld/sim/src/track/wasm/turns.rs#lay_edit, trainworld/sim/src/track/wasm/crossovers.rs#plan_terminal_scissors_ops#run_line_turnbacks_core#apply_offer_inner, trainworld/sim/src/track/wasm/upgrades.rs#set_station_upgrade
6: trainworld/sim/src/track/wasm/turns.rs#*, trainworld/sim/src/track/net/turn_end.rs#*, trainworld/sim/src/track/net/xo_room.rs#leg_has_room#spot_beside, trainworld/sim/src/track/wasm/links.rs#crossovers_brought, trainworld/sim/src/track/wasm/crossovers.rs#plan_terminal_scissors_ops, trainworld/docs/track-rules.md

## T-8169, after landing 4
Other lines' symbols for every line while editing stops: `line_platform_users` drops its exact-only check and takes the stations on screen, using `rail_lines_at` and `through_places` (each route walked once) in place of the loop over all lines. The station panel's Platforms picture for joined stations goes with it. About 60 min.

VERDICT: simplest
edit time ok (to be shown by the counts above in landings 2, 5 and 6)
derived state: none
visible: landing 4 on
goals: none further away; Track 6 and 8 come nearer
gaps: platforms on a joined station's other piece; lines that turn past the station (step 2); more crossovers than needed where tracks run side by side for over 450 m
