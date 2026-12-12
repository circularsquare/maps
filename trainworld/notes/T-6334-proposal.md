# T-6334: track rules pass, plainer wording and trims (proposal, 12-12)

## For Anita

- I read all 95 rows of the track rules page. 36 stay as they are, 57 get plainer wording, 2 fold into another row, none are deleted outright.
- No rule changes what it means. Every change is wording, or moving a row's code references onto the row it folds into.
- The biggest change: the words "run 0" and "run 1" go. Rows say "outward trip" and "return trip" instead, and "cycle" becomes "round trip".
- Other internal words go too: slot (now "place in the stop order"), hop, throat, ghost (now "preview"), node at track joints (now "joint").
- Folded: R7 (how a cut or a join keeps the drawn rails still) goes into R3, "nothing moves a placed rail". R40 (where a train stands) goes into R24.
- R50 (the row you couldn't follow) becomes two short rows. R50: which trip a one-way station goes on. New R75: adding a stop never moves another stop to the other trip.
- E26 (old rings that can't run both ways) also becomes two rows, since it said two things. The new one is R76.
- The 12-10 pass already folded 8 rows, so there was little left to cut. Most rows each say one thing a player can run into.
- The word list at the top loses two unused words (hop, throat). It gains joint, round trip, one-way station and node.
- Meaning changes that need your OK: none.

## Table

Text marked *(new)* is a row that doesn't exist yet. Every new or reworded row was run through the table check
(`checks/track-rules.mjs`, at most 30 words, one sentence, at most one condition) and passes. A row that takes in
another keeps both rows' Code and Check links. Nothing here is MEANING.

### Track placement, offsets and spread

| Row | Decision | New text, or where it goes and why |
|---|---|---|
| R1 | KEEP | |
| R2 | REWORD | A piece holds from one to 16 tracks. (`MAX_TRACKS` is 16) |
| R3 | KEEP | Text unchanged; takes R7's Code and Check links. |
| R4 | REWORD | A track's drawn path comes only from its own saved shape and sideways offsets, never from other tracks. |
| R5 | REWORD | A new track, and its preview even when refused, starts exactly at the clicked end and ends exactly on the drawn rail it joins, whatever its direction. |
| R6 | REWORD | A new track tapers sideways between where its two ends sit, else shifts sideways, else is refused; a single between two off-centre ends tapers over its whole length. |
| R7 | MERGE into R3 | It is how R3 holds through a cut or a join (the saved shape is cut or joined exactly). R3's "nothing moves a placed rail except..." already says the outcome. The 1 mm grid detail stays in `geom.rs`. No meaning change. Code comments citing R7 (`wasm/route.rs` near line 2538, `wasm/offset_tests.rs` near line 2244) then say R3. |
| R8 | REWORD | A station's spread is worked out again only when its platforms or track count change, a new track carries on from its moved tracks, or an older save loads. |
| R66 | REWORD | Drawing fewer tracks off a station's end (a double off a quad) carries that many on one to one and ends the rest, never with turnouts or a refusal. |
| R59 | REWORD | A turnout inside a station's spread is refused unless it is part of a crossover; this limit is to be lifted after 0.5 (T-6121). (The rule is true now. "target:" read as "not true yet", so it goes.) |
| E29 | REWORD, and move here under R59 (its parent; it now sits among the turnback rows) | A branch drawn from track where a station's tracks bend apart is laid just past the bend. |
| R72 | REWORD | A track crossing a station's spread on the same level gets flat crossings and never stops the spread; only a crossing at the platforms themselves is refused. |
| E16 | KEEP | |
| R70 | REWORD | A single drawn without corners alongside a piece, from one end of the piece to the other, becomes one more track of it, on the side its ends are on. |

### Switches, crossings and levels

| Row | Decision | New text, or where it goes and why |
|---|---|---|
| R9 | REWORD | Tracks meet end to end at joints, and a train passes from one track to another only by a connection (a switch) stored at that joint. |
| R10 | KEEP | |
| R11 | KEEP | |
| R12 | KEEP | (Close to R3, but it's short and tells a player that setting a direction is safe.) |
| R69 | REWORD | A branch drawn off a wider piece joins the neighbouring tracks the pointer picks, any pair of them, the same as when drawing off its end (her 12-11). |
| R68 | KEEP | |
| R55 | REWORD | A track's direction is set by the player or automatic: an automatic single follows its ends, and automatic track in a double or wider keeps its laid direction. (The "exact stop opens it (D5)" clause is dropped: D5 says it in full. R55 keeps all its links.) |
| D5 | REWORD | Clicking an exact line's stop against an automatic track's direction lets trains run that way too until no line needs it; only the arrow tool sets a direction (Anita 12-10). |
| R65 | REWORD | Making a two-way track one way gives it the direction its one-way neighbours agree on, else one direction along the whole stretch, its automatic one first. (The last fallback, "a-to-b", is the piece's stored end order; the code says it.) |
| R57 | REWORD | Drawing two or more tracks onto the ends of several side-by-side pieces joins them one to one in side-to-side order, lined up on the track end under the pointer. |
| R58 | REWORD | At a non-station joint with track on both sides, a joined track end or one-way single that no train can use either way gets the converging or diverging badge. |
| R61 | REWORD | For capacity, a single track is shared by both directions only where trains run on it both ways, whatever direction it is set to. |
| R13 | REWORD | Every crossover mark is a crossover piece the player can delete; at a joint, tracks pair up in order, fanning out without crossings where the wider piece ends. |

### Stations and platforms

| Row | Decision | New text, or where it goes and why |
|---|---|---|
| R14 | KEEP | |
| R15 | KEEP | |
| R16 | KEEP | |
| R17 | KEEP | |
| R41 | REWORD | A platform may run across a joint where all its tracks carry straight on into one piece of the same kind, both built or both planned. |
| R42 | KEEP | Code cell: "(bare-end and node stations until T-5861)" is stale; T-5861 closed 12-10. Drop "until T-5861", or the whole bracket if `unjoin_near` now serves every station. |
| R43 | KEEP | |
| E14 | KEEP | (T-6315 is changing it now; theirs wins.) |
| E15 | REWORD | A click over another station's platform adds platforms to that station, lined up with its middle. |
| R54 | REWORD | A station on a joint keeps all its platforms on one piece, its home, whatever track counts the pieces there have. |
| R60 | REWORD | Reshaping or joining track never moves a platform to the other side of its track. (The old second half, "only joining pieces that run opposite ways swaps sides", is the saved left/right label flipping so the platform stays put: `TrackRemap::platform` swaps `face` on a flip.) |

### Line routing, cycles and stops

| Row | Decision | New text, or where it goes and why |
|---|---|---|
| R18 | REWORD | A line's stops are kept as two lists, the outward trip and the return trip, and each stop names a station, a single track and the side it arrives from. ("side" is `RunStop.side`, the arrival side.) |
| R19 | REWORD | An out-and-back line is an editor shortcut: its return trip is written as the outward trip's stops in reverse. |
| R21 | REWORD | One search finds each line's quickest full round trip in seconds (running, standing at stops, turning back and the prices above), and the line saves it once. |
| R22 | REWORD | Each end of a line that isn't a loop is one stop shared by both trips: the trip arriving there holds the player's pick and the trip leaving copies it. |
| R48 | REWORD | Once an exact line has been routed, every stop on it is set, and opening or turning its loop keeps the return trip's set stops. |
| R49 | REWORD | A stop the player sets to one way stays on its trip until the player sets it both ways or it becomes an end. |
| R50 | REWORD (split into R50 and R75; T-6283's row) | R50: A one-way station goes on the trip that passes it: on the line's current route after a load or track edit, else on the quickest route through the other stops. R50 keeps its Code and Check. ("after a load or track edit" is R50's old "when given", named from notes/T-6283-plan.md: the callers that pass a route are load, track edits and `resplit`.) |
| R75 *(new)* | from R50 | A stop edit moves no other stop to the other trip, and a former end stays on the outward trip; the return trip may stop there too. Kind: rule. Code: `runs.rs` `autofill_in` (target: T-6283). Check: (target: T-6283). ("The stops already on the line keep their order" is R47's, so it isn't repeated.) |
| E23 | REWORD | A one-way station the line passes on neither trip goes on whichever trip makes the round trip quicker; fewer reversals only break a tie. |
| R44 | REWORD | An Auto stop whose station can't serve one trip's direction uses another station of its complex, the one used before if it can, else the nearest, else skips that trip. |
| R45 | KEEP | ("node" is now in the word list.) |
| D4 | REWORD | A clicked stop goes in the quickest place in the stop order, on the quickest platform; ties go after the last stop, then where stops are closest together, then outward. ("every one priced" goes: "quickest" already says every place is compared.) |
| R47 | KEEP | |
| R51 | KEEP | |
| E17 | REWORD | A tap on a node one of the line's trips already stands at takes the stop out. |
| E18 | REWORD | At a stop trains pass through, a tap on a node serving only the return trip's direction makes it the return trip's stand-in. |
| R24 | REWORD (takes R40) | A train stops only at a platform serving the track and direction it arrives on, and stands on that platform's track. Gains R40's Code (`net/paths.rs` `start_stand`, `arrive_stand`) and Check (I5). |
| R25 | KEEP | |
| R52 | REWORD | When a reorder reverses the stops around a one-way waypoint, the waypoint moves to the trip that passes it the right way, else the reorder is refused. |
| R53 | REWORD | A waypoint goes between whichever neighbouring stops or waypoints make the round trip quickest; on double track, ties go to the outward trip. |
| R26 | KEEP | |
| E5 | KEEP | |
| D3 | KEEP | |
| E10 | REWORD | When an exact loop is routed again, it never reverses partway more often than the lap the player gave it, where such a lap exists. |
| E9 | REWORD | A loop set one way, or a balloon, runs one lap with every stop on the outward trip (balloons until T-5723). |
| R62 | REWORD | Closing a loop on existing track that trains can run around only one way sets the line One way, even if a new crossover would allow the other way. |
| E20 | REWORD | The game moves a stop between the outward and return trips only where the round trip then takes no longer. |
| R56 | KEEP | |
| R67 | REWORD | Clicking another platform of a station the line stops at moves the stop there, unless the line already passes that platform in that direction without stopping, which adds a stop. |
| R71 | REWORD | On an exact line, every stop the round trip makes, both laps of a two-way ring included, is one numbered row, and each lit platform circle shows its stops' numbers. |

### Turnbacks and auto-laid crossovers

| Row | Decision | New text, or where it goes and why |
|---|---|---|
| R74 | REWORD | Where a station's tracks meet a different track count and two or more carry on, they reach far enough past the platform to lay a crossover for turning back. |
| R27 | KEEP | (I couldn't tell what "a turn point an end stop lends" is in plain words; see the notes at the end.) |
| R28 | KEEP | |
| R29 | KEEP | (R27's list already leaves waypoints out, but a spot a train length past a switch can be a waypoint, so R29 still says something.) |
| R31 | KEEP | |
| D1 | KEEP | |
| R73 | REWORD | A train running against its track's direction goes at most 40 km/h once it is more than 450 m from where it turns back. |
| D6 | KEEP | T-6299 is rewriting it now. Its Code and Check say "not built" with no target, which the page intro rules out: give them "(target: T-6299)". |
| D2 | REWORD | A Terminal station always gets a scissors crossover on its arrival side, across the arrival track and its partner, whatever the line's route needs. |
| R63 | KEEP | |
| R64 | REWORD | Removing a crossover the game proposed is refused when the line ran before and would stop running after. |
| E28 | REWORD | A Terminal scissors leg the player removed is never laid again, and neither leg goes back at that spot if the scissors are relaid. |
| E29 | moved | To the first section, under R59 (see there). |
| E30 | REWORD | A train turning back at a stop whose platform the player set turns on that platform only, at a Terminal too; the Terminal still gets its scissors. |
| E31 | REWORD (T-6315's row; theirs wins if it changes) | Lengthening or shortening a platform that ends at a loose track end keeps that end where it is and moves the other end along the track. Code and Check say "not built" with no target: give them "(target: T-6315)". |
| E7 | KEEP | |
| E27 | KEEP | |

### Track edits under lines

| Row | Decision | New text, or where it goes and why |
|---|---|---|
| R32 | REWORD | A track edit is applied first, and lines it did not touch keep their saved route unchanged. |
| R33 | REWORD | A line the edit touched is routed again, or shown as broken and stops running when no round trip is left. |
| R34 | KEEP | |
| R35 | REWORD | Removing a stop, platform or station always succeeds, from every trip that stopped there, even if the line then stops running. |
| R36 | KEEP | |
| E25 | KEEP | |
| E26 | REWORD (split into E26 and R76; T-6332's row) | E26: A ring set both ways whose lap the other way can't be routed shows as broken and stays set both ways, except when an older save loads (R76). E26 keeps its Code and Check. ("NoLapBack" is the reason's code name; it goes.) |
| R76 *(new)* | from E26 | A ring set both ways that can't run the other way is set One way when an older save loads, as R62 does (her 12-12; target: T-6332). Kind: rule. Code and Check: (target: T-6332). (A rule row because the check allows only an R or D row as a parent.) |

### Drawing and stand points

| Row | Decision | New text, or where it goes and why |
|---|---|---|
| R37 | KEEP | |
| E19 | KEEP | |
| R38 | REWORD | A piece of several tracks is drawn exactly as that many single tracks at their true places, each one width per view, zoom and track kind. |
| R39 | REWORD | Lines sharing a track are drawn side by side, each one line stroke wide, around one shared middle at every point along the track. |
| R40 | MERGE into R24 | Same place, said twice: a train stands at a stop on its platform's track. R24's new text says it. No meaning change. |

Counts: 95 rows today. KEEP 36, REWORD 57 (R50 and E26 each split in two), MERGE 2 (R7, R40), DELETE 0. That leaves 95
rows: 2 folded in, R75 and R76 added.

## Headings and intro text

- **Page intro:** "Rows marked `(target: T-…)` become true when that task lands; every other row names code that exists
  today." ("stage" becomes "task". D6 and E31 get target markers, as listed in the table.)
- **Core principle:** KEEP.
- **Rule precedence (the four lines):** KEEP.
- **What the player set stays:** "where the line first ran" becomes "where the line was first routed". "by hand"
  becomes "manually". Drop "(target: T-6022)": T-6022 closed 12-10 and R25's checks cover it. Write the waypoint as its
  own sentence: "So does a waypoint: it stays on the route or the line shows as broken." Third price bullet: "Reversing
  costs the same partway as at an end: the line's turnaround time (`R28`)." Second bullet: "a track's way" becomes "a
  track's direction". Delete the closing "On a normal line a partway reversal is priced like any other turn and taken
  when it is quickest": it repeats the third bullet. Keep "Existing stops keep their order", adding "(`R47`)".
- **Part A, "Quickest slot":** the heading becomes "Quickest place (`D4`, Anita 2026-12-09)", and the sentence ends "here
  it goes where the round trip is quickest."
- **Part A, word list:** drop **Hop** and **Throat** (no row uses them after this pass). Replace **Run 0, run 1** with
  "**Outward trip, return trip**: the way out and the way back of a line's round trip (run 0 and run 1 in code)." **Lap**
  becomes "one time around a ring; a ring set both ways has a lap each way". Add "**Joint**: where pieces meet end to
  end." Add "**Round trip**: a line's whole route, out and back or once around, timed in seconds (`R21`)." Add "**One-way
  station**: a station whose platforms serve one direction only (`R17`)." Add "**Node** (of a station): one stopping place
  of a station; a station can have several." Keep the rest.
- **Part B intro:** "Each row is one plain sentence of at most 30 words with at most one condition, in the words of Part
  A; code names stay in the Code and Check columns. `exception to Rn` names the rule it changes." The paths sentence
  stays.
- **Track placement, offsets and spread:** "Laying track and station spreads".
- **Switches, crossings and levels:** "Switches, crossings, levels and direction" (R55, D5, R65 and R68 are direction rows).
- **Stations and platforms:** KEEP.
- **Line routing, cycles and stops:** "Line routes and stops".
- **Turnbacks and auto-laid crossovers:** "Turning back, and crossovers the game lays".
- **Track edits under lines:** "Track edits and the lines on them".
- **Drawing and stand points:** "Drawing" (R40 has moved to R24).
- **Part C:** KEEP.

## Notes for the orchestrator

- **Order of applying:** after T-6283 (R50, R75), T-6299 (D6), T-6315 (E14, E31) and T-6332 (E26, R76) land their rows.
  Take their text where it differs from this file, and run `node trainworld/checks/track-rules.mjs` afterwards. Today R50
  and E26 fail that check (92 and 51 words); the splits here fix both.
- **Unsure, worth a code reader's look before applying:**
  - R27's "a turn point an end stop lends": I couldn't put it in plain words. `platgoal.rs` `reachable_places` mentions
    stub turns' wrong-way last legs; I think it's the spot just past an end stop where a stub turn reverses.
  - R48's "turning its loop": kept as is. I couldn't tell if it means reversing the loop or making it turn back.
  - The word-list "Node" entry: from `perdir.rs` `stand_in` (`station_of(m)` groups several nodes into one station).
    If a station node is something narrower, R45, E17 and E18 need that word instead.
  - E29: "a station's curve" (`station_s`) read as where its tracks bend apart for the spread.
  - R60: I read the old second half as the saved label only. If joining opposite-way pieces really moves a platform
    across, then R60 is a MEANING change and goes to her.
- **Other R-numbers in code comments:** `wasm/route.rs` (~2538) and `wasm/offset_tests.rs` (~2244) cite R7, and may be
  older numbering anyway; `conns_tests.rs`, `oneway.rs`, `snapshot.rs` and `lines.rs` cite R12, which stays.
