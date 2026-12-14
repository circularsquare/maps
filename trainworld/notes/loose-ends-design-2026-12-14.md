# Showing where a route is broken: design, 2026-12-14

Anita, 12-14: "how might we highlight probable unintentional loose ends?" Read from master; no code changed, no game run, so the cases come from code unless a save is named. Nothing is built until she picks. Sim paths are under `sim/src/track/`.

## What counts as a gap
Anita, 12-14: "how do we define gap? i feel like we have to be really specific." Pictures: `C:\Users\anita\projects\maps\artifacts\trainworld\review\gap-rule.png`; scripts in `artifacts/trainworld/scratch/loose-ends/`.

**In one sentence:** a gap is a place where two neighbouring stops of a line have no joined track between them, or where a working line turns aside and the track it left ends just short of track it lines up with.

### A. A line that is stopped (option 1)
1. **Which two stops.** Go through the way out, then the way back, in the stored stop order. Take the first neighbouring pair whose two sides don't meet. One mark at a time; fix it and the next shows.
2. **Each side's track.** Start on the tracks the stop can use: a set stop's own track, or every track with a platform there for an Auto stop. Follow joined tracks (`joined_ends` in `net/conns.rs`), one track at a time, never the piece as a whole. Ignore which way trains run: one-way track is still track (see C). Skip track this vehicle can't use (`edge_barred`). Count planned and disabled track, as the router does.
   - New code: today's highlight (`reach_from_ends`) counts any two pieces that meet across a joint as joined. `hop_reaches` in `wasm/lines.rs` is closer, but starts on every platform track and stores no place.
3. **The two points.** For every track end on either side that joins nothing, find the nearest point of the other side's track, both as drawn. Score = metres missing + half the extra distance of going from stop to stop through that spot. Lowest score is marked.
   - Why half: I took one piece out of a route in 8 real saves. In 244 cases that cut the two stops apart. The mark landed on the hole (within 30 m) in 238; with today's nearest-ends rule, 230. Weights from 0.1 to 0.5 gave 238, so it isn't sensitive.
   - Ties (within 1 m): less extra distance, then the lower joint number. Tracks of one piece ending at one joint are one place, marked at their middle.
4. **Kilometres away.** No limit. Her first ask (T-1896) was a missing stretch between two cities. Over 50 m the text gives the length.
5. **Two sides that share a piece on different tracks** are a missing crossover, not a gap, unless a pair of their ends passes the close test in B. Then it's a gap. Not tested on saves.

### B. A working line that turns aside (option 2)
Runs only for the line being edited, where it uses an automatic crossover or reverses away from its stops.

| Number | Value | Why |
|---|---|---|
| How far to follow the track it left (and back along the track it returns to) | 2 km, or the line's next stop if sooner | Seoul's break was 129 m past one crossover and 270 m before another. The game puts a crossover at the start of a stretch, which can be long. 500 m, 1 km and 2 km marked the same places. Replaces the 500 m first proposed here. |
| Same joint: how far apart sideways | 2 m | Half the 4 m between tracks, so only one track can match |
| How far ahead across open ground | 50 m | About 3 pixels with a whole city in view (zoom 12), so it looks joined. On 10 saves: 15 ends within 50 m, 35 within 100, 60 within 150 |
| How far off straight ahead | 20 degrees | 18 m to the side at 50 m. 10, 20 and 30 degrees gave 13, 15 and 16 ends |
| Angle between the two tracks | 45 degrees at most | A track joins at a slant. With no limit, 35 ends instead of 15; most of the extra are planned ends facing a line square on |
| Level | within half a level | Closer than that a short ramp would do; a guess |

**Left out on purpose:** an end at a platform, or within 30 m past one (E14's reach), though it can be the far side of a gap; ends of other pieces at the same joint (four tracks becoming two); the track's own piece; other kinds of track; ends no line has trouble at.

**Result on real lines:** 9 saves, 821 lines. It marked one place: gloomilktea's joint. But only that save uses automatic crossovers (9 times), and the 38 reversals away from a stop, over all 9 saves, gave no mark. So false alarms with crossovers are hardly tested.

### C. Not a gap: the two sides do meet
Checked in this order; the first that fits is shown, with one ring at the place.

| What it is | How it's told | What the player sees |
|---|---|---|
| Tram track, for a train | joined only over track it can't use (`train_kept_off`) | "Trains can't run on tram track." Ring where the tram track starts |
| One-way the wrong way | joined when direction is ignored, not when respected (`first_blocked`) | "One-way track runs the wrong way". Ring on the first such piece, on the way with the fewest |
| Missing crossover | a round trip exists once crossovers are allowed (`propose_cycle`) | "{line} can't reach that track without a crossover." The crossover drawn as planned |
| Can't turn back | every stop reached, no way back (`NoWayBack`) | The E1 or E2 text below |
| Set platform is gone | `pinned_open` fails | The alert as today. Ring at the station |
| Different levels | tracks cross on the map, not joined, over half a level apart | If the stops aren't joined it is still a gap (A). Where the ends are within 50 m on the map, add "They're on different levels" |
| Planned or disabled track | joined, not built | No mark. The line waits for Construct, as today |
| A platform on the way | track under a platform is joined | No mark |
| None of these | | "No route between {from} and {to}", no ring |

**A surprise in the saves:** 3 rail lines were stopped (São Paulo's R1 and Rio-São Paulo HSR, Tallinn's Line 18). As far as I can read the saves, all three still have joined track between every pair of stops, so none is a gap, yet their alert says "Track this line ran on is gone". So C matters as much as A. I couldn't tell the real reasons from the saves.

### Where the rule can be wrong
- **Two holes between the same two stops:** the dotted line can run across both.
- **A short gap off to the side** can win over the real hole: most of the 6 misses in 244.
- **Another way around exists:** in 120 more test holes the stops stayed joined, so the line reroutes. With no crossover or reversal, nothing is marked.
- **Four tracks becoming two** beside another line can look like a gap (picture 12).
- **Deliberate tails** that stop within 50 m of a track in line with them.
- The script guesses joints old saves store no pairs for, and uses straight lines between a piece's points. It covers rail only; tram needs its own run. The game would use its own joints and drawn track.

## What the game does today
**The old highlight** (T-1896, 11-02). While editing a line's stops, click a station its track can't reach. A dotted line with a ring at each end joins the nearest loose end to the other side's track for 5 s, and the camera moves if it is off screen. Text: "{name} is not on track this line can reach." / "Draw track from the line to it first." Code: `wasm/gap.rs` `stop_gap`, `app/src/map/gapFlash.ts`, `stopMarkers.ts` `showGap` (only for a "cut" station).

**What keeps it from showing:**
1. **The reach search starts from every stop of the line** (`tiers_in`, `reachable_from`). A broken line with stops on both sides of the gap reaches both, so no station counts as cut off.
2. **It works by piece, not by track** (`reach_from_ends`). Any two pieces that meet across a joint count as joined, even when none of their tracks are.
3. **Any round trip on existing track is taken first** (`platforms.rs` `route_on_track`), including one that reverses at a bare track end (`turn_end`, T-3595).
4. **With no round trip, the game plans crossovers** on any stretch of 2+ tracks on the way (D1, `turns.rs` `propose_cands`). With Auto-build crossovers on (the default) they are laid as you click, then built and charged when you finish. With it off, a card says "{line} can't reach that track without a crossover."
5. **A round trip at least 1.5x as long or 2 min slower** than one with crossovers gets a card: "A crossover would save {line} {time} here." (`detour.rs`)

None of these asks whether a gap is the cause. A broken line's alert gives no place either: "No route between these stops", and a click frames the whole line.

## Cases a player meets
- **A. Works.** New line, stop at A, click B past a gap: dotted line.
- **B. Broken line.** Delete a piece between two stops. The alert says "No route between these stops". Edit stops, click either station: no dotted line (reason 1).
- **C. Crossovers hide it** (real: gloomilktea's Seoul save, notes/discord-2026-12-14-crossovers.md). Six tracks meet four. The locals join; the two express tracks line up exactly but aren't joined. The game laid six crossovers. Remove one and the route stops. Nothing marks the joint.
- **D. Reversing hides it.** A gap with another way around. The hover says "Trains reverse at the end of the track", the click works, and trains run to the loose end and back the long way.
- **E. No gap at all** (notes/sikora-2026-12-14.md). (E1) A single joins between the platform and the crossover trains turn back on; `stub_walk` stops at that joint, so the line stops. The alert says to add a crossover, but one is already there. (E2) A line coming off the single needs a crossover and that stretch set both ways to get back. The game names neither.

## What players wrote
In game: 696 reports to 12-14 15:50 UTC. 86 matched a wide word search and I read the matching parts; other-language reports with none of the words could be missed.
- **Asks for exactly this: 1** (g305, 12-14, 0.5 beta): "difficult to pinpoint exactly where the connection is broken". They sometimes remove all the track and lay it again.
- **Track looks joined but isn't, or won't join: 2** (11-13, 11-16): "shown as connected on the map, but lines cannot be run down them".
- **Lines stopped or shown broken, cause unknown: 3** (12-13, two on 12-14): "I have no idea how to fix this either".

Discord, about three days to 12-14: **3 people**. gloomilktea (case C), Sikora (case E), and weik!, who asks to highlight the one-way section "like what happens with a disconnected line". Older Discord was not searched.

## Earlier decisions and open work
- 11-02: the gap runs from a loose end to the other side's track (notes/T-1896.md). 11-28: "Draw from here to connect this track" at an added track's loose end (T-4067). Rings on loose ends show only near the pointer, since all of them at once "read as stray stations" (T-1485).
- T-6491 (an added track connects by itself) and T-6494 (old saves) remove the cause of case C. Left over: track drawn close but not joined, deleted pieces, and D and E. T-6139 covers one refusal's wording. T-6474 and T-6476 stop new wrong joins and mark nothing. T-5919 is done. repeats.md has nothing on this.
- **Other games**: Subway Builder marks unconnected track on the map, and its route errors name the stations (research/player-voices.md). research/ has nothing on how NIMBY Rails or Transport Fever 2 show it.

## Would "another end lies close ahead" be right?
First, rougher test, kept for the record; the numbers in "What counts as a gap" replace it. Checked since, all 9 ends it flagged at 50 m are wrong: 8 face a line square on and 1 runs beside other track. A read-only script on 10 real saves: 598 bare ends away from any platform (978 more are at one and left out). Flagged = another end facing it, or a track's side, straight ahead on the same level.

| Reach | 50 m | 150 m | 300 m | 600 m |
|---|---|---|---|---|
| Flagged, of 598 | 9 | 27 | 41 | 72 |
| On a piece a line runs over | 1 | 3 | 5 | not counted |

- Of the 9 at 50 m, 8 are in one Singapore save (7 of them unbuilt) and 1 is 5 m from a track in gloomilktea's. Her Tallinn save has none at 50 m, 8 at 150 m and 33 at 600 m, so a long reach would mark many ends there.
- **Same joint, lined up, not joined**: 4 places in 53 saves, all real, plus 1 false alarm if only stored pairs are read (T-6491 plan).
- Not known: which flagged ends are mistakes. Nobody has looked at them. The script uses straight lines between a piece's points and skips ends near any platform.
- **Measure first** (about 30 min, a guess): run the same test in the sim over the 53 saves, take a picture of each flagged place, and sort them into mistake or on purpose. Build the marks if at least 4 in 5 are mistakes; otherwise shorten the reach.

## Options, simplest first
**1. Fix the old highlight.** A broken line or refused stop shows its gap, searched from one stop to the next instead of from all stops. The alert names the two stations and gets a "Show where" button. The mark stays while the line is selected. Cost: two reach searches per broken hop, on a click (today's takes 0.1 ms on average, 0.6 at most, on NYC). Fixes B. Misses C and D.

**2. Option 1, plus a mark where a line turns aside.** When a line's edit plans a crossover or a reversal partway, follow the track it left. If that track ends at a gap, mark it (the exact rule is B in "What counts as a gap"). Cost: a short walk per crossover or reversal, on that line's edit only, using the 1 km grid the sim already keeps (`cross.rs` `Grid`). No whole-world scan, nothing on hover. Fixes B, C and D.

**3. Mark every suspicious end, line or no line,** while the track tool is on. Catches mistakes before a line exists. Cost: one grid lookup per end an edit touches, and one pass at load. It has no line to back it up, so it has the most false alarms.

**4. Have the router say what is missing.** Search again with gaps, crossovers and two-way track allowed at a price; the cheapest fix is the reason and the place. Covers A to E with one rule. Cost: one more route per broken line (about 3.4 ms on NYC, notes/T-6283-plan2.md). Much the most work, and it can suggest a fix the player doesn't want.

## Pick: option 2, in three landings
It marks a place only when a line has trouble there, which is when players ask, and it covers the confusion she describes. Option 3 can reuse its test later if the measurement is good.

**One mark serves gaps and case E: yes.** Same rings, same "Show where", one list of reasons. A gap has two rings and a dotted line; a single place has one ring. What differs is how each place is found: gap (the test above), E1 (the joint where `stub_walk` stops), E2 (a search with two-way track allowed, option 4 in small), one-way track (the piece that blocks the way).
1. Option 1 and the shared mark. 2. Crossovers and reversals. 3. E1, E2 and one-way track. Guess: 45, 60 and 75 min.

## Wording (hers to change)
- Gap: "These tracks don't connect"; over 50 m, "No track here for {distance}". Second line where it applies: "Trains use a crossover to get around this" / "Trains reverse to get around this"
- E1: "Trains can't turn back past this branch"
- E2: "Trains need a crossover and two-way track here to get back"
- One-way: "One-way track runs the wrong way" (reused)
- Alert: "No route between these stops" -> "No route between {from} and {to}". Button: "Show where"

## Her answer (12-14 11:27): option 2, crossovers still built
1. Her words: "i think option 2 makes senes. i dont want to change 'the crossover is only planned'. like i think if the crossover is necessary to finish the route (cuz the player didnt connect the marked spot) it should still auto construct as currently. tho if the player connects the marked spot we should get rid of the no longer necessary crossover. this can happen in general if thats easy / neater?, like if someone puts a manual crossover that makes an auto one obsolete ... i think we should oly auto build encessary crossovers ideally."
   So: a crossover the route needs is built and charged as today, the gap is marked as well, and once the marked spot is joined the crossover it made unnecessary goes. The earlier pick (hold it until "Construct required crossovers") is dropped.
   Tasks: T-6515 (landing 1), T-6516 (landing 2, with the crossover that goes), T-6517 (landing 3).

2. E2 (12-14 11:33): "offer both": one offer adds the crossover and sets the stretch both ways (T-6517).
3. Zoom (12-14 11:36): "these marks should be visible when zoomed out. they shouldn't just be visible zoomed in." For every mark of T-6515 to T-6517.
4. The mark stays while the player draws the missing track, even with the line deselected ("i think so yeah"). The Issues list names the two stations and its click goes to the gap ("uh sure"). Both in T-6515.
