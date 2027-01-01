# T-8618 plan: a Track window in Help, and Effective time's window is called Navigation

Written 12-31. Planned from the docs and the code; no game run, nothing built. Picture: `../artifacts/trainworld/scratch/t8618/track-window.png`
(page beside it: `track-window.html`, whose SVG the builder can copy). App only: no Rust, no trip figure changes.

Anita 12-31: "maybe we should make an explainer for train pathfinding. and rename "effective time" explainer to like passenger pathfinding", then
"maybe we could have effective time be like "navigation" and maybe train pathfinding could just be like "track" ?? and we could also explain track".

## The window

Opened by a fourth Help button, after Modes, Demand, Navigation: icon `track`, text "Track". `Modal` at the same width as the other three
(up to 1080 px), three rows; one column on a phone. No hovers, no buttons. Six panels, each a drawing and two to four sentences.

Under the title: **"Each line takes the quickest round trip over your track."**
True by R21 (track-rules.md), `net/cycle.rs` lines 1-15 and `cycle_cost`. The small leans (1.5 s, 0.05 s) and the one-hour limit (R123) are left out.

### 1. "Directions"
Three rows in the Direction view's automatic colors with its chevrons: "Single track" gray `< >`, "Double track" and "Quad track" blue west, red east.
**"Double track has one track for each direction. Single track is shared by both directions. You can also set a track's direction yourself."**
- R55, track-and-service.md "Track settings"; colors `shadeTable.ts` dirEast/dirWest/dirBoth mixed by `DIRECTION_PALE`, through `directionRgb`.
- Keep-left games swap the rows: take the ways from `defaultWayFor(slot, n, rightHand, quadByDirection)` (`trackShare.ts`), which also follows the quad setting.
- Sharing is only where trains run both ways (R61).

### 2. "Turning back"
Three stations with the line drawn over bare track: "Before the station" (crossover first, turns at the platform), "Past the station" (stops, turns
farther on, stops on the way back), "At a terminal" (an X, both platforms). The turn back sign marks where trains turn; the game puts it only on platforms,
so in the second drawing it stands for the spot past the station.
**"Trains change tracks at a crossover. With {Auto-build crossovers} on, the game adds one where a line can't turn back without it, or where it saves more than 20 seconds. Trains turn on one platform. Build a terminal to use both."**
- Changing tracks: R9. Adding: D1, and track-and-service.md "Crossovers" ("more than 20 s faster"). On by default: `ui.ts` `autoCrossovers: true`.
- Either side of the station, whichever is quicker: R80. Terminal: E30.
- The last two sentences are `endWhy.noTerminal`, already in the game (its "other" form).

### 3. "Quickest round trip" (full width)
Two stations joined by a long way round and a short way where trains must reverse at a track end. The line is drawn on the long way, the short one is bare
track. Labels "Long way", "Short way", "Trains reverse here". Beside it two bars as in the Effective time window, under "Round trip":
"Long way" ride 12 min, turn back 6, **18 min**; "Short way" ride 8 min, turn back 6, reverse 6, 20 min.
**"Reversing partway takes 2 to 3 minutes each time, so a longer way can be quicker. Waiting for other trains doesn't count."**
- 3 minutes: `DEFAULT_TURNAROUND_S` 180 (trams 120; a player can change it), charged for every reversal: `cycle.rs` top comment, "Reversals and loops".
- Each way reverses once, so twice a round trip. The ride minutes are made up for the example.
- No waiting: `cycle_cost` and `run_price` add running, turns and stands only.

### 4. "Platforms"
A double with a passing track each side. "Local" (green) stands at the outer platforms, "Express" (orange) runs through the middle.
**"Trains that stop take the passing tracks, so faster trains can pass. Where platforms are equally quick, a new stop goes to the one the fewest lines run through."**
- R117 (not for platforms the player picked). Second sentence: principle 3 under "What the player set stays", `platgoal.rs` `aimed_platform`: fewest lines running through first, then
  fewest stopping. "Equally quick" means within 1.5 s (`UNAIMED_S`), or 60 s for a new end.

### 5. "Waypoints and exact stops"
Two stations, a straight track ("Quicker") and a bow. The line takes the bow, through a dot ("Waypoint").
**"A waypoint keeps a line on the track you pick, even if it's slower. Shift click a track while editing stops to add one. Use exact stops to set the order and platform of every stop."**
- Touch form of the second sentence: **"Tap Waypoint while editing stops, then a track, to add one."** (ui-building.md "Waypoints").
- R25, R48, "A set stop stays at any cost" (track-rules.md).

### 6. "Trains per hour each way"
Four bars: "Double track, 80 km/h" 34, "Double track, 160 km/h" 25, "Single track, 1 km" 10, "Single track, 5 km" 6. Speeds and lengths through `format.ts`.
**"All lines on the same track share this number. The lines already there keep their trains, and a new one gets what's left. On single track, trains pass each other at stations or short stretches with two tracks."**
- Double: 3600 / (70 + v / 0.6), `SECTION_BASE_S`, `SIGNAL_BRAKE` (worked out: 33.6, 25.0). Single: a train every 6 and every 10 minutes, track-and-service.md
  "Resources and utilisation" ("about"). First come, first served: "Capacity limits in the clock worker".

## Settled after the checks (orchestrator, 12-31 22:05)
Anita: "track window looks ok". Fact check `T-8618-check.md` PASS WITH FIXES, text pass `T-8618-text-check.md` no changes. In, beside the three sentences reworded above:
- Panels 2 and 4 follow the driving side as panel 1 does, in a keep-left game.
- "Past the station": no turn back sign on bare track; a plain reversal arrow as in panel 3.
- "{Waypoint}" and "{exact stops}" in panel 5 take the buttons' own names from their keys, as Auto-build crossovers does in panel 2, in the case the sentence needs.
- Panel 3's bars use lowercase words like the Effective time window's bars.
- Panel 6 stays as regular track's figures; nothing about trams.
- The name is Navigation.

## Left out, and why
- Branches, spacing, ramps, levels, curves, track kinds and prices: what you see while drawing, and they don't answer "why that way?".
- Loops: their own rules; Help already has "How to make a loop line".
- When a line moves to new track (R32, R33): needs several sentences to be true.
- Trains against a track's direction near a turn (R121), the one-hour limit (R123), flat crossings and junction room: rare, or already told on the map where they happen.
- Speed limits by curve: the Speed view shows them.

## The name
| Place | Key | Old | New |
|---|---|---|---|
| Help button and window title | `helpTopic.timeTitle` | Effective time | Navigation |
| "?" in the trip panel, its hover | now `tripText.effectiveTime` (reused) | Effective time | Effective time |
| Help button and window title | `trackSheet.title` (new) | none | Track |

The "?" sits on the Effective time row, so it keeps that name and opens the Navigation window. Everything else keeps "effective time", since it names the figure:
`helpTopic.timeIntro`, `effectiveTime.plotHead`, `.curveAxis`, `tripText.effectiveTime`, `marketTrip.*`, `oneRider.*`, `tripInspector.*`, `tripView.*`.
The window's first sentence explains effective time, so the new title needs no other text.

**Could "Navigation" be misread?** Yes: in Help it stands right above a "Map" heading with "Rotate the map", so some players will expect help with moving around the map.
Best one-word alternative: **"Trips"**, the game's own word for what people want to take.

Changelog c350 is in Anita's own words ("added an effective time / passenger pathfinding explainer in Help"), so no agent edits it: ask her whether it should
name Navigation. One new item for the window: "added a track explainer in Help" (area track).

## Strings
New: the texts in bold above, "Directions", "Quad track", "Turning back", "Before the station", "Past the station", "At a terminal", "Quickest round trip", "Long way",
"Short way", "Trains reverse here", "turn back {n}", "reverse {n}", "Platforms", "Local", "Express", "Waypoints and exact stops", "Quicker", "Trains per hour each way",
"Double track, {speed}", "Single track, {distance}". Reused where the translator's note fits, else a new key: "Single track", "Double track", "Round trip", "ride", "Waypoint", `endWhy.noTerminal`.
About 30 keys in 15 languages, plus the renamed title. They show English until T-8590's last round, so this should land before that round.

## Production files
- `trainworld/app/src/ui/TrackSheet.tsx` (new)
- `trainworld/app/src/ui/HelpPanel.tsx`
- `trainworld/app/src/ui/Dock.tsx`
- `trainworld/app/src/ui/style.css`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-panels.md`
- `trainworld/docs/code-map.md`

Docs: ui-panels.md "The explainers" and a Track window paragraph; the Effective time paragraph becomes "The Navigation window". Wiki: none, no rule changes.
The Effective time window's file keeps its file name and keys. `en.json` is also touched by other open tasks: merge late.

## Tests and checks
Typecheck, `checks/i18n.mjs`, and screenshots of the window on a computer and at 390 px, plus the Help button row at 390 px (four buttons, may wrap). No Rust, no benchmarks, no new test:
the minutes and trains per hour are literals with their source named in a comment.

## Time
My guess: about 30 minutes for a builder (drawings are ready), then an app-only landing. It can be in the January 1 afternoon cut if Anita answers the texts by midday and it
lands before the last translation round. If she hasn't, land the rename alone (minutes) and leave Track for the next update.

## Anita's second look (12-31 22:45), replaces the panels above where they differ
Layout: row 1 Directions | Turning back as now. Row 2, two equal halves: Quickest round trip | Passing tracks (new). Row 3, thirds: Platforms | Waypoints | Throughput.
- **Directions**, hers: "Most track runs in one direction. When extending track, it will inherit the directions of what it is extended from. A track can also be set to run in two directions, in which case trains will not be able to pass each other, and throughput will be reduced." (R68 agrees.)
- **Quickest round trip**: the two bars go, and the labels "Long way" and "Short way". The drawing with "Trains reverse here" stays, at half the width and lower. Text unchanged.
- **Passing tracks** (`upgrades.passing` is the game's name for it). Drawing: today's Platforms drawing with Local and Express; the local stands at its platform on the outer track, the express runs through on the inner one. Text, hers (23:00), with "overtake" for "pass" so it isn't read against single track: "At a station with passing tracks, slower trains stop and wait on the outer tracks while faster ones go past. Trains can only overtake where the slower train stops." (track-and-service.md "Waiting for faster trains" and the passing point rule at line 1154.)
- **Platforms**. New drawing: a station on quad track, a gray line running through on one pair of tracks without stopping, the new line's blue stop on the other pair. Text, hers (23:00), with "quickest" as in the panel above and the game's own 1.5 s (track-rules.md line 17): "A new stop uses the platform that makes the quickest round trip. If several are equally fast (within 1.5 seconds), it takes the platform with the fewest other lines. To specifically pick one, zoom in while picking stops or use exact stops."
- **Waypoints** (heading was "Waypoints and exact stops"), hers, with the button's own name and "point" for "time": "Waypoints can be added to force a line to go along a certain indirect path. You can shift click a track while editing stops to add a waypoint, or use exact stops to place it at a specific point in the route." Drawing unchanged.
- **Throughput (trains per hour each way)** (heading was "Trains per hour each way"), hers: "All lines on the same track share this number. On single track, trains pass each other at stations or short stretches with two tracks."
- Keys and CSS of what goes are deleted. Neon's fit points 3 (Short way) and 2 (bars) fall away with their parts; 1 and 4 stay.
