# Docs review, share ui-1 (2026-12-24)

Files: docs/ui-panels.md, docs/ui-building.md, docs/interface.md, docs/text-style.md. All four read in full.
Short names below: **panels**, **building**. Line numbers are of the files as they stood on 12-24. Code paths are under `app/src/` unless given whole.

## Summary

| File | Lines | Characters | Could go to about |
|---|---|---|---|
| ui-panels.md | 2,081 | 222k | 132k |
| ui-building.md | 1,465 | 156k | 108k |
| text-style.md | 137 | 12.6k | 11k |
| interface.md | 15 | 2.4k | 0 |
| **All** | 3,698 | 393k | about 251k, so **about 36% can go** |

How the estimate was made: a guess per section while reading (how much is quoted game text, px sizes, order of controls, history, a
copy of another section), summed over the sections. Not measured by a trial edit; read it as 30-40%. What is countable: about 1,010 quoted
strings (732 + 280; a few are section names), 1,305 task ids, 99 paragraphs of 10 lines or more (49 + 50).

Finds: **24 wrong now** (W), **6 contradictions** (C), **6 said twice** (D), **5 kinds of text that shouldn't be there** (N), **6 hard to use** (H),
**4 design** (X).

**The main cause of the wrong finds:** the docs copy the game's words, and the words have one owner already, `i18n/messages/en.json`. Text
passes change en.json and leave the docs. 10 of the 24 wrong finds are wholly or partly this. The fix that covers the cousins too: a UI doc says what a
text tells the player and when, and names the message key if an agent needs to find it. It quotes no game text.

## Can an agent find the look and hover principles, and are they short enough?

- **Finding them: only by luck.** `docs/code-map.md` never mentions ui-panels.md or ui-building.md, not even under `src/ui/`. SPEC.md:21 links the file
  as "panels". The one pointer that says what is in there is CLAUDE.md:245, one line near the end of a 252-line file.
- **Short enough: yes in length, no in shape.** "Look" is 49 lines (4.3k characters) and "Hover tags" 21 lines (1.7k). About ten rules
  are in there, between font pipeline details, how the hover popover works and exact px sizes. They open a 2,081-line file.
- **They are not complete.** Her later hover rules (global CLAUDE.md, "From her review of a game's hovers", 10-30) are not here, and one
  of them says the opposite (C1). "Icons with hovers", "no rules within a section", "buttons go under text that doesn't fit" are
  only here.
- **Fix:** a file of its own, `docs/ui-principles.md`, about 40 lines, rules only (edit 1 below), linked from CLAUDE.md:245, SPEC.md's Interface row and
  code-map.md `src/ui/`.

## Wrong now, in order of harm

W1. **panels 43 "Motion where it helps"** says motion is allowed. `ui/style.css:84` turns off every transition and animation
in the UI (`* { transition: none !important; animation: none !important; }`), so an animation written the normal way silently does nothing;
the ones that run carry `!important` (`.spin`, `.bt-*`, `.shake`, `ach-rise`). panels 1870 and 1883 ("Loading is the one place with motion", "Nothing else animates") and
the comments at style.css:4 and :85 still state the old rule, dropped 10-29 (DECISIONS.md:534). Fix: say in the rule that CSS motion needs
`!important` until the reset goes (X1), cut the two sentences, correct the comments.

W2. **building 186: "There is no crossover tool, and the game adds none".** The game adds them: Settings' "Auto-build
crossovers" is on by default (`game/ui.ts:241` `autoCrossovers: true`, `TrackApi::set_auto_crossovers`), track-rules.md R33 and
building's own 1235 and 1387 say so. Fix: "There is no crossover tool. The game lays the ones a line's stops need (R33) unless Auto-build crossovers is off."

W3. **building 292-293, 1015, 1064, 1135, 1207-1221: the selection bar.** "Clear in the selection bar" (the touch way to empty a pick, and 1209, 1221),
the 1, 2 and 4 count buttons, "4 tracks" and Copy "before Remove" are not in `BlueprintBar` (`ui/Blueprint.tsx:246`). It has count, length, track picture, levels, type, Add a
point, Speed limit, Copy; then Construct, Rebuild, Enable or Disable, Remove. 1053-1065 describes it rightly; the older paragraphs were left.
Fix: keep 1053-1065, cut the control lists elsewhere. How a finger clears a pick needs checking first; I found no button for it.

W4. **building 866, 874: a bus station's ring and trip count are "600 m (1,970 ft), `CORRIDOR_M`".** It is 500 m: `map/busLayer.ts:67`,
sim `BUS_REACH_M` in `demand/kernel/access.rs:88`. Fix: name the constant, no number.

W5. **building 592 and 730: Escape "drops a new route's points" / "a new line's ports".** With two or more it makes the line
(`busDraw.ts:1078-1088`, `ferryDraw.ts:928-934`), as building 236 and the table at 498 say. Fix: cut both, point to the table.

W6. **building 726: "No touch gesture adds one" (a ferry waypoint).** A tap on open water or a 500 ms hold does (`ferryDraw.ts:779`; building 711
says so). Fix: cut the sentence.

W7. **panels 202-243, 341, 1849, 1956, 1958, 1990, 1998: the status tag's words.** "Trips here being recomputed…", "Trips in 171 cities being
recomputed…", "(trips being recomputed…)", "Updating demand 1/2…", "Time capped at 4x while updating demand" and "Recalculating after freeing up memory" are all gone from the game. It
says "Calculating trips here…", "Calculating trips in N cities…", "…while calculating trips" (`statusTag.*`, `topBar.speedCapped`). The doc's words are the ones CLAUDE.md "Player text" forbids,
so an agent copying from here breaks a rule. `docs/architecture.md:1197` has them too. Also missing: the tag's cases for edits held while paused, the
basemap not loading and a whole solve with no zone in view (`ui/StatusTag.tsx`).

W8. **panels 1895-1904: "A game too big for the device is refused".** The figures (0.7 GB + 1.2 GB per billion trips; 1.5 GB + 15 MB a zone) and the
refusal under 8 GB are old. `game/memoryCheck.ts` refuses only when a worker would pass 3.5 GB; the device check is a warning the
player can load past (`soft`), with other constants (1.8 GB, 5 MB a zone). The quoted text is gone. Fix: the two rules, constants by name.

W9. **panels 928-929: the Finances tab's vehicles.** "cars owned, cars the lines need and spare cars" is now a Vehicles section, one row and one
bar per kind: in use, not in use, spare (`VehicleRows`, landed 12-24, T-7679). Also missing from the section: the fare limit note
(`FareLimitNote`; track-and-service.md "Trip limit").

W10. **panels 820: Upkeep's hover "is seven lines" of dollars per level.** It gives dollars for a viaduct and multiples for the
rest, plus a line for station upgrades (`upkeepLines` in `game/format.ts:296`, `moneyTab.upgradesUpkeep`), as building 111 says. Fix: cut it from panels.

W11. **panels 2015-2019: the load failure screen's words.** "This game works best on a computer" is gone from both sentences; there are three memory
texts by device (`loadText.outOfMemory`, `...Desktop`, `...32`) and "Failed to load :( Try reloading the page." 2059's "No demand figures arrived in 3 minutes" is gone too.

W12. **"Train share" in panels (18 lines).** The game says "transit share", and the split bar's heads are "Transit", "Walking", "Driving"
(`goalTicks.tip`, `splitTip.train`, `guide.star`, `cities.starTip`). Fix: "transit share" throughout; ui-demand-views.md (8) and ui-inspectors.md (2) have it too.

W13. **panels 438-460, the tutorial tables.** Three rows differ from `guide.*`: stations "1-2 km apart" (doc: ~1km), "blue is transit" (doc: your trains), the last step's
"transit share". Fix: drop both tables' words; keep what ticks each step (`game/guide.ts` `firstSteps`).

W14. **panels 636-644, Help's questions "Now: ...".** The doc lists 8; `questions()` in `ui/HelpPanel.tsx` has 15. 648 says "1 to 7" for keys that are 1-4 and
Shift+1-7, and leaves out speed, save, rename and Shift+= / Shift+-. Fix: cut both lists, keep the two rules (new questions go to
Anita first; a control no button shows gets a row).

W15. **panels 78-79: "no floating windows" with three exceptions.** There are ten more centred windows (account, leaderboards, community, share, feedback,
changelog, side switch, schedule, crowding, Advanced fares). An agent following it would refuse to build what the game does everywhere.
Fix: say when a window is right (a job that needs the width or stops play), and that it uses `Modal`.

W16. **panels 13-14: "3 sizes and 2 weights at most (the T-009 mock's, `mock/`)".** `mock/` is gone. The CSS uses 9, 10, 11, 12, 13, 14, 15, 16 and 18 px and weights 400, 500,
600, 700; the header of style.css claims 12, 14, 18 (and 16) with three weights. The count of 12 px (71 uses) against the rest shows a real
habit. Fix: state the sizes and what each is for (X2), or drop the number.

W17. **panels 666-701, Settings' order.** Missing: the Map / Satellite choice, Auto-build crossovers, Community's button at the top ("two icon
buttons"). Several hovers quoted are old (Detail, Terrain). Fix: cut the walk through the tab (D1).

W18. **building 568, 572, 691, 695, 1421, 1424: "Right click to close the loop / open the loop".** Now "close loop", "open loop" (`busDraw.*`, `ferryDraw.*`, `stopMarkers.*`).

W19. **panels 1613, 1630 and building 152: three texts Anita had reworded.** "2 hours at least" is now "Each period needs at least 2 hours"; "set by hand" is
"set manually"; "Hold Ctrl to draw by hand" is "Hold Ctrl to draw manually". The first is correction 11 in text-style.md.

W20. **building 13-24: the mode gear**, 10 lines on a control nobody can see (`SHOW_MODES_GEAR = false`, `game/modes.ts:90`; while false every mode counts as shown). The line saying so is the
tenth. panels 615, 650, 706 and 805 still say things follow it. Fix: one line first ("hidden since 12-02; every mode shows"), the rest to notes.

W21. **panels 1763: "the same 240 x 160" picture.** It is 204 x 136 (`style-screens.css:107`; panels 1212).

W22. **panels 1579: "the Getting started card"** is the Tutorial card.

W23. **Names that are gone:** building 332 `joinedGhost`, `route_joins`; building 1205 `PickOnePiece`, `PickOneWay`. building 844 puts
`SNAP_EDGE_PX` in `map/tools.ts`; it is in `map/toolParts.ts`.

W24. **text-style.md 135-136, an open question that is answered.** "turn back or turn around?" was settled 12-06 (CLAUDE.md:48: "turn back" at the end of a line, "reverse" partway).
A text pass would leave the wrong word or ask her again.

Outside my share, seen on the way: the header of `sim/src/track/wasm.rs` says removing constructed track is final; it is undoable (track-and-service.md:2683).

## Contradictions

C1. **Hovers: panels 70 "Every drawn quantity has a tooltip" against her global rule "A hover earns its place ... When in doubt, no hover" (10-30).**
text-style.md:44 repeats the older one, and its row 39 the newer. The code follows the newer in panels (many controls are "no hover" on purpose)
and the older on the map. Proposed: "On the map every drawn quantity has a tag, since nothing else labels it. In panels a hover earns its place." **This is hers to confirm.**

C2. **Error texts: global CLAUDE.md "errors say what happened and what to do" against text-style.md correction 28 (12-10): a refusal "says what is in the way, not what
to do".** Both are hers; the later one is about refused edits. CLAUDE.md "Player text" has neither. Proposed line in
text-style.md: "A refused edit says only what is in the way. A failure the player must act on (a load, a save, a connection) says what to do."

C3. **Sign in / Log in.** text-style.md:77 says "Sign in", never "Log in". The game still shows "Logged in as {name}", "Not logged in", "Logged in with Google" (`accountPanel.*`).
The doc is right and the game wrong: three strings for the next text pass. panels quotes both forms.

C4. **text-style.md 50: "this table is the one list of use/avoid pairs".** CLAUDE.md:45-52 holds pairs the table lacks ("turn back", "one-way track" not "one direction track", "v0.4 turning").

C5. **text-style.md 128-134: "trains an hour (the glossary term)"**, and an open question about it. No string in en.json says "trains an hour"; they
say "trains per hour". The question can be closed: the game already follows her rule.

C6. **panels 52** lists part of the copy rules in brackets and names only the global file; the trainworld words (CLAUDE.md "Player text") and text-style.md are not mentioned.

## text-style.md against CLAUDE.md "Player text" and the global "User-facing text"

- **Repeated between CLAUDE.md and the table:** trips/rides, manually, disembark, segment, reverse, around, loads / shows up / calculating trips, uses N MB less memory,
  Save and reload. Nine pairs in two places, already drifted (C4, W24).
- **Repeated from the global file:** minus not less, periods only on full sentences, toggles start with a verb, "/day" or "per day". In section 4 these are examples of her
  corrections, which is fine; in sections 3 and 5 they are copies.
- **Who reads it:** its first line says "What a Gemini Neon text pass reads first". CLAUDE.md points builders to it only for "units, rates and durations", so a builder
  adding a string never sees the word list or her 28 corrections.
- **Proposed split.** Global: her voice, for every project. text-style.md: every trainworld word and phrase, her corrections, units. CLAUDE.md "Player text": process only (review,
  changelog, save before reload) plus one line, "Before writing a string, read text-style.md sections 3 and 4". That takes about 9 lines out of
  CLAUDE.md, which every agent loads.
- The file is otherwise good: short, tables, the reason beside each example. The corrections table is worth keeping whole.

## Said in more than one place

D1. **Settings.** panels 666-701 walks through every control; most have their own section (building, ui-map, ui-demand-views, or lower in the same section). Line 687 is
one line of 3,799 characters. Keep: the search, the folding, the rows whose behaviour isn't obvious (Cores, memory, intercity, Trains run on).
D2. **The time-left and bar rules.** panels 215-247 (Status) and 1906-1954 (Loading), and demand-runtime.md. Keep Loading's.
D3. **When the clock is capped.** panels 210-217 and 323-343. Keep the second.
D4. **Delete tool and One track / All tracks.** building 926, 968 and 1029. Keep "Deleting" and "All tracks or One track"; cut 1029's.
D5. **The font.** panels 12-17 and 724-730. Keep one, outside the principles.
D6. **Narrow screens.** panels 102-120 and 350-360 and building 210-216, 1074-1080: fair, each about its own bar, but the 600 by 560 px condition is written three times.

interface.md: an index of old section names from the split on 10-14, for notes that cite it. SPEC.md:21 is the live index and has every file but ui-diagram.md. Its lists
lack Achievements, Community, Accounts, Schedule and Crowding, and still say "Elevation colours". 12 of the files that cite it are notes. Fix: delete it, add
ui-diagram.md to SPEC.md:21, and correct CLAUDE.md:76.

## Shouldn't be there

N1. Quoted game text (see the main cause above): the largest single part.
N2. History: panels 43 ("dropping the old ... rule"), 85 ("There is no City tab"), 114 ("The width handle is gone"), 322 ("Replaced the 1x, 4x, 16x buttons"), 683-686 ("the old 0.75x", "the old Mode
mix", "the old Train share"), 744 ("The old 'Use more cores'"), 778; building 109 ("T-2006 had dollars"), 187, 432-433 ("Ctrl had no meaning ... before"), 520 ("before, 3 times as far"), 845 ("18 px then; 12 px since").
N3. How a figure was measured: panels 784-785 (within about 20% on a 7,070-station game), 1261-1268, 1844 ("6 s instead of 31 s"), 1917-1925 (the load model's fit: the constants are in
`workers/demandLoadModel.ts:83`); building 795.
N4. Px sizes and layout the CSS says better: panels 122-138, 269-292, 350-360, 1148-1170; building 97-98, 322.
N5. Her words quoted at length (building 108, 982, 991, 1036, 1124, 1154, 1191). The rule is enough; those that explain a choice belong in DECISIONS.md. A grep found none of these three there, so they move
before the cut: Rebuild costs the full new price (building 1124), the box moves only what is inside it (982), handles only on what is selected (1154).

## Hard to use

H1. panels "Settings" (147 lines, 23k characters), "Finances tab" (one paragraph of 128 lines), "The clock" (80), "Status" (57), "The goal number" (50), the load failure bullet (52).
H2. building "Stop editing mode" second bullet (83 lines, 1293-1375): markers, shift-click, waypoints, Pick platforms and right click in one bullet; "The track bar" (90 lines).
H3. Headings that hide what they hold: panels "Cash and the clock" has the day and night picture, holidays, the speed control and the cap rule; "Loading" has every failure
screen, out-of-memory retries and the graphics refusals; "Narrow maps and Demand shown for".
H4. panels 2081: a stray last bullet (triple click renames, deleting a game of 100+ stations asks for its count) under "Loading". It belongs in Keys and "Card actions".
H5. code-map.md has no way in to any UI doc but ui-diagram.md.
H6. panels 681 says "Demand shown for, below"; it is above.

## The design itself (possible tasks)

X1. **The global CSS reset against motion.** Every animation needs `!important` to beat `style.css:84`, a leftover of the dropped "no motion" rule. Removing
the reset (and the `!important`s) makes the code match her rule. Small; needs a look at what MapLibre's own controls then animate.
X2. **Font sizes and weights are typed by hand** (nine sizes, about 130 places). Four named sizes as CSS variables would make "few font sizes" hold without a rule.
X3. **Which status the tag shows** is a chain of about 15 cases in `ui/StatusTag.tsx`, worked out again for the text, the hover and the bar. One table (when, text, time left,
bar) would shorten the code and the 57-line paragraph that describes it.
X4. **A click in stop editing** means different things by plain or exact stops, Pick platforms, Shift, right click, touch Loop, touch Waypoint and zoom. The spec takes 215
lines. Worth a design look at whether Exact stops and Pick platforms can be one mode.

## Cut plan (each one sitting for one agent)

| # | Edit | Before | After |
|---|---|---|---|
| 1 | New `docs/ui-principles.md` from panels "Look" and "Hover tags", her 10-30 hover rules by link, W1, W15, W16, C1; links from CLAUDE.md, SPEC.md, code-map.md. The font pipeline moves to localization.md "Fonts", how the popover works to a comment in `ui/tip.ts` | 6.0k | 3k (new file), 0 in panels |
| 2 | text-style.md and CLAUDE.md "Player text": one home per word (C2, C4, C5, W24) | 12.6k + about 5k | 11k + 3.5k |
| 3 | Delete interface.md | 2.4k | 0 |
| 4 | panels Settings: cut the walk, split into Search and folding, Performance, Game (W17, D1) | 23k | 9k |
| 5 | panels top bar: goal number, status, cash, clock, narrow maps (W7, W12, D3); the cap rule gets its own heading | 25k | 14k |
| 6 | panels Loading: split into Loading, Time left and bars, When it fails (W8, W11, D2, H4) | 25k | 14k |
| 7 | panels Finances and Advanced fares (W9, W10) | 24k | 15k |
| 8 | panels Tutorial, ripple, Help, keep dot, Search (W13, W14) | 19k | 11k |
| 9 | panels Achievements, Saved games, Account, Community, Start menu, Schedule, Crowding, moved to a file of their own, `ui-windows.md` (W19, W21, W22) | 78k | 55k |
| 10 | building Build tab, bars, Deleting, Select tool, Reshaping (W2, W3, W20, D4) | 57k | 38k |
| 11 | building drawing: track, bus, ferry, real network, stations (W4, W5, W6, W18, W23) | 62k | 44k |
| 12 | building Making and editing lines, split into Exact stops, Markers and clicks, Waypoints, Pick platforms, Gaps and marks, Loops | 26k | 18k |

Do 1 and 2 first: every UI task reads them, and they are the cheapest. W2 to W6 are one-line fixes that could go in at once, before any cutting.

## Checked, and taken on trust

**Checked in code:** every quoted string of 3 to 200 characters in panels and building against `en.json` with a script (a miss was then looked at by hand; examples with names and numbers in them can hide a small
difference); every backticked file and identifier in panels, building and text-style; the key table; the Settings, Finances, Help and selection bar
contents against their components; bus and ferry Escape; the memory check; the load model's constants; goal shares, achievement tiers, speeds, spacings, reaches, snap distances, quiet times; font sizes and
weights; `prefers-reduced-motion`.

**On trust:** Schedule panel, Community, accounts and scores, crowding panel behaviour, holidays, fare graph snapping, the fare zones tool, the real-network router's costs, Exact
stops and Pick platforms rules, the gap and turn-back marks, phone layouts, the out-of-memory and graphics retries. Nothing was run; no game or browser was opened.
