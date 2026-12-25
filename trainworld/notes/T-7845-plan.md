# T-7845: a broken line says what is wrong and what to build

**Call made mid-build, 12-25 16:46 (orchestrator, answering t7845's question 1):** Yes, carry on in the same hosted game at zoom 15 with the shorter span: a call that missed the view before any track was laid is a setup slip, not a failed check. One more such slip is fine too if the reason is new; name them in the report. Question: "Both setup calls of play.mjs drawTrack hit outside the view x292 at zoom 16 before track placement because drawTrack recenters on the mean. CLAUDE allows one setup retry, now used. May I continue the same hosted game at zoom 15 with the shorter screen span, as I recommend, or leave game evidence for later?"

**Call made mid-build, 12-25 16:52 (orchestrator, answering t7845's question 2):** Yes, reload and rebuild the scene: a page opened before your edits is setup, not a failed check. Restart your own Vite first if it was started before the edits (CLAUDE.md, 'Your own Vite'), then check once that the page shows a new text before you build the scene. For the rest of this task you needn't ask about setup slips: fix them, go on, and name them in the report. Ask only when the game shows something the plan didn't expect. Question: "Hosted Vite game from launch still showed old 3 stops, 0.00 km and No route near after newLine. I propose play.mjs reload nyc and rebuilding the same scene to load the edited bundle, since initial page predates edits. May I proceed as setup or should I stop under plan named test rule?"

**Call made mid-build, 12-25 17:05 (orchestrator, to t7845):** The review passed with no findings (artifacts/trainworld/review/t7845-T-7845-final-20261225170116836591-neon.md) and the track lead approved the pictures. Stopping at the crossover check was right. The likely reason: your line was made while track was missing, so it has no crossover at either end, and one at 164th St can only cure that end. Same scene again: (1) build the crossover at 164th St by hand on its approach and write down the panel's exact two lines and where the mark is; expected: Trains can't turn back near 150th St. (2) Build one the same way on the approach to 150th St; expected: the line runs. If both hold, the advice stays: one end at a time is good enough. If the panel still names 164th St after (1), or the line doesn't run after (2), stop and report where each crossover was laid (which side of the platform, how far from it, which way it leads) and the panel's text; change nothing. Then (3) the one-way repair: follow 'Try: let trains run both ways there' and see the line run. One game run for all three. Still left after that, and fine to name as left: the stop hover (T-7832 isn't on master yet) and the crossing case (T-7844 isn't either); I write when both are in.

**Call made mid-build, 12-25 17:12 (orchestrator, to t7845):** Both repairs hold and the track lead approved the one-way pictures. T-7832 is on master (69a6011ac), so rebase your tree with agent-tree.mjs and do the stop marker part now: words and unreachable in stopMarkers.ts, as the plan says. Take one small fix along in the same file, left over from T-7832 (artifacts/trainworld/review/t7832-T-7832-final-20261225170919538589-opus.md): a platform on a blueprint track, at a station that is constructed without that track, is drawn white close in and should be blue. In platformSlots a platform counts as built only if its track is constructed too (TrackEdge.plannedSlots); work that out when tinting, don't keep it in the per-node lookup, which could go stale. Check both in one game run: hover a stop on a broken line while editing stops, and a constructed station with a blueprint track added beside it and a platform on that track (close in: that platform blue, the others white; Construct turns it white). One picture of each, light. The crossing case still waits for T-7844; name it as left.

**Anita, 12-25**: "i dont really understand whats going on with gaps. it seems liek gap UI is a bit confusing / people arehaving trouble understanding it." A player with 294 lines (1798098835): some lines stopped for want of a turnback "and the player can't tell how to fix them".
What was tried by hand: `artifacts/trainworld/review/detour-tour/gaps.txt`, pictures `gap-1-no-track.png` to `gap-4-one-way.png` there.

## What confuses

1. The mark is a white circle with a red edge, which is what a station looks like. Zoomed out it sits on track that looks whole.
2. The panel says "No route near Park Drive E" for missing track and for tracks that don't join. The real cause shows only on pointing at the mark.
3. Nothing says what to do for a turn-back or one-way fault. For the rest, one vague line in the alerts' hover.
4. "Unreachable stop" under "Click to add a stop": the click works and stops a running line.
5. A broken line's panel says "0.00 km".

## What stays (hers)

Clicking a mark hides it and the button in the panel brings it back (12-14). Marks stay quiet (12-18, "shouldnt show very prominent unsilenceable alerts"). Adding a stop trains
can't reach stays possible.

## The change, app only

1. **The mark** joins the other track issue icons. Anita, 12-25: "i think we can chang etheir appearance to look more like the other track issues, like flat junction icons. in terms of liek line weight and style and size." So: the round badge of `map/gradeMarks.ts` as it is on built track (its radius
   `quietBadgeRadius`, ring, casing fill, glyph weight, `BAD_RED` as the one-way warning has), with a glyph in place of the empty middle:
   - missing track, tracks that don't join, no route: a track cut in two (two short lines end to end, each closed by a small bar at the cut);
   - turn-back: a U-turn arrow;
   - one-way: the arrows of the one-way warning it has now.
   **One badge for a fault**, in the middle, never two. Missing track keeps the red dots, from one loose end to the other. So zoomed out nothing merges. Lines that get round a gap have the same badge; it is as quiet as the rest. A detour's mark is the cut track in its own grey ink. Hiding, hover area
   and the station's own hover winning stay as now (`map/routeMarks.ts`, still its own canvas; the glyph sizes are shares of the radius, as in `gradeMarks.ts`).
2. **One function** in `game/routeFaults.ts` tells the kinds apart (missing over 50 m, not joined at 50 m or less, one-way, turn-back, no route), and gives the sentence, and for a turn-back or one-way fault what to try. The panel, the alerts and the mark's hover all ask it; `showTry` in `TroubleList.tsx` goes. A broken line with no place known
   (`brokenIssueText`): `NoWayBack` gets the turn-back line, `NoLapBack` none (its One way switch is right below), the rest the old "Try: rebuild the track, or change the line's stops".
3. **The panel** has what to try, where there is something, as a small muted line under the red one, lined up with it. The alerts' hover and the mark's hover have it as their last line.
4. **The stop's hover** uses the new red line only where the click does add the stop and the line would stop running: not for the refused kinds (`NO_CLICK_TIERS`), which give their own reason above it and keep "Unreachable stop". Where T-7767 finds the cause, its own text takes its place later.
5. **A broken line's panel** leaves out the distance.
6. In the example a mark's hover didn't show while editing stops (tried once). Try it; if it is so, the likely cause is `hit`'s test for a stop near by, and it is fixed here when it is a few lines, else reported.

## Strings, old -> new (approved, Anita 12-25)

Her words on the icons: "oh yeah those look great, the icons." On the texts: "i dont think we need "try: build the missing track" or "try: draw track from oneto the other" i think those are pretty apparent." and "maybe "Unreachable stop. The line will not run if this
stop is added."" She raised nothing about the other rows.

| Where | Old | New |
|---|---|---|
| Panel and alerts, missing track | No route near {station} | {distance} of track missing near {station} |
| Panel and alerts, tracks that don't join | No route near {station} | Tracks near {station} don't connect |
| Alerts' hover, missing track and tracks that don't join | Try: rebuild the track, or change the line's stops | nothing |
| Under it, turn-back | nothing | Try: build a crossover next to the station |
| Under it, one-way | nothing | Try: let trains run both ways there |
| A stop trains can't reach | Unreachable stop | Unreachable stop. The line will not run if this stop is added. |
| Broken line's panel | 3 stops, 0.00 km, train | 3 stops, train |

Trams have "trams" for "trains". The distance is `shortDistance`, in the mark's "No track here for" too, also on lines that get round the gap. Unchanged: "One-way track runs the wrong way near", "Trains can't turn back near", "No route near" where the cause isn't known, and its "Try: rebuild the track, or change the line's
stops".

## Done

- One game run through the four examples, one screenshot each of panel and mark, light, and one dark. The turn-back advice is followed as written: a crossover built by hand next to the station makes the line run. If it doesn't, stop and report: then the advice is wrong. Known and accepted: where a branch lies between a crossover and
  the platform, or on a one-track loop, the crossover may not fit; it says "Try".
- The one-way advice the same way, with both ways.
- A test of the one function: each kind gives its sentence, and its try or none, `app/src/game/routeFaults.test.ts`, citing `docs/ui-building.md` "The gap". Commands: `npm run check --prefix trainworld/app`, `npm run test:ts --prefix trainworld/app src/game/routeFaults.test.ts`,
  `node trainworld/checks/i18n.mjs`.
- `docs/ui-building.md` "The gap" and `docs/ui-inspectors.md`. A changelog item.

No sim change, no rule row, no saved state, nothing per frame. Stops and waypoints: only the stop's hover text. About 75 minutes, after T-7844 has landed (else crossing tracks read "0.9 km of
track missing"), then T-7767 in the same files. Checked 12-25, `notes/T-7845-check.md`: pass with fixes, all in.

## Production files

- trainworld/app/src/game/routeFaults.ts, trainworld/app/src/game/routeFaults.test.ts (new), trainworld/app/src/map/routeMarks.ts
- trainworld/app/src/ui/TroubleList.tsx#itemsOf, trainworld/app/src/ui/inspector/LineInspector.tsx, trainworld/app/src/i18n/messages/en.json
- trainworld/docs/ui-building.md, trainworld/docs/ui-inspectors.md, trainworld/changelog/next.json

## Last, once T-7832 is on master

The stop's hover text: `words` and `unreachable` in the stop marker file (`app/src/map/`). T-7832 holds that file until it lands, so it is not in the list above.

## Not here

- **A line stays broken after its missing track is built**, for want of a crossover: first landing of T-7751, after T-7727. Her rule, 12-23: "if we need to add an auto crossover for the line to run, yeah of course we should add an auto crossover." Until then the turn-back advice covers it.
- **Trains get in but not back out**: T-7767, with the text she approved on 12-24.
