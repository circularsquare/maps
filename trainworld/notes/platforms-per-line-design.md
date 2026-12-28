# Which platforms a line uses: showing it and picking it

**PAUSED 12-28:** she wants to talk about what players are after first (`notes/T-7911-what-players-want.md`). This design doesn't let a line use two chosen platforms of four, which they ask for.

Track lead, 2026-12-28. A design for Anita, nothing built. Her words: "we should communicate which platforms are being used for which lines. also i think
maybe theres currently no way for players to directly say which platforms are sued for which lines so maybe think about how to design that / how to adjust
our existing designs". From reading the code and docs; nothing was run.

## What the game has today

| | What it does | Why it's missed |
|---|---|---|
| **Pick platforms**, a button at the bottom left | While you edit a line's stops, each station gets a round button per platform. Click one to move the line's stop there | Off until you press it, only there during Edit stops, no hover. The buttons need a close zoom, and nothing says so |
| **Use exact stops**, beside the Stops heading in the line panel | You set every stop and platform in order. Platform buttons show without Pick platforms, and gray line symbols mark platforms other lines use | It sounds like it's about the order. It also fixes every stop in place, a lot to take on for one platform |
| **A**, one more round button where a line ends | Trains use any platform there | Only shows once one of the two above is on |
| **Platforms**, the picture in the station panel | Each track with the symbols of the lines that stop on it | Only shows when one station is open by itself. A station joined to others doesn't have it until you open one of them |

So a player can already pick a platform for a line, but has to find a switch first. And the game shows other lines' platforms in one mode only.

## The pick: take away the switch

**Picking**
1. The Pick platforms button goes away.
2. In Edit stops you click a station to add the stop, as now.
3. Zoomed in, every station the line stops at shows its platforms, with the ones it uses in the line's color. Click another one to move the stop there.
4. A shows where a line ends, with no switch to find.
5. Stations the line doesn't stop at keep their one circle, so adding a stop is still one click.

**Showing**
1. In Edit stops, the gray symbols of other lines show on those platforms for every line. Today that needs Exact stops.
2. The station panel shows the Platforms picture for joined stations too, one picture per station under its name.
3. Where A is on, all the platforms trains use there are lit in a lighter line color, as now. With the Terminals change (T-7911) that can be three or more.

Exact stops stays, for when the order matters too. Its platform buttons then work like everyone else's.

**What gets worse:** zoomed in, a stop served both ways shows two lit platforms, and a click on one takes away only that one. Taking the whole stop off is then two
clicks, or one zoomed out, or the x in the line panel.

## Texts

- Goes away: "Pick platforms"
- Hint at the bottom while editing stops, old: "Click a circle to add or remove a stop. Right click one to loop back there. Press Enter when done."
  New: "Click a circle to add or remove a stop. Zoom in to pick its platform. Right click one to loop back there. Press Enter when done."
- The same on a phone, old: "Tap a circle to add or remove a stop. Hold one to loop back there."
  New: "Tap a circle to add or remove a stop. Zoom in to pick its platform. Hold one to loop back there."
- Stay as they are: "Add a stop at this platform", "Move the stop to this platform", "Remove the stop at this platform", "Any platform", "Turn back on any platform", and the
  heading "Platforms".

## Looked at and not picked

- **Dragging a line's symbol to another track in the station panel.** It would be a third way to do the same thing, and the panel can't show which tracks the line's trains can reach.
- **Turning Pick platforms on for everyone.** Then every station on the map splits into platforms when you zoom in, and adding a stop means choosing a platform each time.
- **Platform numbers in the line's stop list.** They'd be there for every stop of every line, and the map shows it where it matters.

## For the plan, once she says yes

- App: `ToolNotes.tsx` (the button), `ui.ts` `platformButtons` and its saved setting, `stopMarkers.ts` `buttonsFor` (asks whether the line stops here instead of the switch) and `circleWords`,
  `StationInspector.tsx` (the picture in complex view). Sim: `line_platform_users` drops its Exact stops condition; count what it adds to an edit on the big save first.
- Check: `station_picture` lists live lines only, so a line that isn't running yet shows on no track. Say so in the plan or change it.
- Track rules: R67 and R93 already say this, so no row changes [by reading].
- After T-7911's first landing, so that A shows its real platforms. Reports of a picked platform and the station panel naming different ones are their own tasks (`TASKS.md`, Andy at Alabang).
