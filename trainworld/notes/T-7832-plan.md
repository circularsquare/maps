# T-7832: blueprint stations look blueprint while you edit a line's stops

Anita, 12-25 (screenshot: a line at Cabuyao, blueprint stations on to Calamba): "its hard to tell what stations are blueprinted and which are like already constructed ... so like ic ant tell if adding stops would require lots of extra construction money i dont have ... instead of a gray ring around a white circle, the white circle could be slightly blueish. and same for stations that are added. like replace the white part with a little blueish white."

**Rule:** in the round markers shown while a line's stops are edited, the white part is a light blueprint blue when the station still has to be constructed. Everything else about the marker (size, ring, line colour, opacity, order) stays.

- **Which stations:** one that is not constructed. Where a marker stands for a single platform (`.plat-btn`, close in), that platform's own state counts, so a blueprint platform beside a constructed station is blue and the constructed one white. A constructed station whose only blueprint part is an extra platform stays white in the far view.
- **Which markers:** a stop of the line (the white ring round its colour), a station that can be added (white inside a grey ring), and the grey ones that need another route or can't be reached (their fill takes the same share of blue, so the order of greys stays readable).
- **Colour:** one token per shade beside `--mk-*` in `ui/style.css`, mixed from the blueprint ink the map uses (`markBlueprint` in `game/shadeTable.ts`: #2f62b3 light, #8db6ee dark). Start at about 18% blue over white in light, and the same step over the dark disc in dark; judge on the screenshots: it has to be told apart from white at the 80% size on both land colours, and stay calm.
- **Anita, 12-25 14:10, on the same blue in the station panel:** "make the blue paler / more blueprinty so it doesn't look the same as the built blue arrow direction". Use the color T-7830 settles on.
- **Where the state comes from:** what the app already holds for the station (the built flag its other drawing uses). No new sim query and no work per frame. A marker follows Construct and undo at once.
- Also right after entering stop editing, before the worker answers.
- No new strings and no hover change. Touch is the same.

Files: `app/src/map/stopMarkers.ts`, `app/src/ui/style.css`, `app/src/ui/style-main.css`, the marker paragraph in `docs/ui-building.md`. Changelog: one item, area track.
Lands before T-7764's hover tag, which changes `stopMarkers.ts` later.

Done: screenshots of one line being edited with constructed and blueprint stations side by side, both as stops and as stations to add, far and close in, light and dark; Construct turns the blue ones white; typecheck.
