# T-7834: an attraction's tooltip says a double click opens Wikipedia

Anita, 12-25: "double clicking on attraction is a bit silent, les add to tooltip "Double click to open Wikipedia" as last line".

- The attraction's hover on the map (`app/src/map/attractionMarks.ts`) gets one more line at the very end: **"Double click to open Wikipedia"**, her wording, no period, in the style other hovers use for such a last line.
- It shows exactly when the double click would open something: the same test as the `dblclick` handler (a mouse, the select tool, no passage being placed, the attraction has an article). One function answers for both, so the line can't promise what the click doesn't do.
- New key in `en.json` and `context.json`. No change to the click, no other hover.
- Changelog: none of its own; c1127 (the double click itself) isn't published yet.

Files: `app/src/map/attractionMarks.ts`, `app/src/i18n/messages/en.json`, `app/src/i18n/context.json`, the attraction hover's line in `docs/ui-map.md` if it lists the hover's rows.
Done: one screenshot of an attraction with an article, one without (no line); typecheck, gates.
