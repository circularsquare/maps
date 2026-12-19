# T-7166 plan: players add and remove line palette colors

**Call made mid-build, 12-19 14:41 (orchestrator, to t7166):** Text pass done (artifacts/trainworld/gemini/t7166-text.md). Change only colourPicker.remove in en.json to two lines: 'Remove color from palette' then 'Then click a color' (exact text, newline between them, as topBar.speedPick does; update context.json's note if it describes the string). colourPicker.add stays 'Add color to palette'. Leave the changelog item; I'll reword it at landing. Then typecheck, run node trainworld/checks/i18n.mjs and gates.mjs --change feature, and report. No new screenshot needed.

Orchestrator calls (recorded): (1) auto-pick for new lines keeps the built-in `LINE_PALETTE`; (2) no "Reset to defaults" control. "Not asked for" 1 and 2 below are answered by these.

Does what she asked (12-19): a + square and an x square in the picker's swatch grid, same shape as the swatches. No goal is touched (no refusal, rollback or undone edit). No track-rule rows added or removed.

## 1. Model

**Invariant: the picker's swatch row is one list, `colorPalette`, a player setting. `null` means "the defaults" (`LINE_PALETTE`); the first edit stores the whole list.**

- Where it lives: `LINE_PALETTE` in `game/palette.ts` stays as the built-in defaults. A new signal `linePalette` in `game/ui.ts` (beside `display`, `dock`) holds `string[] | null`. A computed `paletteColours` returns the stored list or `LINE_PALETTE`. `ColourPicker.tsx` reads it, so both of its callers (LineTitle, GroupInspector) get it with no change at the call site.
- Persistence: the player setting, a `palette` key in the existing STORE blob in localStorage (the `effect` at the end of ui.ts that already writes tab, theme, dock, build). Chosen over per-save because it is one field in a blob that is already read and written, needs no save-format change, no worker, no conversion, and players asked for "my palette", which follows the browser like theme and dock do. Per-save would touch SPEC 11, save load and the held-saves check for nothing. No VERSION bump (an absent key is the defaults). Storing `null` until the first edit keeps future default changes reaching players who never edited.
- Why nothing simpler: a setting is already one signal plus one field in the written object; there is no cheaper store.
- Auto-pick (`colourPick.ts#pickColour`) and the logo (`map/logoNetwork.ts`) keep using the built-in `LINE_PALETTE`. Reason: its spacing guarantee (every pair 19+ apart, T-223) and its index-based `BASIC` six are about the defaults, and it must still work when the player empties the row. See "Not asked for" 1.

## 2. Behavior

- **+** (`.swatch` shape, 24px, a "+" glyph in place of a color) adds the picker's current color (the hex shown) to the end of the list. A color already in the list is not added twice (the + does nothing). No cap beyond the grid wrapping.
- **x** (same shape, an "x" glyph) arms removal. While armed: the x square takes the `.on` accent border, every swatch gets a dashed outline or the cursor shows a cross (CSS only, one class `removing` on `.cpick-presets`). Clicking a swatch removes that color and **ends the mode (one removal)**. Clicking x again cancels. No Escape handler (check item, verified: LineTitle.tsx:95 and GroupInspector.tsx:92 close the whole editor on a capture-phase Escape unless the target is in `.name-edit`, so an Escape in the picker would close the editor; x again is enough). Why one removal: her words are "you can click any other palette color to remove it"; simplest to state and a stray click later can't delete anything. If she wants several in a row she clicks x again.
- Load validation: in ui.ts, next to the `foldedSettings` check (line ~325), keep `saved.palette` only if it is an array of `#rrggbb` strings (lowercased); else `null` (defaults). `[]` is valid.
- Armed mode also ends when the picker closes (it is local `useState` in `ColourPicker`, nothing stored).
- Defaults are removable like any color (her words). There is no "restore defaults" control (see "Not asked for" 2).
- **Every color removed**: the row shows only + and x. x does nothing and is dimmed (`disabled`) when the list is empty. + still works. The stored value is `[]`, which is kept (not read as "defaults"), so an emptied palette stays empty after reload. The hue strip, area and hex box are unaffected, so a color can always be picked.
- The existing `presets.length > 0` guard in `ColourPicker` goes: the + and x squares always show.
- Clicking a swatch outside x mode still commits that color as today.

## 3. Props change

`ColourPicker` loses its `presets` prop. Its only two callers pass `LINE_PALETTE`; the component reads `paletteColours` itself, so the list has one owner. If a future picker needs other swatches, the prop returns then (not added now).

## 4. Readers (grep of `LINE_PALETTE`)

| Reader | Uses | After |
|---|---|---|
| ui/inspector/LineTitle.tsx:6, :136 | passes as `presets` | import and prop removed |
| ui/inspector/GroupInspector.tsx:20, :231 | passes as `presets` | import and prop removed |
| game/colourPick.ts:4, :13, :15 | auto-pick over the defaults | unchanged (owner: palette.ts) |
| map/logoNetwork.ts:12, :274 | logo line colors by index | unchanged |
| game/palette.ts:10 | defines the defaults | unchanged |

New reader of `linePalette`: `ColourPicker.tsx` only. Writer: the two handlers in `ColourPicker.tsx` through two small setters exported from ui.ts (`addPaletteColor`, `removePaletteColor`). Persistence: `game/ui.ts` STORE `load()` type and the storing `effect`.

## 5. What the player will see

In the line colour picker's swatch grid (the one under the hex box), two extra squares at the end, same size and border as the swatches: a plus and an x. Plus adds the color shown in the hex box. X turns the grid into "click a color to remove it" for one click. Changes stay after reloading, in that browser, for every line and every save. Emptying everything leaves just the plus and x.

## Not asked for

1. Should the automatic color for new lines also follow the player's palette (skip colors they removed, use the ones they added)? Today it ignores it, so a player who removed red can still get a red line. I'd leave it as is for this task.
2. A "Reset to defaults" square or link for a player who removed everything? I'd skip it; the build has no place for it and she didn't ask.

## 6. Edit time

None: UI state only. No world scan, no cache, no save work. The setting is written by the existing effect (it already re-runs on any setting change).

## 7. Derived state

None. `paletteColours` is a computed over the one stored value.

## Deletes

- The `presets` prop of `ColourPicker`, the `LINE_PALETTE` imports and `presets=` arguments in `LineTitle.tsx` and `GroupInspector.tsx`.
- The `presets.length > 0` guard.

## 8. Strings (old -> new, game text American English)

Visible glyphs only, no words. Two new accessible names (aria-label, no hover tags; the squares are self-explanatory and a hover would repeat the label):
- `colourPicker.add`: (none) -> "Add color to palette"
- `colourPicker.remove`: (none) -> "Remove a color from palette"
Both in `i18n/messages/en.json` (and `i18n/context.json` entry) with the usual translation pass for other languages; no sources edit by hand if the pass owns it (builder checks how `colourPicker.hex` is handled and copies). Existing `data-tip={c}` hex tag on swatches stays. Changelog: one raw item, area "ui": "The line color palette has + and x squares to add colors and remove any color, saved in your browser." (`tools/changelog.py add`).

## 9. Production files

- `trainworld/app/src/game/ui.ts#load#linePalette#paletteColours#addPaletteColor#removePaletteColor` (plus the storing `effect`, and the setting read near `saved`)
- `trainworld/app/src/ui/ColourPicker.tsx#ColourPicker`
- `trainworld/app/src/ui/inspector/LineTitle.tsx#LineTitle`
- `trainworld/app/src/ui/inspector/GroupInspector.tsx#GroupInspector`
- `trainworld/app/src/ui/style-main.css` (`.cpick-presets` armed class, `.swatch.add`, `.swatch.rm`, disabled)
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`
- Docs: `trainworld/docs/ui-inspectors.md` (line ~315, "the palette swatches": add the + and x squares and the stored palette). Not ui-panels.md (check item, verified).

## Check items not taken

None; all three taken (Escape: dropped the handler; doc file: ui-inspectors.md; load validation: added).

## 10. Tests, done command, estimate

- No standing check. One scratch Node-free check in the scratchpad: with `play.mjs`, open a line's picker, press + (list grows by one, a repeat press adds nothing), press x then a default swatch (list shrinks, x mode ends), remove all (only + and x, x dimmed), reload (`?new=1` is fine, STORE is separate) and see the same row. One screenshot of the row.
- Done command: `npm run check --prefix trainworld/app`, then `node trainworld/checks/gates.mjs --change feature`.
- Budget row: UI: typecheck + 1 screenshot, no benchmarks.
- Estimate: about 40 minutes (her figure; small UI task, one landing, no shared-state risks).
- Builder: Astra (Neon if Astra is out of usage). App only.

VERDICT: simplest
