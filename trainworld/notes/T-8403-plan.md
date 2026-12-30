**Call made mid-build, 12-30 04:07 (orchestrator, to t8403):** Your reading is right and your way is the plan now: keep the numeric cash widths as they are, language ones too; size the Sandbox word by itself (its own width by its text, no reserved number width); give the mode split a minimum that holds its bar and its percentage, so it gives way before the city's name does and nothing overlaps. Then the pictures: top bar in Japanese, German and English, sandbox and with cash, at 1400 and 1024 px wide, before and after; and the line list with cut names told apart as pictures only (Fukuoka, JR Kagoshima Main Line's two parts), with the cheapest idea first: cut in the middle so the end of the name stays. Typecheck, gates. Report 'Code written'.

VERDICT: simplest

## Now
- **Top bar**: `<div class="cash sandbox">` (`TopBar.tsx:212`) inherits `.cash`'s fixed `width: 4.7em` (`style-main.css:88`, `min-width: 5.2em` in `ja`, `5.8em` in `de/ru/tr/fr/es/pt`, `6.2em` in `ar`) with `#topbar`'s `white-space: nowrap` (`style-main.css:8`) and no clip. Only `.split` (`flex: 1`, `style-main.css:22`) gives way today, and it never shrinks for `.cash` overflow because `.cash`'s box stays fixed, so text wider than `.cash` spills across the 14 px gap and `.clock`'s 14 px padding into `.clock` at **every** window width (1280, 1600, and the ≤700 px two-row grid).
- **Line list**: `.line-name` (`LinesTab.tsx:421,789`, `style.css:461,494`) uses end-only `text-overflow: ellipsis` while every other column is fixed width (`style.css:479-520`). `fitMoney()` (`LinesTab.tsx:459-468`) only drops Money below `92 px` of chip+name (~60–72 px for the name at 1600 px in `ja`, ~54 px in a group), so long shared prefixes cut off the distinguishing end (JR Kagoshima Main Line's two parts look identical).
- **Longest strings**: `topBar.sandbox` — `ja` `"サンドボックス"` (7 full-width chars, ~7 em, widest on screen), `fr` `"Bac à sable"` (11), `pl` `"Piaskownica"` (11, also overflows `4.7em`), `ar` `"الوضع الحر"` (10), `ru` `"Песочница"` (9). `linesTab.col*` — `colRiders`: `pl` `"Pasażerowie"` / `pt` `"Passageiros"` (11), `ca`/`it` (10), `de` `"Fahrgäste"` / `es`/`fr`/`id`/`ru` (9); `colMoney`: `pt` `"Dinheiro"` (8), `pl` `"Finanse"` (7); `colTrains`: `ar` `"الأسطول"` (7), `de`/`fr`/`id`/`it` (6), `ja` `"車両数"` (3 full-width).
- **General rule (one for every language, no per-language special case, no new strings)**: In `#topbar`, `.split` (`flex: 1`, shrinking `.bar-box` to `min-width: 60px`) gives way first and `.city` (`flex: 0 1 auto; min-width: 0`) gives way second; `.cash` uses `width: auto` with `min-width` only for ticking cash. In the line list, cut names in the middle rather than reclaiming unused column width: reclaiming via subgrid only frees ~20–35 px in `ja` (0 px in `de`/`pl`/`ru` with wide headers) and still collapses shared-prefix names, whereas a two-span flex middle cut keeps start + `…` + end distinct in every language (and RTL) without rewriting the list to subgrid.

## Change
1. In `style-main.css`, change `.cash` (`:88`) to `width: auto; min-width: 4.7em`, `.cash.cash-wide` (`:87`) to `min-width: 6em`, and `.cash.sandbox` (`:381`) to `min-width: 0` so Sandbox takes its exact width and never overflows `.clock`.
2. In `style-main.css`, change `.city` (`:20`) from `flex: none; width: max-content` to `flex: 0 1 auto; min-width: 0` so if `.bar-box` hits `60px` just above the 700 px breakpoint, `.city` gives way second (wrapping to 2 lines) instead of pushing `.clock`/`.speed` out.
3. In `LinesTab.tsx`, render `.line-name` (`:421`, `:789`) with a helper that splits names longer than 8 code points into `<span class="ln-head">` + `<span class="ln-tail">` (last 4 code points), keeping the full name in `data-tip` (on group rows too).
4. In `style.css`, make `.lines-box .rows .grow.line-name` (`:494`) `display: flex; min-width: 0; overflow: hidden` with `.ln-head { flex: 0 1 auto; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap }` and `.ln-tail { flex: 0 0 auto; white-space: nowrap }` so fitting names look unchanged and overflowing names cut in the middle.
5. In `LinesTab.tsx` `fitMoney()` (`:465`), raise the base `92` to `116` so Money drops slightly earlier when columns leave too little room for both head and tail.

## What could go wrong
- Just above 700 px wide with a long city name and long Sandbox word, `.city` could wrap to two lines; it already supports 2-line clamping with hover.
- Inside a deeply nested group in a very narrow dock, a 4-char full-width `.ln-tail` (~56 px) could squeeze `.ln-head` to `…` alone; raising `fitMoney()` to `116` (and capping `.ln-tail` if needed) keeps both parts visible.
- `rtlCss.test.ts` rejects physical left/right overrides over logical bases; using flex with no physical directional properties keeps RTL clean.

## Checks
- Typecheck and RTL CSS test: `npx tsc --noEmit` in `trainworld/app` and `npx vite-node src/ui/rtlCss.test.ts`.
- One game run: `node trainworld/checks/play.mjs` (plus sandbox + real network with long line names to verify no top-bar overlap and distinct cut names).
- Pictures: capture the top bar (in sandbox) and the Lines tab in `ja`, `de`, and `en` at both `1280` and `1600` px wide (headless Chrome / `trainworld/checks/l10n-shots.mjs` at both widths) and inspect them.

## My calls (these win over the steps)
- **Top bar, steps 1 and 2:** build and land, after t8346 is on master (style-main.css). The ticking cash must not move the clock as its digits change: `min-width` for cash as wide as today's box in every language, only Sandbox takes its own width.
- **Line list, steps 3 and 4:** cutting in the middle changes how every long name in every language looks, so it is built in the same tree but lands only after Anita has seen a picture (English, Japanese and German lists, today beside new). Don't split a word written in a joined script (Arabic) into two boxes: letters would lose their joined forms. If that needs a special case, cut at the last space or hyphen for every language instead and say so.
- **Step 5 is dropped:** Money doesn't go earlier for this.
- Astra, about 40 minutes.

## Production files
- `trainworld/app/src/ui/style-main.css`
- `trainworld/app/src/ui/style.css`
- `trainworld/app/src/ui/LinesTab.tsx`
