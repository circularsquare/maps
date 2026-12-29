# T-8361 · Star points, a shop button and smiling faces under Achievements

**The rule.** An achievement point is written as a number with a star after it, everywhere. The shop opens from a square button beside the total. Anita 12-29; her pictures: `artifacts/trainworld/scratch/achievements-panel/`. All in `ui/inspector/AchievementsView.tsx` unless named.

**Build it beside T-8345**, not after: that tree changes neither the view, its CSS, the tips nor the faces. Both add lines to `en.json`, `context.json` and "Achievements" in `docs/ui-windows.md`; whichever lands second keeps both.

## Steps

1. **One star for goals and points.** Goals pay points and the 10% goal, the one drawn as a star, pays exactly 1. They stay apart by the number: a points star always follows one, a goal's star (city list, goal tick, notice) stands alone. It is `Icon.star` in `map/icons.tsx`, unchanged: a filled star on 16 units, 13 px in the accent color as in the Cities list. `Points({ n })` draws number and star, with `role="img"` and `shop.points` as its `aria-label`.
2. **In hovers.** `ui/tip.ts` gets `tipPoints(n)`: the number, a space and a control character (`\u0014`, unused today) that `appendText` draws as `Icon.star` with `render(h(...))`, as `map/joinButtons.ts` does. Used by `withShare` (medals and empty places) and `goalTip` in `ui/GoalTicks.tsx`. Notices show no points, so they don't change.
3. **The totals row**: medal 5/35 at the left; at the right "Total 41 ★" and then the button. The balance in the shop: "Unspent 31 ★". Prices: "10 ★". The hovers on a price and on Buy only repeat the price, so they go; "Not enough points" and the Return hover stay.
4. **The shop button**: `btn icon`, 24 px square with a 16 px icon, bordered like the trophy button (`.lb-open`). Hover and `aria-label` "Achievement shop"; open, it has `on` (tint and accent border) and `aria-expanded`. `open` moves up from `Shop` to `AchievementsView`, and `Shop` is drawn under the row only while open. The rule line now under the shop goes under the row, or under the shop while it is open.
   New `Icon.shop` in `map/icons.tsx`, a shop front with an awning, drawn as the icons around it and set D are (1.5 stroke, lines on whole pixels): `M3.5 2.5h9l1 4h-11zM2.5 6.5a1.83 1.83 0 003.67 0 1.83 1.83 0 003.66 0 1.83 1.83 0 003.67 0M3.5 9v4.5h9V9M6.5 13.5v-3h3v3`. `Icon.building`, a roof on posts, stays the station building's.
5. **Three faces, all `mood: "happy"`**, drawn by `sprite` in `map/faces.ts` as now. `Picture` takes the rest of the look: left long black hair on brown skin (`hair: "long", tint: 1, skin: 4`), middle no hair on the yellow face (`skin: -1`), right short brown hair on light skin (`hair: "short", tint: 0, skin: 1`). These are looks riders have. The small pictures in the list stay as they are.
   Riders have no hair under the conductor, cowboy, frog, wizard and crown hats (`hats`' `hair: false` in `game/shop.ts`), and their drawings don't cover it. For those, `sprite` clips the hair to below `my - 12`, so it comes out from under the hat. No rider on the map has both, so the map stays as it is.
6. **Space**: the title gets `ach-title`, 8 px margin below. Other panels' titles don't change.
7. **Phone**: the row wraps (`flex-wrap`) if a translation is long; total and button stay together. At 320 px "1,255 ★" and the button fit beside the medal count.

Not in it: her message stops at "also clicking" and she is being asked. If the answer is about the pictures or the button, it changes step 4 or 5 only.

## Strings

`shop.total`: Total points -> Total. `shop.unspent`: Unspent points -> Unspent. `shop.title`: Achievement shop, unchanged, now the button's hover. `shop.points`: unchanged, now for screen readers only (hovers and prices: "10 points" -> "10 ★"). `goalTicks.points`: "2 achievement points" -> "2 ★", key removed. Unchanged: `shop.totalTip`, `shop.unspentTip`, `shop.short`, `shop.returnTip`. Update the notes in `context.json`. No changelog item: the shop isn't published yet.

Docs: `docs/ui-windows.md` "Achievement shop" (star, button, "preview all three moods" -> three riders). `wiki/achievement-shop.md`: "open the Achievement shop" -> "click the shop button"; "how a happy, tired or sad rider looks in that hat" -> "that hat on three riders"; then `venv/Scripts/python.exe trainworld/tools/wiki_build.py`.

Tests (UI row): `npm run check --prefix trainworld/app` and one screenshot of the open shop, light, all eight hats on the three faces, with a medal's hover. `node trainworld/checks/gates.mjs --change feature`. Nothing runs per edit.

## After the check (this wins over the steps)

- **Which hats clip the hair:** exactly those with `hair: false` in `game/shop.ts` (conductor, cowboy, frog, wizard). The crown has `hair: true` on master, so it isn't clipped and map riders with a crown stay as they are. Read the field, never a list of names.
- **Screenshots:** the preview shows one hat at a time. One picture of the panel with the shop open (light) and a medal's hover, and one sheet of all eight hats on the three faces, put together from the game's own preview. Both go to Anita.
- **"also clicking":** Anita, 12-29: "sorry i forgot, dont think it was important". Nothing to add.

## Production files

- `trainworld/app/src/ui/inspector/AchievementsView.tsx`
- `trainworld/app/src/ui/achievements.css`
- `trainworld/app/src/ui/tip.ts`
- `trainworld/app/src/ui/style-main.css`
- `trainworld/app/src/ui/GoalTicks.tsx`
- `trainworld/app/src/map/icons.tsx`
- `trainworld/app/src/map/faces.ts`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-windows.md`
- `trainworld/wiki/achievement-shop.md`
- `trainworld/wiki/read/achievement-shop.md`
