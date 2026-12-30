### Simplicity check

The model is simple and direct: `Points` and `tipPoints` render straight from existing `total`, `unspent`, `price`, `awards`, and `GOAL_POINTS`; `open` is plain local `useState(false)` in `AchievementsView`; and `clipHair` reads `!hat.hair` directly from `hats` in `shop.ts`. No derived-state repair or extra stage.

---

### Findings to fix

1. **Every point star drops onto its own line below the number (`display: block` inherited from global `svg`)**
   - **Files & lines:**
     - [style.css](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/ui/style.css#L131-L132): global `svg { ... display: block; }`
     - [style-main.css](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/ui/style-main.css#L590-L591): `.ach-points { white-space: nowrap; }` and `.ach-points svg { width: 13px; height: 13px; vertical-align: -2px; color: var(--accent); }` — missing `display: inline-block;`
     - [AchievementsView.tsx](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/ui/inspector/AchievementsView.tsx#L82-L84) (`Points`) and [tip.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/ui/tip.ts#L185-L189) (`appendText`): both place `<Icon.star />` inside an inline `<span class="... ach-points">`.
   - **Player's path:** Open **Cities** -> click the **Achievements** medal button. On the totals row (`Total 41 ★`), inside the shop (`Unspent 31 ★` and every hat price `10 ★`–`50 ★`), and in every medal or region-goal hover, the block-level `<svg>` breaks out of the inline `<span>` onto a new line below the number, and `vertical-align: -2px` has no effect. (Adding `display: inline-block;` to `.ach-points svg`—matching `.modes-panel :is(td, thead, .modes-key) svg` in [style.css](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/ui/style.css)—fixes all of them.)

---

### Check against the 5 points

1. **One form for points, screen readers, removed key:**
   - All achievement point displays use `Points` ([AchievementsView.tsx](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/ui/inspector/AchievementsView.tsx#L82-L84), [L103](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/ui/inspector/AchievementsView.tsx#L103), [L111](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/ui/inspector/AchievementsView.tsx#L111), [L148](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/ui/inspector/AchievementsView.tsx#L148)) or `tipPoints` ([AchievementsView.tsx](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/ui/inspector/AchievementsView.tsx#L34), [GoalTicks.tsx](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/ui/GoalTicks.tsx#L28), consumed by [GoalTicks.tsx](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/ui/GoalTicks.tsx#L42) and [CityDetails.tsx](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/ui/inspector/CityDetails.tsx#L89)), aside from Finding 1 breaking the inline layout.
   - `Points({ n })` sets `role="img" aria-label={tr("shop.points", { n })}` so screen readers announce e.g. "10 points". (Minor note: in [tip.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/ui/tip.ts#L185-L188), `.tool-tag` has `role="tooltip"` without `aria-describedby` wiring, and the rendered `<Icon.star />` inside `<span class="ach-points">` has no text or `aria-label`, so its text content is just `"10 "`.)
   - `goalTicks.points` is removed from `en.json`, `context.json`, and `GoalTicks.tsx`; no code reads it.

2. **Hair clip (`faces.ts` / `shop.ts`):**
   - Clean. [faces.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/map/faces.ts#L178) computes `const clipHair = h && acc && hats.some(hat => hat.id === acc && !hat.hair);` directly from `hats` in [shop.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/game/shop.ts#L41-L50) (`crown` has `hair: true`, so it is not clipped).
   - Map riders go through `pickLook` ([faces.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/map/faces.ts#L140)), which only assigns hair when `!acc || acc === "shades" || hat?.hair`, so `clipHair` is never true on the map. No notice or other caller uses `sprite()`.
   - (Note: [faces.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/map/faces.ts#L179-L196) keeps the face circle inside the `y >= my - 12` clip, which is fine visually because all four `hair: false` hats in [riderHats.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/map/riderHats.ts#L96-L170) cover down past `my - 12`.)

3. **`tip.ts` control character (`\u0014`):**
   - **Raw display / copied hovers:** All callers of `tipPoints` write only to `data-tip`, which `tip.ts` always parses through `lineEl` -> `appendWithKeys` -> `appendText` ([tip.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/ui/tip.ts#L180-L195)), replacing `\u0014` with the star `<svg>`. It is never shown raw in `.tool-tag` or in copied hover text.
   - **Player text:** [NameEdit.tsx](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/ui/inspector/NameEdit.tsx#L75) only calls `.trim()` without stripping `[\u0000-\u001f]`, so a player who pastes U+0014 into a station or line name (or imports a save JSON with `\u0014` in a name) would get an accent star icon in hovers displaying that name—same exposure as `tip.ts`'s other in-band control characters, though `\u0014` is a single unbracketed character.

4. **Shop button:**
   - Clean. Native `<button>` ([AchievementsView.tsx](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/ui/inspector/AchievementsView.tsx#L149-L150)) with `aria-label={tr("shop.title")}`, `aria-expanded={open}`, keyboard-operable with default focus ring intact and focus retained on toggle.
   - Closing the achievements window unmounts `AchievementsView` ([Inspector.tsx](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/ui/inspector/Inspector.tsx#L37)), and changing games clears `selection.value = null` ([clockClient.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/workers/clockClient.ts#L1289)), resetting `open` to `false`.

5. **Phone width, dark theme, long translations:**
   - `.shop-totals` wraps (`flex-wrap: wrap`), `.shop-actions` stays right-aligned (`margin-inline-start: auto`, RTL-safe) with the 24×24 square button (`min-width: 24px`) beside Total, `.shop-balance` uses `text-align: end`, and all colors use theme tokens (`--accent`, `--tint`, `--rule`, `--bg`, `--text`, `--muted`) ([achievements.css](file:///C:/Users/anita/projects/maps/.tw-trees/t8361/trainworld/app/src/ui/achievements.css#L6-L21)). Once Finding 1 is fixed, phone width, dark theme, and long translations are clean.

VERDICT: FIX 1
