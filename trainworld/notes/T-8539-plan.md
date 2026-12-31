# T-8539 plan: the world transit bar counts only active cities

Trivial (25 minutes, Sonnet, logic). From notes/code-health-2026-12-31-app.md, finding 5; check it against the code first.

1. **One list of cities:** `TopBar.tsx` hands `builtCities().keys()` to `citiesTransit`, `worldTotals.ts` uses `activeBuiltOf(world.value)`. The world figures come from
   one list, `worldTotals`'s. A player with an inactive city sees the bar's split by mode change to match the total beside it.
2. **One rename box in lists:** the three copies of the name input in `LinesTab.tsx` (two) and `StationsTab.tsx` become one small component in `listParts.tsx`, with
   the guard `NameEdit.tsx` has, so that Escape never saves the typed name. If `NameEdit` itself fits, use it and add nothing.
3. **Unused export:** `ALL_CITIES` in `Cities.tsx` goes, if a grep still finds no reader.

**Check:** typecheck, `worldTotals.test.ts` with one case that has an inactive city (fails before the change), gates, one screenshot of a line being renamed in the
list. No strings. Changelog: one item for 1, if inactive cities are in the published game; none for 2 unless Escape saves the name today.

## Production files
- `trainworld/app/src/ui/TopBar.tsx`
- `trainworld/app/src/game/worldTotals.ts`
- `trainworld/app/src/ui/Cities.tsx`
- `trainworld/app/src/ui/LinesTab.tsx`
- `trainworld/app/src/ui/StationsTab.tsx`
- `trainworld/app/src/ui/listParts.tsx`

VERDICT: simplest
