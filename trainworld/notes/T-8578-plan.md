# The six app fixes of the 0.6 release review

Source: `notes/release-review-0.6.md` (mend 1; can wait 1, 2, 3, 6, 13, 16). Each finding came from reading: read the code first, and drop an item with its reason if the finding is wrong. No new rules, no new strings
unless one is named here.

1. **The price of trains bought on opening is wiped by "Switch to Metro"** (`ui/ToolNotes.tsx`, `run` and the `loadBought` effect). `run` takes `loadBought` first and says both texts together, after a refusal too. The player
   must be able to read what the bought trains cost, whatever they answer. With it, item 6: if the question for the cars fails, the switch says so the way its other two checks do and never leaves its price out silently.
2. **Rebuild button stays off** (`game/rebuild.ts` `fetchRebuildQuote`): a question called off by a save or a tab switch is asked again, as `game/quotes.ts` does on `SKIPPED_QUERY`. Use the same helper if there is one.
3. **Demand window on a phone** (`ui/DemandSheet.tsx`): tapping a curve shows its number and it stays after the finger lifts, the way `CountryArcs.tsx` does it. Mouse behaviour stays.
4. **Draw bar on a narrow phone** (`ui/style-main.css` `.draw-bar .tb-row`): it wraps, so every button can be reached at 360 px in German.
5. **Share window opened before the player's shares arrive** (`ui/Community.tsx` `ShareAsk`): "Update daily" waits for them, an untick stays, and a quick Share doesn't turn it on by itself.
6. **New game while a real network downloads** (`ui/NewGame.tsx` `go`): the last city picked opens, never the first one.

## Production files

- `trainworld/app/src/ui/ToolNotes.tsx`
- `trainworld/app/src/game/rebuild.ts`
- `trainworld/app/src/ui/DemandSheet.tsx`
- `trainworld/app/src/ui/style-main.css`
- `trainworld/app/src/ui/Community.tsx`
- `trainworld/app/src/ui/NewGame.tsx`

## Checks

Typecheck, gates, the app tests near these files. One game run on the tree's own Vite: a phone at 360 px in German (draw bar, a tapped Demand curve), and the Rebuild button after a save. Item 1 on an old save that buys trains
on opening if one is quickly found under artifacts/trainworld/saves; else say it was only read. Two pictures at most. Nothing is shared to the server in a check.
