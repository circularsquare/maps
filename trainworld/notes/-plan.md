# The percent is back on the loading card over the map

Anita, 12-29, about the card over the map (tram drawing, "Loading...", bar, "About 3 min left"): "wait why did we get rid of the % from this loading card..? i only wanted it removed for the one that shows while opening the page and waiting to enter the main menu."

1. 338535498 (T-8226) took the percent off every loading card. Put back exactly what it removed for the card over the map (`git show 338535498`: LoadingScreen.tsx, loading-card.css, ui-panels.md): same place, size and wording as before that commit.
2. The card that shows while the page opens, before the main menu, keeps the bar alone. "Loading..." with its dots stays on both.
3. One rule in the code for which card it is: the state the card already knows (a game is being opened, or the page itself), no second flag.
4. The hover "{pct}% loaded" goes from the card over the map only if it was not there before that commit; otherwise as it was.
5. No new strings. Changelog: if T-8226 has a line in changelog/next.json about the percent, make it say the opening page only. Typecheck, gates, one screenshot of each card (light).

## Production files

- `trainworld/app/src/ui/LoadingScreen.tsx`
- `trainworld/app/src/ui/loading-card.css`
- `trainworld/app/index.html`
- `trainworld/app/src/game/loadBar.ts`
- `trainworld/app/src/game/loadBarCore.ts`
- `trainworld/app/src/game/loading.ts`
