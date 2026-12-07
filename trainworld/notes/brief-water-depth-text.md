# Brief: water-depth-text (T-2754 player text pass)

You are `water-depth-text`, a Gemini Neon worker doing the player-text pass for T-2754, in tree `.tw-trees/water-depth`
(the previous worker's code is there, uncommitted; don't change code beyond the strings). Read trainworld/CLAUDE.md
"Player text" and Anita's voice rules it points to (her global CLAUDE.md "User-facing text").

The cross section's close-up (app i18n keys under `lineProfile`) now shows water depth. Strings now:
- new `lineProfile.waterDeep`: "Water at sea level, {depth} deep" / "Water {height} above sea level, {depth} deep"
- `lineProfile.track` (existing): "Track at -1, 18 m under the water"

Anita (12-06): "i dont like '18 m under the water', would rather do '18m below surface'". Apply her wording to the
track string, then make the water strings read consistently with it (same unit style: she wrote "18m" with no space;
check how other close-up strings in the same panel write metres and follow the panel unless that clashes with her
example, and say which you chose). Keep them short and plain; no new information.

Update en.json and every locale's messages and sources files the i18n setup uses for these keys (translate the new
wording; same keys), and `i18n/context.json` if it describes them. Run `node trainworld/checks/i18n.mjs` (only faults
about these keys matter; list them) and `npm run check --prefix trainworld/app`.

Report: every string old -> new exactly as shown in English, the unit style chosen and why, and the check results.
