# T-8062 plan: only the game's own errors stop a start

Cause and evidence: notes/phone-setup-error-2026-12-27.md. After T-8049, which changes LoadingScreen.tsx too.

**Rule:** while the page sets itself up, a window error stops the start only when it comes from the game's own files.

1. `LoadingScreen.tsx`, the start's `error` listener: leave out an event whose `filename` is empty or on another origin, and "Script error." without
   an error object. The graphics-lost path beside it stays as it is.
2. The crash line says where it came from: "(window)" there, "(start)" in `main.ts` `startFailed`.
3. `crashCount.ts`: in Safari's "(evaluating '...')", keep the text when it is only a chain of names (letters, digits, `_`, `$`, `.`, brackets).
   Nothing else is kept: a string a player typed never reaches a crash row.

**Check:** a unit test for 1 and one for 3; typecheck; gates. No game run. No new strings. Changelog: one fix item for players in in-app browsers.

## Production files

- `trainworld/app/src/ui/LoadingScreen.tsx`
- `trainworld/app/src/game/crashCount.ts`
- `trainworld/app/src/main.ts#startFailed`
