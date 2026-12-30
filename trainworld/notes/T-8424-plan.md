# T-8424 plan: two unused app features are deleted

Found by a Neon search on 12-30; check each caller yourself with `git grep` first. A real caller: stop and report.

1. **Timetable layouts B and C.** The signal `groupLook` ("a", "b", "c") in ttRows.ts is "a" and never written (the edit op of the same name is another thing and stays). So `lanes` is always false, `TtRow.station` never null, `lane` always -1, `first` always true. Take out the signal, the other two layouts' rows, `pickLanes`, the lane rules in TrainTable.tsx and `.tt-lane`, `.tt-rule`, `.tt-body.lanes` in style.css. `groupTable` returns the two lists of station ids.
2. **Sign out and remove games.** `signOutRemoving` has no caller since T-1851, so `REMOVE_KEY`, `removing`, `removeOnStart`, `removeOtherAccountSlots` and `forgetScoreSlots` are never reached. All go, with the comment in AccountPanel.tsx and the mentions in ui-windows.md and architecture.md. Plain `signOut()` stays exactly as it is.

**Proof.** Typecheck, app tests, gates; one game run: a line group's Detailed schedule both ways, the picture the same as on master.

No strings (list any that lose their last use, they go too), no changelog.

## Production files

- `trainworld/app/src/ui/inspector/TrainTable.tsx`
- `trainworld/app/src/ui/inspector/ttRows.ts`
- `trainworld/app/src/game/accountGames.ts`
- `trainworld/app/src/game/account.ts`
- `trainworld/app/src/workers/saveFile.ts`
