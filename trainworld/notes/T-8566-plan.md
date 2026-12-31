# T-8566 plan: Share works with no city ticked on the schematic

Written 12-31 against master 7427e09dd and tree t8524 (T-8524, not landed). Read in the code, not run.

## Is the claim right?
Yes, and it is wider than the task says: **Share fails the same way with the schematic open.** The daily update meets it too.

What happens, on master (paths under `trainworld/app/src/`):
1. Unticking every city saves the choice `["none"]` (ui/DiagramButton.tsx:87, `NO_CITIES` at workers/saveFile.ts:1888). It is kept in the save (workers/clockSaveOpen.ts:417), so it lasts after a reload.
2. Share asks the clock worker for the whole network: `whole: true` (diagram/view.ts:959).
3. `postDiagram` builds the whole network's graphs only from a cut: `const whole = c && postCfg.diagramWhole ? ...` (workers/clockPost.ts:73). With no city, `c` is null (:71), so it sends no graphs, `cut: true` and no `whole` (:72, :75).
4. The page has nothing to lay out. `shareReady` returns because `wholePlan` is null (view.ts:729). This is reached with the schematic closed (view.ts:1069-1072) and open (`send`, then `pump`, view.ts:1068 and 801).
5. After 5 minutes (`SHARE_WAIT_MS`, view.ts:147) the share gets null and the player reads "The diagram could not be drawn. Try again." (`community.errDraw`). Trying again fails the same way.

With the schematic open, its own Share button is hidden while nothing is drawn (`diagramReady`, DiagramButton.tsx), but Share network on the game's card is still there.

**With T-8524:** the same. Its diff to `postDiagram` adds only the `ask` number to the message; the `whole` line is unchanged.

**The daily update:** it draws through the same `makeShare` and `diagramForShare`. It waits 5 minutes, gets null and throws; `runDaily` catches that and looks again an hour later. So such a game never updates, nothing says so, and it tries about once an hour while the player is away, not once a day.

Who meets it: the city list shows for networks in 2 or more cities (DiagramButton.tsx:128), and the player must have unticked all of them. How many have is not known.

## Simplest model and invariant
- **Invariant: when a share asks for the whole network, the clock worker sends it, whatever cities are chosen.**
- In `postDiagram`, the whole network's graphs are built when they are asked for and what is shown is not already the whole network: some cities (`c`) or none (`none`). Today only the first is tested. The message's `cut` flag already uses exactly that test (clockPost.ts:75), so both should read one value.
- The page needs no change. It then takes the path it already has for chosen cities: lay out the whole network without showing it, answer the share, and leave the empty schematic empty.
- **Why not simpler:** it is one condition. A guard on the page that gives up sooner would only make the failure quicker. Clearing the choice before a share would change what the player set.

## Readers
| Thing | Read at | After |
|---|---|---|
| `postCfg.diagramWhole` | workers/clockPost.ts:73, set at workers/clock.worker.ts:1182 | same |
| the message's `whole` | diagram/view.ts:995, 1064-1066 | same, now also filled with no city |
| the message's `cut` | diagram/view.ts:995, 1068 | same value as today |
| `postDiagram` called | clock.worker.ts:1183, 1196; clockFollowUp.ts:161; clockMain.ts:1173 | same |

The cousins are fine: chosen cities whose lines have no run of two stops give `c` null without `none`, so the whole network goes as `graphs` with no `cut`, and the share takes that. A network with nothing to draw gives an empty list, and the share fails at once (view.ts:731).

## Deletes
None. Track rules: 0 rows added, 0 removed.

## What the player will see
Share network works for a game whose schematic has no city ticked. It takes as long as for any other network, and the shared drawing is the whole network. The schematic itself stays empty until a city is ticked. A game set to update once a day does so with no city ticked too.

No text in the game. One changelog item, since the fault is in the published game: "fixed sharing a network when no city was ticked on the schematic" (`--area community --fix`).

## Edit time and derived state
- Nothing is added to an edit without a share waiting. While a share waits with the schematic closed, T-8524 stops the graphs as soon as they arrive (`whole` is now there, so its test passes). With the schematic open, an edit during the share builds the whole network again, as with chosen cities today.
- Derived state: none. Goals: none made less true.

## Tests
No standing check and no unit test: `postDiagram` needs a live clock worker, and one game run shows it. No account and no server are needed, because `diagramForShare()` can be called in the page, as `artifacts/trainworld/scratch/t8524/second.js` does.

One game run on the typical save (`checks/player-saves.json`), own Vite. Set `diagramCities` and ask for a drawing each time:
1. every city, schematic closed: note the numbers of lines and station names;
2. `["none"]`, closed, after a reload so no earlier layout is in hand: a drawing with the same numbers;
3. `["none"]`, open: the same numbers, and the canvas is still empty afterwards;
4. one city, closed: the same numbers (this works today and must still).

If 2 or 3 gives null, stop and report the message the page got.

Then `npx --prefix trainworld/app tsc --noEmit`.

## Done when
All four drawings have the same numbers of lines and names, the typecheck passes, and docs/ui-diagram.md says Share network asks for the whole network "with cities chosen, or none".

## Production files
- `trainworld/app/src/workers/clockPost.ts#postDiagram`
- `trainworld/docs/ui-diagram.md`
- `trainworld/changelog/next.json`

## Time and builder
About 20 minutes, most of it the game run. After T-8524 lands: its diff changes the line two below this one, so building both at once would conflict. Builder: Sonnet. It can share a landing with the game half of T-8557.

VERDICT: simplest

## After the check (orchestrator, 12-31; overrides the text above)

From `T-8566-check.md`: with the schematic open and no city ticked, a share or a daily update must not show "Calculating diagram" on the empty schematic. In
`trainworld/app/src/map/diagram/view.ts` the progress line is guarded: it shows only when cities are ticked (`plan.length`). That file's progress handler is a production
file too (add it with `--files` if the brief asks). Step 3 of the game run also reads that the canvas stays empty and `diagramProgress` stays null.
Built in one landing with T-8557's game half, after T-8524 is on master.
