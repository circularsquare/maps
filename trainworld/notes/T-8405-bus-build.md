# T-8405, buses part: built

Branch `claude/t-8405`, on master `13f43575a`. Points 1 to 5 of the plan's "Buses part", nothing of trams and trains.

**How each save opens** (`busesOppositeOf` in `game/runningSide.ts`, called once in `openSave`)
- The field is there: as it says, also after a switch of side in Settings.
- No field, begun from a real network (`lineage.real`): worked out from the start country's roads and the side trains keep now, and
  saved from then on. A new game and one from before this change go the same way.
- No field and no `lineage.real` (older saves, empty games, a network's file opened by hand): one side for all, and no field is saved.
- Copies and shared saves bring the field, or the lineage and start it is worked out from.
- A real network whose start zone no longer exists keeps the game's side, as its country isn't known.

`true` and `false` are both stored: without the `false`, a later switch of side would make the next load work it out wrong.
A version of the game from before this says a save with the field is from a newer version, as the plan expects.

**Tests.** New `game/runningSide.test.ts`: the two country lists, the seven networks before and after a switch, London, an old save, and a save
sent through Community and copied with no field, true and false. All 132 app tests pass, typecheck clean on fresh WASM.

**Not done:** the screenshot, as there is no city data here. Steps:
1. New game, Sandbox, Rome's real network. Settings shows the left side.
2. Draw a bus line the player's way as a loop that runs one way, on ordinary streets, with four stops or more.
3. Zoom in until its stops show rings: the half on the **right** of the way the buses go is filled. The bus panel's stops list
   fills the same half when read along the direction of the list, and a one-way stop in the stop tool too.
4. Settings, switch the side: the question names no side any more. Afterwards the **left** half is filled in all three.
5. Save, reload: still the left. The same loop in New York from an empty start stays on the game's side throughout.
