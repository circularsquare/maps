# T-7825: a setting to split track with a double click

Anita, 12-25: "someone keeps requesting bringing back double click on a track segment to split it (currently we use "p" shortcut). we could add this as a setting maybe? ... i guess we have the legacy time speed controls. so we can put in "double click on track to split" under the "game" ection for now and later if we add a third "controls" thing we can split it off into a settings section ig."
Asked on Discord: 1585760338723479683.

## Rules

- Off by default. With it off nothing changes.
- On: a mouse double click on track with the Select tool splits the piece where you click, built or blueprint, through the same function and refusals as P (Add point), instead of picking the stretch out to the nearest junctions. Shift + double click still picks the stretch. Touch, the other tools and a double click on a station stay as they are.
- Its first click still picks the piece, as today; the split then follows the pick as P's does.
- One setting read in one place: the code that decides what a double click on track means, not a second listener beside it.
- T-5541 (2026-12-06) took the old double click out because one double click both picked the stretch and tried to split, so the alert "Too close to the end of a piece of track" fired at people who only wanted to select. With the setting on only the split happens, so the alert is right there.
- Undo takes back the split in one step.

## Text (Settings, Game, beside "Use legacy time speed controls")

- Checkbox: "Double click on track to split it"
- The Select tool's hover says "Double click track to select out to the nearest junctions." It is wrong with the setting on: drop that line then.

## Check

Typecheck and one game run: setting off (stretch picked), on (built piece splits, blueprint piece splits, too near an end gives the alert, Shift + double click picks the stretch, a station's double click as before), undo. Changelog item, area controls or track.
