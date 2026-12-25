# T-7825: a setting to split track with a double click

**Call made mid-build, 12-25 13:29 (orchestrator, answering t7825's question 1):** Both: Select (4) and plain selecting with no tool, since most players double click track with no tool on; my plan named only the first, the rule is a mouse double click on track wherever it picks the stretch today. Shift + double click keeps picking the stretch in both. Following a train and a line's track being traced or edited come first, as today: with a line picked or being edited, a double click does what it does now. The text files are still held; build all else and report 'Ready but for texts'. Question: "T-7825: Docs distinguish Select (4, blueprint) from plain selecting (no tool, select). I plan to change only Select (4) as specified, leaving plain selecting alone. Please confirm scope and tell me when en.json, context.json and next.json are free for the final text step, or whether to report Ready but for texts."

**Call made mid-build, 12-25 13:40 (orchestrator, to t7825):** Good, clean result. Put the texts in now, only your own lines of en.json, context.json and next.json; t7739 and t7681 change other lines and whoever lands later rebases. Then typecheck, gates, and the Settings screenshot again. In the same game session try the two paths you haven't: a double click on a moving train still follows it, and with a line being edited a double click on its track does what it does with the setting off. Report ready to land, Fate: done.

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
