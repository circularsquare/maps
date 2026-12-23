# T-7570: name the stopped lines on a card, don't mend them at load

Read from code, notes and logs only. Nothing was run, and I had no way to write a file here, so this reply is the plan.

## Context

Games converted from 0.4 by the first beta can hold about 100 stopped lines. Nothing tries them again at load, and no card names them.

**Recommendation:** one small landing after 0.5.1. Opening such a game shows the existing save update card, with its stopped lines and how to fix them. No mending at load.

**This doesn't cover the copy Anita reported.** That copy is at save level 110, and the brief rules out touching games saved on 0.5.0.3 or later. Its ways out:
- Open the community game (vnf283we) again. It converts with 0 stopped lines on 8800, but her edits are lost.
- Edit the 22 stopped lines.

## How to know such a game

| Question | What the save says |
|---|---|
| Which build last wrote it | The save level. 0.4 wrote up to 41, the first beta 90, and 0.5.0.3 wrote 94. |
| Which build converted it | Nothing. Once saved again, the trace is gone. |
| Why a line is stopped | Nothing. An edit and the conversion look the same. |
| Did the player stop it by setting 0 trains | Yes. That line isn't marked broken, so it never appears here. |

**Rule:** the save level is over 41 and under 94. This excludes every game saved on 0.5.0.3 or later. The card says the lines aren't running and doesn't claim why.

## How many games

It is a handful in what we hold. The number among players is unknown.

- **Community saves: none expected.** Beta builds can't share (`app/src/game/release.ts:44`). The 157-save survey is all 0.4 games.
- **Held saves:** 28 are at levels 80 to 93. When the old retry was removed, 7 lines in 3 games stopped:
  - São Paulo L12 and L29
  - boblovespi's New York L5
  - Shanghai L11, L13, L19 and L20
- That counts only lines the retry had been mending, not every stopped line.
- **Players:** 0.5.0.1 to 0.5.0.3 retried stopped lines on the first load after each update. A game in this range was last saved before 0.5.0.3 (12-15) and not saved since.
- **Missed by this rule:** games that skipped those builds and were then saved on 0.5.0.4 or later, like Anita's.

## Why not retry at load

The retry itself would be small. `load` already gives lines in `unmended` a last try when the level is under 94 (`saves.rs:367-372`), so stopped lines could be added to that list. I'd still leave it out:

- **It harms running lines.** On the beta's copy, L97's round trip goes from 6,481 s to 62,827 s once the others run. A fresh conversion gives 5,941 s. That breaks the task's own goal.
- **It doesn't repair the bad routes.** L15 is 688 km before and after, and 54 km when converted fresh.
- **It adds load time:** about 50 s on the beta's copy (44 to 95 s) and 12 s on hers (12 to 23 s).
- **Converting the 0.4 save again fixes all of this.** "Copy from 0.4" left that save in place unless the player deleted it.

**What the card costs instead:** the player pays for crossovers that a retry would lay for free. In the trial on her copy, most lines cost about $40M to $135M each.

**The brief differs from the diagnosis:** it says some lines got much longer routes. The diagnosis found route lengths unchanged. Round trips grew, because the revived trains share the track.

## Lines that come out much longer

No rule is needed, since loading changes no route. T-7558 and T-7526 couldn't supply one either:
- The stopped lines are stored without a path, so there is no old length to compare with.
- T-7526's stop rule runs only on 0.4 saves.

## Landing 1 (about 35 minutes; T-7574, the closest match, took 34)

1. **`cloud.ts`:** add `STORED_JOINS_LEVEL = 94` beside `LEGACY_04_LEVEL`, with a comment naming the Rust constant.
2. **`clockSaveOpen.ts:401`:** pass a new source, `"earlyBeta"`, when the game isn't `fresh` and its level is over 41 and under 94.
3. **`clockMain.ts` `restart`:** for `"earlyBeta"`, `changes` is `[6, id, 0]` for each line whose `LINE_COL.broken` is 1. `conversion` stays null, so the station redraw question isn't asked.
4. **`ToolNotes.tsx`:** kind 6 uses the same row as kind 0. The card takes the new lead text when the list is kind 6.
5. **`protocolState.ts`:** update the comment on `changes`.
6. **`ui-panels.md` "Save update card":** replace "Opening a v0.5 save skips the card" with the new rule.
7. **Changelog:** one item, area `track`, `--fix`.

There is no Rust change, no new save level and no added load work. Once the game is saved it is at the current level, so the card doesn't return. Closing without saving shows it again, as with a 0.4 save today.

**What a player sees:** opening an early beta game with stopped lines shows the card once, with a Close button. With none stopped, there is no card.

**Wording**
- New lead (`toolNotes.changesBetaLead`): "Some lines in this v0.5 beta save aren't running. Removing a line's last stop and adding it again can fix it, and you pay for any new crossovers. If you still have the v0.4 save, opening that again works better."
- Reused row: "# lines stopped running", then each line's chip and name.
- Reused button: "Close".

"Can fix it" is deliberate. On her copy 21 of 22 lines ran after an end stop was taken off and on. L48 ran only after L58, which shares its last station. The beta's 8 lines with a broken path weren't tried this way.

## Verification

- `npm run check --prefix trainworld/app`
- One game run that opens three saves:

| Save | Expected |
|---|---|
| `scratch/t7570/cv05.track`, wrapped as a save at level 90 | The new card with 109 lines; after saving and reopening, no card |
| `orch15/asahi/her-1354.save` (level 110) | No card |
| `trainsworld-game-day-324.save` (level 41) | Today's 0.4 card, unchanged |

- `node trainworld/checks/gates.mjs --change fix`
- Stop and report if the first save lists a line that is running or waiting on unbuilt track.

## Production files

- trainworld/app/src/workers/cloud.ts
- trainworld/app/src/workers/clockSaveOpen.ts
- trainworld/app/src/workers/clockMain.ts
- trainworld/app/src/workers/protocolState.ts
- trainworld/app/src/ui/ToolNotes.tsx
- trainworld/app/src/i18n/messages/en.json
- trainworld/app/src/i18n/context.json
- trainworld/docs/ui-panels.md

Ask Anita: For games converted by the first 0.5 beta and not saved since 12-15, is a card that names the stopped lines and says how to fix them enough? I'd say yes. Mending them at load is free for the player, but it made one running line's round trip about ten times longer, and opening the 0.4 save again gives a better result. Your own Asahikawa copy was saved on a newer build, so it wouldn't get the card.

VERDICT: PASS - simplest: show the existing card for save levels 42 to 93 with the stopped lines, and mend nothing at load

## Orchestrator, 12-23

Not built now. It would name lines only in games converted by the first beta and not saved since 12-15, and games like Anita's own copy would still get nothing. Build it (as planned, with the check's two fixes) if players report stopped lines with no card after 0.5.1; the answer to give them meanwhile: take the end stop off and on, or open the 0.4 save again.
