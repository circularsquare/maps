**Settled after the plan check, 12-22 (orchestrator; these win).**
1. **8800 takes in her local beta saves too**: her words ("merged into the main game") cover it. Not asked again. Copy first, delete a beta slot only once its copy is read back whole.
2. **Merged games rank** on the leaderboards, her yes 12-22 ('once games are in the main game they definitely should be in leaderboards').
3. `makeRoom` (saveFile.ts), `removeOnStart` (accountGames.ts) and the beta cloning in saveRun.tsx cover both beta stores: the old `anitabuilder-beta` and the next beta's own.
4. In `settleSlot` (cloud.ts) a stale `WHY_NEWER` is cleared before the early `return false`, and when the account has no such game. A card says "newer" only when this build would refuse the save.
5. Before coding, run the save checks this touches once on master and write the results down: t1826-saves, t2850-main-menu, t3395-saves, t2614-cloud-fail, t1832-keep, t3734-two-tabs. One that fails the same on master isn't yours. Not held-saves or t3302-player-saves: they test track loading.
6. deploy.py can't be run by a worker: prove its change with `python -m py_compile` and a unit test.
7. There are 15 translations besides English.

## Summary for Anita

- Beta saves open in 0.5.1. The beta writes save level 105 and master reads up to 110. I checked this by reading both builds, not by opening a save.
- The first time a beta player opens 0.5.1, their beta games are in the ordinary list, with the same names, pictures, backups and account. There is nothing to press.
- A game they copied from 0.4 into the beta stays a separate card beside the 0.4 one.
- A beta game still open in another tab comes in on a later visit, and one line on the menu says so.
- Beta games on the account show on every device and keep saving to the same account game.
- "Copy from beta" is gone. The next beta gets its own storage, so the main game never lists its saves.
- "Newer game version" on your card was an old stored message. Nothing had compared the save with 8800's version.
- My pick is that merged games rank on the leaderboards.
- This can land now. Beta players see it only when 0.5.1 is published.

Ask Anita: should beta games rank once they're in the main game? I'd say yes.
Ask Anita: is it OK that 8800 moves your local beta saves into its main list the first time you open it after this lands? An 8800 `?beta` page then starts empty. Your saves on the website aren't touched.

*This reply is the only copy of the plan, because I have no write tool. Nothing was run.*

## The model

**Each beta save is moved once into the main database, with a mark written in the same transaction. After that there is one store.**

Reading both stores as one list would leave two databases and two lock names in every open, save, rename, delete and sync, for good.

IndexedDB can't commit across two databases, so the mark makes a rerun safe. `from-beta:<beta key>` holds the `at` of the copy brought in:
- **Mark equals the beta slot's `at`:** it is already in, so only delete the beta copy.
- **Anything else:** bring it in.

There is no comparing of contents, and no main save is ever written over.

### `moveBetaSaves()` in `saveFile.ts`

It replaces the live half of the "other database" code and follows `copyTrackGames`. It runs once per page under the lock `anitabuilder-merge`.

1. Open `anitabuilder-beta` with `openExistingDb`. If there is none, stop.
2. Add its `cloud-deletes` to main's by id, and copy its `clip:` records under the same keys. Delete them from the beta once committed. Without this, a game deleted in the beta could come back.
3. For each slot, take the beta's own lock `anitabuilder-beta-save-<key>` with `ifAvailable`, then read the slot and its records one at a time.
4. In **one** main transaction inside `withRoom`, write the slot, `sync:`, `backup:`, `old-model-`, `old-frame-`, `unreadable-` and the mark.
   - **Slot key:** keep it if main has none by that name, otherwise use a new `slot-<uuid>`. Both databases can hold `autosave`. Side records follow the key.
   - **Unchanged:** `at`, `edit`, `origin`, name, account and account id.
   - **Same account id already on a main slot:** use a new account id with rev 0 and the same origin, as `splitOff` does. If the save has no origin, stamp the old id first. It becomes another version on the same card.
   - **Dropped from the sync record:** `error` and `refused`.
   - **Not copied:** `demand:` and `ahead:`, which are recalculated.
5. After the commit, and only if every record was readable, delete that slot's records from the beta.
6. Return the slots left behind, each with a reason and account id.

**Where it runs:** main thread only. A beta worker thinks it is the main game until `init` arrives, so it must never start a move.
- `listSlots` awaits it when `document` exists and the page is neither beta nor track. That puts it ahead of the menu's list, `stampAll` and `settle`.
- `startSaveSafety` also starts it, for pages that open straight into a game. It then posts on the slot channel so the worker lists again.

## What can go wrong

| Failure | What the player is left with |
|---|---|
| Cut off before the main commit | Whole game in the beta store. Next visit brings it in. |
| Cut off between commit and delete | Game in the list. Next visit the mark matches and the spare is deleted. |
| Same, then played on in the main game | Main's progress is untouched and the spare is deleted. |
| Same, then played on in the beta | `at` differs, so both are kept as versions on one card. |
| Same, then deleted in the main game | It stays deleted, because the mark is still there. |
| Storage full | `withRoom` drops trip caches in both stores and retries. If that fails, this game stays in the beta store, the others continue, and a line names it. |
| Game open in a beta tab | It keeps playing and saving there. A line names it, and it comes in on a visit after that tab closes. |
| Two 0.5.1 tabs | The second waits for the lock, then finds nothing to do. |
| Browser has no locks and a beta tab saves after the move | That save reappears in the beta store with a new `at` and comes in as a version. |
| Slot record unreadable | Its newest readable backup comes in as the game. The beta records stay. With no readable backup, a line says so. |
| One backup unreadable | The game comes in and the beta records stay. |
| Beta store won't open | Ordinary list. Tried again next visit. |
| Old 0.4 tab open during the move | It may list the game but refuses to open it. Its level check stops it uploading over the account copy. |

**Second visit after playing on in the beta:** new beta games come in as new cards. A game also changed in main becomes a second version. Nothing is merged or replaced.

## Account games

- Main treats games marked `channel: "beta"` as its own. The next upload from main drops the mark, because `upload` only writes it in a beta. No server change is needed.
- Games left behind because they are open or didn't fit keep their account card hidden. Both tabs share one device id, so the server could take one tab's upload for the other's retry. The move's returned ids replace `listOtherDbCloudIds`.
- An unreadable game's account card is shown, since that copy may be the good one.
- Sign out and remove also covers anything still in `anitabuilder-beta`.

## Leaderboards

**Pick: they rank.** A merged game sends a score after its next full calculation in 0.5.1, like any other. Scores were never sent from the beta, so there is nothing to convert. Copies, sandbox and modded games follow today's rules. This needs no code.

## Settings and other storage

| What | Result |
|---|---|
| Settings, language, sign-in, hints, played time | Already shared |
| `beta:anitabuilder-keep` | Dropped. The download reminder may show again. |
| `beta:anitabuilder-save-slot`, `beta:trainworld-update-dismissed`, `beta:trainworld.score-games.v1` | Dropped |

The old `beta:` keys stay unread. They are tiny.

## The next beta

- One constant, `BETA_CHANNEL = "beta-0.6"`, names its database (`anitabuilder-beta-0.6`), its localStorage prefix and its account mark. `MERGED_BETA = "beta"` is what main takes in.
- **Main** hides account games whose mark is neither empty nor `MERGED_BETA`, and never lists the next beta's database. It opens that database only to free trip caches when storage is full, and for sign out and remove.
- **The beta** treats every account game without its own mark as main's, and offers a copy. This replaces the "level 41 or lower" test, which would fail for 0.5 games.
- `deploy.py --channel beta` refuses while the newest version in `updates.ts` is 0.5.x. Otherwise a 0.5.0.7 cut from master would open with an empty list. Hotfix betas must come from the 0.5.0.x release code.

## 8800 and the "newer" card

- 8800 without `?beta` is the main game, so it does exactly what 0.5.1 will do.
- `SlotFacts` never checks a save's level. It repeats either the sync error `WHY_NEWER` or the last failed open in `tw-open-failures`. The sync error is more likely, but the picture can't settle it.
- Neither was cleared, because main never uploaded beta slots and "Copy and open" opens a different slot.
- Two fixes:
  - `settleSlot` clears `WHY_NEWER` when the account's copy is not above this build's level.
  - `openFailText` ignores a `clockWorker.newer` note written by another build.

## Strings

New, on the start menu. They need her OK and 14 translations:
- `beta.waitOpen`: `"{name}" is open in the beta. Close that tab, then reload.`
- `beta.waitFull`: `No room for "{name}" from the beta. Delete saved games you don't need, then reload.`
- `beta.waitUnread`: `A beta game could not be read. It is still in this browser.`

Deleted: `beta.copyFromBeta`, `beta.copyFromBetaTip`.

Drafts for when the next beta starts, not in this change:
- "Copy from 0.4" becomes "Copy from the main game"
- "Return to 0.4.x" becomes "Return to the main game"
- "0.5 beta" becomes "0.6 beta"

## Production files

- `trainworld/app/src/game/trackBuild.ts`: `BETA_CHANNEL`, `MERGED_BETA`, database names
- `trainworld/app/src/game/trackStorage.ts`: prefix from `BETA_CHANNEL`
- `trainworld/app/src/workers/saveFile.ts#moveBetaSaves`, `#listSlots`
- `trainworld/app/src/workers/cloud.ts#isOtherChannelGame`, `#upload`, `#settleSlot`, `#GameFacts`
- `trainworld/app/src/game/accountGames.ts`: `accountOnly`, `accountOtherOnly`, `fetchAccountGame`, `deleteVersions`, `removeOnStart`
- `trainworld/app/src/game/openFailures.ts#openFailText`
- `trainworld/app/src/game/saveSafety.ts#startSaveSafety`
- `trainworld/app/src/ui/StartMenu.tsx`
- `trainworld/app/src/ui/SavesPanel.tsx`
- `trainworld/app/src/i18n/messages/ar.json`
- `trainworld/app/src/i18n/messages/ca.json`
- `trainworld/app/src/i18n/messages/de.json`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/messages/es.json`
- `trainworld/app/src/i18n/messages/fr.json`
- `trainworld/app/src/i18n/messages/id.json`
- `trainworld/app/src/i18n/messages/it.json`
- `trainworld/app/src/i18n/messages/ja.json`
- `trainworld/app/src/i18n/messages/ko.json`
- `trainworld/app/src/i18n/messages/pl.json`
- `trainworld/app/src/i18n/messages/pt.json`
- `trainworld/app/src/i18n/messages/ru.json`
- `trainworld/app/src/i18n/messages/tr.json`
- `trainworld/app/src/i18n/messages/zh-Hans.json`
- `trainworld/app/src/i18n/messages/zh-TW.json`
- `trainworld/app/src/i18n/sources/ar.json`
- `trainworld/app/src/i18n/sources/ca.json`
- `trainworld/app/src/i18n/sources/de.json`
- `trainworld/app/src/i18n/sources/es.json`
- `trainworld/app/src/i18n/sources/fr.json`
- `trainworld/app/src/i18n/sources/id.json`
- `trainworld/app/src/i18n/sources/it.json`
- `trainworld/app/src/i18n/sources/ja.json`
- `trainworld/app/src/i18n/sources/ko.json`
- `trainworld/app/src/i18n/sources/pl.json`
- `trainworld/app/src/i18n/sources/pt.json`
- `trainworld/app/src/i18n/sources/ru.json`
- `trainworld/app/src/i18n/sources/tr.json`
- `trainworld/app/src/i18n/sources/zh-Hans.json`
- `trainworld/app/src/i18n/sources/zh-TW.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/tools/deploy.py`: the refusal above, and `--retire-beta`

Docs and checks:
- `trainworld/DECISIONS.md`: her 12-22 call replaces T-5213's "kept separate at 0.5 launch"
- `trainworld/docs/ui-panels.md`, `trainworld/docs/text-style.md`
- `.claude/skills/publish/SKILL.md`
- `trainworld/checks/t7482-beta-merge.mjs`, `trainworld/checks/INDEX.md`

## Deletes

- `listOtherDbCloudIds`, `isBetaAccountGame`, `is04AccountGame`
- `LEGACY_04_LEVEL` stays, because `clockSaveOpen.ts` uses it
- The `otherIds` state and effects in `StartMenu`, `Saves` and `CopyTo`
- The live branches of both "Copy from" sections
- The two beta delete guards in `deleteVersions`, and the one in `fetchAccountGame`
- Two strings in every language

I expect slightly more removed than added, not counting the test.

## Checks

**New: `t7482-beta-merge.mjs`**, on dev Vite. It breaks `saveFile.ts` by routing it, as `t1826-saves.mjs` does. Both databases start with an `autosave`, a second beta slot, backups and a sync record.
1. Cut off between commit and delete, then reload. Each game is there once, with the same bytes, backups and account id, and the beta store is empty.
2. The same cut, then a newer beta save. Two versions on one card.
3. Cut off before the commit. Nothing is lost.
4. Storage full on one slot. That game stays, the rest arrive, and the line shows.
5. A beta slot's lock held by another page. It waits, then arrives.

Case 1 must fail with the mark removed.

**Existing:**
- `t1826-saves`, `t2850-main-menu`
- `t3395-saves`, `t2614-cloud-fail`, `t1832-keep` (these need shonei-server)
- `held-saves`, `t3734-two-tabs` and `t3302-player-saves` already fail on master (T-7476). Compare before and after, or land T-7476 first.
- Typecheck and the i18n check

**By hand:** open one real 0.5.0.6 save in this build. The level finding comes from reading only.

## Landing and publishing

**Land now**, after her two answers and the string OK.

At the 0.5.1 publish, in this order:
1. Publish live and confirm that a beta save made on the website appears in the list.
2. Run `deploy.py --retire-beta`. `beta/index.html` then sends players to the main game with their query and hash kept, and `beta.json` says inactive. Leave `beta/assets` so open beta tabs keep working.
3. Changelog line: "Beta saves are now in your saved games."

Going back to 0.4 after 0.5.1 would leave merged games refused as too new, like any save 0.5.1 writes.

**Not in this change:** the next beta's wording, removing `copyTrackGames`, deleting the empty beta database.

**Edit time:** about 30 minutes for one Opus agent, mostly checks. This is a rough guess: the only check time I have is `t1826-saves`, about 3 minutes.

VERDICT: PASS - simplest model: one store, with each move recorded in the same transaction as the save
