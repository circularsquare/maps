# T-7251 plan: saves under "Copy from beta" get Download and Delete

Planner p7251, 12-20, read-only, against master 08c05d819. Paths are under `trainworld/app/src/`. Nothing here was run.
Neon's check (notes/T-7251-check.md: simplest, pass with three fixes) is folded in below.

## For her first (side effect and scope)
- **Delete under "Copy from beta" does not touch 0.4.** That section exists only in a non-beta build of this
  master (8800 now; players once 0.5 replaces 0.4). Live 0.4.7.4 has no such section (the string is only in the
  website's `trainsworld/beta/` assets). Its cards are the **beta's** saves.
- **What Delete removes there:** the save from the beta's list in this browser (IndexedDB `anitabuilder-beta`: the
  slot, its sync record, backups and caches) and, when the save is on the account, its account copy with the
  account backups. The beta on her other devices then drops it at its next load, unless it was changed there
  (then it stays as a game of its own; cloud.ts:472-474). Same as Delete on any main-list card.
- **The mirror case does touch live 0.4.** The beta build shows the same cards under "Copy from 0.4". If they got
  Delete too, it would delete the game from live 0.4 in this browser and from the account, so 0.4 on every device
  drops it. It would also break the beta plan's promise that the beta "never writes" 0.4's saves
  (notes/beta-release-plan.md "What is shared"). So the build leaves "Copy from 0.4" unchanged; it is the first
  question under "Not asked for".
- **This reverses a T-5215 safety call** ("can never be deleted across channels", accountGames.ts:36-49, Opus review
  finding 3). That call was made for the beta deleting 0.4 games; her words now say live may delete beta games.
  The beta side of that call stays.

## Simplest model and invariant
- **One delete path and one download path for every card.** A slot names the database it is kept in; `deleteVersions`
  removes each version where it is kept, its account copy with it; `exportSlot` reads the slot from where it is kept.
- **Invariant:** every save card's Download and Delete act on the save that card shows, wherever it is kept. The one
  channel rule left: the beta never deletes 0.4's saves.
- **Why nothing simpler:** wiring the other cards' new buttons to today's `deleteVersions` fails. It deletes in this
  channel's database only, takes this channel's slot lock, and its guards refuse beta games in live on purpose
  (accountGames.ts:177-186). A second, other-card-only delete function would repeat its owe, send and refresh steps
  and the slot's key list (already copied twice: saveFile.ts:1086-1092 and :1248-1254). Giving the slot its database
  and keeping one function is the smaller change.
- Track rules: none touched. Rows added 0, removed 0.
- Goals: none made less true (GOALS.md has no saves goal). No new refusal or rollback.

## Changes
- **saveFile.ts**
  - `SaveSlot`: an optional `db`, the other channel's database name, set only on slots `listOtherDbSlots` returns.
  - One helper for a slot's keys (slot, sync, ahead, old frame, old model, demand cache, backups, unreadable copies),
    used by `deleteSlot` and `removeOtherDbAccountSlots` (folds the second copy).
  - `deleteSlot(key, db?)`: with `db`, opens that database (`openExistingDb`, never creating it), deletes there and
    drops `otherDbCache` for it.
  - `readSync(key, db?)` and `leaseSlot(key, steal, db?)`: the same `db` option; the lock name is
    `${db}-save-${key}`, which `removeOtherDbAccountSlots` already uses (saveFile.ts:1096), so a beta tab playing that
    save holds it.
  - `syncSeen` is this channel's only (keyed by slot key alone, and both databases can hold `ORIGINAL_SLOT`): with
    `db` given, `readSync` skips `seeSync` and `deleteSlot` skips `syncSeen.delete` (it drops `otherDbCache` instead).
    (Neon check fix 1.)
- **cloud.ts** `forgetSlot(key, db?)`, `removeSlot(key, db?)`: read the sync record from `db`. The owed account delete
  still goes in this channel's owed list and is sent from here (`sendDeletes`).
- **accountGames.ts** `deleteVersions`:
  - Slot versions use `slot.db` for the lock and `removeSlot`.
  - The `playing` checks (the skip in the slot loop and the early return after it) apply only to slots without `db`,
    so the panel passing `saves.active` can never skip an `ORIGINAL_SLOT` kept in `anitabuilder-beta`. (Neon check fix 2.)
  - The guards at :177-186 and the `isOtherChannelGame` filter in `only` become one rule: in the beta, a 0.4 account
    game or a slot with `db` set is refused (`savesPanel.deleteFailed`, as now). In live, nothing is refused.
  - After deleting a slot with `db`, also post on `${db}-save-slots` so open beta tabs list their saves again.
- **clockSaves.ts** `exportSlot`: a slot with `db` reads through `readOtherDbSlot` and skips `markDownloaded` (that
  mark is keyed to this channel's slots).
- **SavesPanel.tsx**
  - `OtherSlotItem` and `OtherAccountItem`: outside the beta, the download and bin buttons that `SlotActions` and
    `AccountActions` have, before "Copy and open", with the same hovers. The bin opens `DeleteAsk` under the card with
    a one-version group (top = the card's slot or account version, no others), so the typed station count for big
    saves still applies. Yes calls `deleteVersions`; a reason it returns shows in the card's message.
  - `Saves`: the other-slots effect re-runs on `slotsChanged`, as the start menu's does, so a deleted card goes.
- **StartMenu.tsx** `Menu`: the "Copy from beta" cards get the start menu's download and bin (`start-download`,
  `start-delete`) and its `DeleteAsk` with "Delete" / "Keep", through the existing `remove`. The divider is the same
  one she named, so both lists change together.
- **docs/ui-panels.md** "Delete and Load from file": one sentence that cards under "Copy from beta" have the same
  download and bin, deleting from the beta's saves in this browser and the account; "Copy from 0.4" has neither.

## Readers (file:line, one owner each)
| Thing | Readers | Owner |
|---|---|---|
| other channel's slots | SavesPanel.tsx:467-477, :507, :549-555, :561, :570; StartMenu.tsx:217-235, :288, :394-409; accountGames.ts:42-55 | saveFile.ts `listOtherDbSlots` (:1016) |
| slot keys deleted | saveFile.ts:1086-1092 (`removeOtherDbAccountSlots`), :1248-1254 (`deleteSlot`) | saveFile.ts, new helper |
| `deleteSlot` | cloud.ts:281, :473; accountGames.ts:326 | saveFile.ts:1245 |
| `leaseSlot` | accountGames.ts:195, :321; cloud.ts:498; clock.worker.ts:323, :328; slots.ts:247, :504, :639, :656, :686, :716, :739 | saveFile.ts:1684 |
| `forgetSlot` / `removeSlot` | cloud.ts:280; accountGames.ts:197; slots.ts:524, :743 | cloud.ts:273, :279 |
| `readSync` | accountGames.ts:324; cloud.ts:274, :340, :373, :419, :464; slots.ts:313, :335, :364, :391, :421, :459, :635 | saveFile.ts:1176 |
| `syncSeen` / `lastSync` | saveFile.ts:1173-1176, :1256 | saveFile.ts (this channel's slots only) |
| `deleteVersions` | SavesPanel.tsx:502; StartMenu.tsx:311 | accountGames.ts:174 |
| `exportSlot` | SavesPanel.tsx:227; StartMenu.tsx:381 | clockSaves.ts:220 |
| `exportAccountGame` (reused as is) | SavesPanel.tsx:657; StartMenu.tsx:381 | accountGames.ts:267 |
| `DeleteAsk`, `deleteGroupQuestion` (reused) | SavesPanel.tsx:544; StartMenu.tsx:388 | SavesPanel.tsx:377, :405 |
| owed deletes | cloud.ts:264-291; accountGames.ts:150, :191, :201 | cloud.ts `owe` |

Existing callers keep their behaviour: they all pass one argument, and `db` is absent on every slot but the other
channel's. (Readers table completed after the Neon check, notes/T-7251-check.md, fix 3.)

## Deletes
- The second copy of a slot's key list in `removeOtherDbAccountSlots`.
- The two cross-channel refusals in `deleteVersions` (:177-186) and the filter in `only` (:187), replaced by the one
  beta-only rule.
- The "with no delete button" wording in the `accountOnly` and `accountOtherOnly` comments and `OtherAccountItem`'s comment.

## What the player will see
Nothing yet in the beta or live 0.4. On 8800, and for players once 0.5 replaces 0.4: each save under "Copy from beta",
on the start menu and in the saved games panel, has a download and a bin beside "Copy and open". Download saves the
file as stored. The bin asks the same question as other cards (`Delete "Helsinki" from this browser and your account?`,
or `from this browser` / `from your account`), big saves ask for the station count, and Delete removes it from the
beta's saves here and from the account. A save open in a beta tab says "That game is open in another tab. Close it
before deleting it." and stays.

Player text: none new. Reused: "Download as a file", "Delete", the delete question, "Delete" / "Keep", the
open-in-another-tab line, "This game could not be deleted.". Changelog: none now (no beta or 0.4 player sees it);
it arrives with 0.5 on live along with the "Copy from beta" section itself.

## Not asked for
- Give the "Copy from 0.4" cards in the beta the same Download and Delete? Download is harmless (it only reads).
  Delete would remove the game from live 0.4 in this browser and from the account, so 0.4 on her other devices drops
  it too, and the beta would then write 0.4's saves. If yes, the beta rule in `deleteVersions` and the `!BETA_BUILD`
  on the buttons go. I'd do Download only. Asked 12-20; until she answers, the build leaves "Copy from 0.4" exactly
  as it is (no Download either).
- Word the question for these cards so it names the beta, say `Delete "Helsinki" from the beta in this browser and
  your account?` The card already sits under the divider, so I'd leave it.

## Edit time
No effect: nothing runs per edit or preview. A delete reads the other database's key list once, as
`removeOtherDbAccountSlots` does.

## Derived state
None. `otherDbCache` is dropped by the delete that changes that database, and the lists re-read on `slotsChanged`.

## Production files
- `trainworld/app/src/workers/saveFile.ts#SaveSlot#listOtherDbSlots#removeOtherDbAccountSlots#deleteSlot#readSync#leaseSlot`
- `trainworld/app/src/workers/cloud.ts#forgetSlot#removeSlot`
- `trainworld/app/src/workers/clockSaves.ts#exportSlot`
- `trainworld/app/src/game/accountGames.ts#deleteVersions#slotsAltered#accountOnly#accountOtherOnly`
- `trainworld/app/src/ui/SavesPanel.tsx#Saves#OtherSlotItem#OtherAccountItem`
- `trainworld/app/src/ui/StartMenu.tsx#Menu`
- `trainworld/docs/ui-panels.md`

## Done command and tests
- `npm run check --prefix trainworld/app`; `node trainworld/checks/i18n.mjs` (no new keys);
  `node trainworld/checks/gates.mjs --change feature`.
- Budget row "App logic": typecheck and one game run, no benchmarks, no new unit test (the paths are short and
  already tested by use).
- The game run, on the builder's own Vite: make one small save in `?channel=beta`, then load the page without it. It
  must show: (1) the save under "Copy from beta" with download and bin in the panel and on the start menu; (2)
  download gives a `.save` file; (3) Delete after the question removes the card, and `anitabuilder-beta` no longer
  holds the slot or its `sync:` / `backup:` keys; (4) back in `?channel=beta`, "Copy from 0.4" cards still show only
  "Copy and open". The account branch is not reachable on a dev Vite; it goes through the same `owe` and
  `sendDeletes` as main-list deletes.
- Fixture: no scene needed; any new game saved once in the beta.

## Estimate and builder
About 25 min, Astra (recent Astra app-logic and UI tasks ran 4-15 min; this one is six small files plus a two-channel
game run). Not 20 minutes or less.

VERDICT: simplest
