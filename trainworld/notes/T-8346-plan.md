# T-8346: Pale medals for achievements from your other games

**Call made mid-build, 12-30 01:31 (orchestrator, to t8346):** Opus review: trainworld/notes/T-8346-review.md on disk in the main folder, FIX 3; nothing endangers a save, keep the write as it is. (1) The pass must not unpack whole saves to read the header: stop unpacking once the header and the first four track bytes are in, isNewerSave still asked; one reader for the front of a save, used by whoever needs only that. (2) clock.worker.ts:470: 'earned' is handled before the branch for a stopped simulation, it doesn't need the model. (3) overflow-wrap: anywhere on .tool-tag. (4) From its point 2: the page sends the message only when a listed slot lacks 'earned', so that opening the view with nothing missing reads no saves. A test for (1): a packed save cut off after its first few KB still gives the header, and a damaged one is skipped. Then typecheck, the slot and save tests, gates. No cores within ten minutes: Code written, with the commands under Left; the two-tab check and the pictures come with the landing, after T-8250.

**Rule.** Where this game has no medal for an achievement and another game saved in this browser has it, the medal shows pale, and its hover names that game. Copies of shared networks, sandboxes and modded games never count. Nothing else changes: the n/N, points and toasts are this game's only (her calls, `notes/achievements-round-2.md` "Several games").

Build after T-3377, T-8345 and T-8361 land: T-3377 edits `saveFile.ts` and `clockSaveOpen.ts`, T-8361 edits the view, T-8345 adds steps (this plan names none, so new ones are covered).

## What exists
- Each slot's record in the browser's database has its card (`SlotSummary`) beside the save's bytes, written on every save. `slotSummary()` in `workers/clockSaveOpen.ts` adds `inactive` outside the kept card; the new field goes the same way.
- `listSlots()` makes the list; `slotOf` picks the fields. The worker sends it to the page as `saveSlotsState` after every save, rename and delete, and other tabs do the same on the `save-slots` channel.
- The view and the medal button already open in a sandbox, with its line at the top. Nothing to build there.
- Neither master nor t3377 marks a modded game in the list. No mark is needed: step 1 gives such a game an empty entry.

## Steps
1. **The entry** (`saveFile.ts`). `SlotSummary.earned?: { steps: string[]; goals: Record<string, number> }`: achievement keys, and each region's best goal in percent (10 from `stars`, else the highest key in `goals`). One function makes it, `earnedOf(h)`, from `mode`, `copy`, `lineage`, `modded`, `achievements`, `stars`, `goals`. A copy (`copy` or `lineage.hops`), a sandbox or a game with `modded` gives `{ steps: [], goals: {} }`, so no reader has to know which games count. Add `earned` to `slotOf`.
2. **Every save writes it** (`clockSaveOpen.ts` `slotSummary`): taken at the top with `inactive`, before anything awaits, from `cs.achievements`, `cs.stars`, `cs.goals`, `cs.modded`, `mode`, `copyOf`. It is in the record, not the save file: no new header field, no save level, nothing sent to the account.
3. **Saves written before** (`fillEarned()` in `saveFile.ts`). When the achievements view opens, the page posts `manageSaveSlot("earned")` (a new `saveSlot` action). The worker lists the slots and, for each with no `earned` that isn't damaged or unreadable, one at a time: `readStored`, `decodeSave`, `earnedOf(currentZones(header))`, then in one transaction reads the record again and puts `{ ...old, earned }` only if `old.at` is unchanged and it still has none (the shape of `stampOrigins`). `at`, `edit`, name and bytes stay, so nothing uploads and no tab sees a newer edit.
   - `manageSlot` starts it without awaiting it, so edits aren't queued behind it. At the end, if any was written, `publishSlots()` and one `slotChanges` message.
   - A module flag stops a second pass while one runs. A slot that fails (a newer build's save, no room) goes in a set by `key@at` and isn't tried again on this page.
   - A save from before achievements, or before T-8345's thirteen, gets what its file has. The rest comes when that game is next opened, as now.
4. **The page** (new `game/otherGames.ts`): `otherGames`, computed: `saveSlotsState`'s slots except `active`; and `earnedElsewhere`, computed: step key -> the slot's `name`. The list is newest first and the first game with the step wins.
5. **The view** (`AchievementsView.tsx`). `TierRow` and the firsts: with no `got[key]` but `earnedElsewhere` has it, draw the same `Medal` in `<span class="ach-slot pale">`. The first's row stays muted, in its usual place and with no day. A hidden first shows when `all || !f.hidden || earnedElsewhere has it`; it still doesn't count in N.
   Hover: `withShare([rule, t("achievementsView.elsewhere", { name })])`, so rule, "Earned in Tokyo 2", points, share of players. A hidden first has no rule, so its hover starts at "Earned in".
6. **CSS**: `.ach-slot.pale .ach-medal { opacity: .2; }`. If bronze or platinum can't be made out in light or dark, go up to .3 at most and report the value.

## What it costs
Measured on 157 real saves (median 0.14 MB): unpacking and reading the ten biggest (0.7 to 2.1 MB) took 1.0 s in all with the game's own unzip (pako, in Node), 0.24 s the worst. Fifty saves that size are about 5 s of the clock worker's time, once ever, in pieces of up to about 0.25 s, plus writing each record back once, off the page's thread and one save in memory at a time. It runs only when someone opens the achievements. No save has to be opened. After that the list carries under 1 KB per typical game beside a picture of tens of KB. Nothing runs per edit.

## Cases
- **Games kept on the account**: one with a slot in this browser counts like any other. One only on the account doesn't, until it is opened here (her first version). A slot replaced by a newer copy from the account has no `earned` and is filled by step 3.
- **Your own earlier versions and copies of a game** are slots of their own and count: the hover gives that slot's name ("Tokyo at 6:17 PM"). No rule about origins.
- **A deleted game** leaves the list, and its pale medals go with it (she is fine with that). Signing out and removing games here does the same.
- **Two tabs**: each leaves out its own open game and gets the other's new medals at that game's next save, through the existing message.
- **In a sandbox, a modded game or a shared network you are viewing**: your other games' medals show pale. That game gives none to others.
- **Earned here later**: the medal turns full and its toast shows as usual.

## Strings (for Anita's review)
New: `achievementsView.elsewhere` "Earned in {name}" (context.json: name is the player's own name for another saved game). Reused, unchanged: "Sandbox games don’t earn achievements."
Changelog: `venv/Scripts/python.exe trainworld/tools/changelog.py add "achievements from your other games show as pale medals" --area schematic --task T-8346`
**Docs.** `docs/ui-windows.md` "Achievements": the rule, which games count, and that hidden ones show. `docs/architecture.md` "Named browser slots": `earned` in the summary and the pass. `wiki/achievement-shop.md`, after the sentence on points: "A pale medal is one you earned in another game. Its points count only in that game." Then `venv/Scripts/python.exe trainworld/tools/wiki_build.py`.
**For T-5764 (the map).** It needs `earned.goals` and `otherGames`: with "Include other games" on, a region's color is the best of this game's `stars`/`goals` and every other game's `goals[region]`. It posts the same `"earned"` action when it opens. Nothing more to store.
**Tests.** `npm run check --prefix trainworld/app`. One game run with `node trainworld/checks/play.mjs`: game A earns a step; new game B shows it pale with A's name, and n/N and points stay B's; take `earned` out of A's record and open the view again: it comes back, with A's `at` and `edit` unchanged; delete A: the medal goes. Pictures in light and dark, and one of a sandbox. As it writes to slots: `node trainworld/checks/t3734-two-tabs.mjs` (3 min). Then `node trainworld/checks/gates.mjs --change feature`.

## After the check (this wins over the steps)

- **Best goal per region, step 1, the other way round:** the highest key in `goals[z]` if there is one, else 10 if `z` is in `stars` (`stars` stays set when higher goals follow).
- **`t3734-two-tabs.mjs`:** run it in the tree; if it fails, run it once on master before touching anything and give both results.
- The hover of a first that isn't earned here keeps its present figure (`f.now?.()`: change, trainsfan) beside the rule and "Earned in {name}".
- `earnedOf(h)` tests `h.modded?.length`, and `h.copy || h.lineage?.hops?.length`. `manageSlot` returns early for `earned`, so it doesn't fall into its last branch.
- Changelog area `other`.

## Production files

- `trainworld/app/src/workers/saveFile.ts`
- `trainworld/app/src/workers/clockSaveOpen.ts`
- `trainworld/app/src/workers/slots.ts`
- `trainworld/app/src/workers/protocolEdits.ts`
- `trainworld/app/src/game/otherGames.ts`
- `trainworld/app/src/ui/inspector/AchievementsView.tsx`
- `trainworld/app/src/ui/achievements.css`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-windows.md`
- `trainworld/docs/architecture.md`
- `trainworld/wiki/achievement-shop.md`
- `trainworld/wiki/read/achievement-shop.md`
- `trainworld/changelog/next.json`
