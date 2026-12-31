# T-8473 landing 4: pick any mix of regions in the window

Track lead's planner, 2026-12-30. Design: `real-network-join-design.md`, window: `T-8472-plan.md`. Before it: landings 2 and 3. **Read** = from the code in tree
t8472, **counted** = from the files, **guess** = neither. No game, build or test was run.

Her words: "i'd like combinations as well. people should be able to select all the built cities in the world if they want." No limit and no warning.

## What the player sees
- **Click a region: it is added. Click it again: it goes.** Today a click replaces the pick, and a click in Taiwan takes all ten. Now it adds that one.
- **"All of Taiwan"** adds its missing regions and leaves the rest of the pick (today it replaces it). Shown once one of them is picked, as today.
- **"Select all"**, new, beside "Clear", until every built region is picked.
- **First picked is the start:** the clock opens at 07:00 there, the game is named after it, the camera opens there. If it is removed, the next one is the start.
- "Select all" keeps what is picked first, then the sheet's own start city if it is built, then the list's order.
- The sheet's button: "Real world network: {name}" for one, "Real world network: 5 regions" for more (both exist).
- **Loading:** one busy Start button while all files download, then today's loading card.
- **A failed download** starts nothing and names the network that failed.

**Strings.** New: `newGame.realAll` "Select all". Reused as they are: `realPicked`, `realPickedMany`, `realWhole`, `realClear`, `realRemove`, `downloadFailed`.
`realTip` ("Start with {city}'s real rail lines already built.") shows only for a pick with one name; with more it would name just the first.
Changelog, one item through `tools/changelog.py add`: "Start a sandbox from the real networks of any mix of cities and regions".

## The model
**Invariant: the pick is a list of regions, in click order. Which files to fetch and what to cut is worked out from it once, at Start.**

1. **`game/realStarts.ts`**
   - A region is in exactly one network. Drop Taipei's and Kaohsiung's own rows (below); the typed list then has no double, and the module's test asserts it.
   - `clickRegion(regions, id)`: add or remove that one id. The rule that takes a whole network goes.
   - `partsOf(regions) -> { row, drop: CityId[] }[]`: each network with a picked region, in the order of its first pick, and its regions **not** picked. It
     replaces `networkOf`. Whole country alone = one part, nothing dropped, `row.country` set.
   - `allRegions(first)`: the "Select all" order above. `widerNetwork` stays. `pickNames` stays.
2. **`NewGame.tsx`** `go`: `Promise.all` over `partsOf(regions)`, each fetching its save, its names, and for a part with `drop` its `regions.json`. The places of the dropped
   regions go in `RealPart.drop`. Each part's failure carries its name: the network's one picked region, or the country's name if it has several.
   - `realId` = the first part's id. It is only tested for being there, and it is cut at 40 characters (`cleanLineageText`), so not a list.
   - `realName` only for one whole country alone. A mix is named after the first region (`newGameName`).
   - Where `real` meant one network (`selectedCity`, `name`, `setPlace`, the mode button), ask `partsOf(regions)`: a country view only for a country alone.
3. **`RealNetworks.tsx`**: the "Select all" button; "All of ..." picks the present list plus the missing regions. With 70 names the list already scrolls (T-8472's 60-name test).
4. **Taipei and Kaohsiung alone go.** `realauto.json`: `"ship": false` on `tai` and `kao`; `write_app_list` then leaves them out, and it refuses a list where
   two rows share a region. Their build rows stay, since other tools use their figures (`tools/fitboard/fit.json`). Their files stay on the server for
   one update, for pages left open; the orchestrator removes them after. A game begun from them is an ordinary save.
5. **Slow join:** see the timing run. If Tokyo + Osaka + London take over 10 s to join, the card gets a step, which needs a new string: ask then.

## Must be true before this ships
- **Taipei's metro runs on the right in reality and in today's Taipei entry; Taiwan's save runs everything on the left** (read from both files). Cut from
  Taiwan, Taipei would turn to the left. T-8405 fixes it: `realauto.json` states `left` for the whole of Taiwan, so take that out and
  rebuild Taiwan with a side per kind first. Kaohsiung's metro is the same.
- Landings 1 to 3 are in. No update goes out between T-8472 and this one.
- If landing 3 slips: ship this with `clickRegion` taking all of Taiwan, and leave `tai` and `kao` in the list as now. Everything else works.

## One picked network is today's game
One city: its downloaded bytes go to `openSave` untouched (landing 2's test). Whole Taiwan: the same, nothing dropped. **Changes on purpose:** Taipei alone and
Kaohsiung alone, now cut from Taiwan, with its railway and high speed lines. Taipei: 252 stations and 31 lines, where its own entry has 243 and 18.
Kaohsiung: 118 and 9, against 78 stations. Every station name of the own Taipei entry is in Taiwan's save too, and one, Beihu, is outside the region (counted).

## Edit time, memory and state
No edit path changes. State: none saved. Page memory: all picked files at once, 3.4 MB for every network (counted), handed over to the worker.

**Builder:** Astra, 50-70 min (guess). After landing 3, and after Taiwan is rebuilt (world data's work, not in these minutes).
**At landing (orchestrator):** one timing run from Start to the first trip figures for Tokyo + Osaka + London, for Taipei, and the seconds of the join alone. "Select all" once, on a free
computer, to say in the report what happens; no pass mark.
**T-750** (adding a network to a running game) later calls the same join; nothing here blocks it.
**VERDICT: simplest that works.**

## Tests
- `realStarts.test.ts`, rewritten expectations (list old and new in the report): click adds and removes one; no region in two networks; `partsOf` of London, Taipei, Tokyo
  gives three parts in that order, Taiwan's with nine dropped; whole Taiwan gives one part with none; "Select all" gives 70 regions and keeps the first; removing the
  first makes the next the start.
- `realJoin.test.ts`: `one_network_opens_its_own_bytes` still passes, and holds for whole Taiwan.
- One game run: pick Brussels and Taipei by clicks (one right, one left), Start, both networks drawn with trains running, no page error; one screenshot of the window and
  one of each city. `t3225-real-load.mjs` picks by the list: update it for the new click rule.
- Typecheck.

## Production files
- `trainworld/app/src/game/realStarts.ts`
- `trainworld/app/src/game/realNetworks.json`
- `trainworld/app/src/ui/NewGame.tsx#NewGameSheet`
- `trainworld/app/src/ui/NewGame.tsx#realNetwork`
- `trainworld/app/src/ui/NewGame.tsx#realNames`
- `trainworld/app/src/ui/RealNetworks.tsx#RealNetworks`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/checks/t3225-real-load.mjs`
- `trainworld/pipeline/realauto.json`
- `trainworld/pipeline/realauto.py#write_app_list`
- `trainworld/changelog/next.json`
- `trainworld/docs/ui-windows.md`
- `trainworld/docs/architecture.md`
- `trainworld/app/src/i18n/context.json`

## Look at in the first mixed game (track lead, 12-30, from T-8490)
In a game of both sides, on a network of the side that isn't the game's. Neither holds the landing up; if one is wrong, send it to me.
- A triple running 1-2-1: does the track inspector offer the Automatic direction button? The app compares with the game's side where a piece has no clear side of its own.
- A double branched off a wide piece in the middle of a line, then Automatic on it: it may take the game's side, since `side_near` doesn't walk through a branch.

## Order around the rebuild (agreed with world data, 12-30)
- Before landing 4: T-8486, landing 1, T-8405's sim part, T-8470, T-8474, then one rebuild of all 63 networks on one commit (1.5-2 h). Nothing that changes the save level lands while it runs; world data says when it starts and ends.
- Landing 4 waits for world data's word that Taipei's and Kaohsiung's metros run on the right in the rebuilt Taiwan file.
- A network added later at a newer save level: `realnet.py resave` brings the other files up to it.

## After the check (orchestrator, 12-31; overrides the above)

`T-8570-plan-check.md`: passes with fixes. Settled:
- **State now:** T-8405 is on master and Taiwan's `left` is gone from `realauto.json`; all 63 are being rebuilt today. `tw.regions.json` is written by world data
  after landing 3 lands; until then make one in your scratch folder with `pipeline/real_regions.py` (one core, seconds) from the shipped Taiwan save.
- **The regions file** is `real/<id>.regions.json`, `{ region: [[xMm, yMm], ...] }`; the dropped regions' pairs are flattened into `RealPart.drop`. Unlike the names,
  a missing or unreadable one is a failed download: never open the whole country uncut.
- `allRegions(regions, start)`: what is picked first, then the sheet's start city if built, then the list's order. `RealNetworks` gets the start city.
- **Start runs once:** `go()` reads the live value (`draft.busy.peek()`) and sets it before the first await, for every kind of start. While it is busy the
  choices in the sheet can't be changed (one place: the sheet's body is inert, not a `disabled` per control). Closing the sheet gives the start up: a
  download that ends later starts nothing.
- **Downloads:** at most 8 files at a time, through the shared line the app has for this (`SharedLine` or its like; no new queue class). The stall timer of
  a file starts when its own download does.
- **Phone:** "All of ...", "Select all" and "Clear" stand before the list of picked names, outside its scrolling box, so they are always in reach.
- Changelog: `--area other`, "can start a sandbox from the real networks of any mix of cities and regions".
- Production files also: `trainworld/app/src/i18n/context.json`, `trainworld/app/src/game/saveFile.ts` if the part's type moves.
- The files of `tai` and `kao` stay on the server for one update; dropping their rows is safe (no link names them, old games are ordinary saves).
- `t3225-real-load.mjs`: run it once on your tree; if it fails, give master's result.
- The timing run is the orchestrator's, as written.
