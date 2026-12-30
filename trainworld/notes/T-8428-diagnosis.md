# T-8428 diagnosis: "invalid commute between zones" on asianita-day568 (2026-12-30)

**The save is not the cause, nor is Singapore, and players of the live version don't have this.** The page ran in an
agent tree whose registry.json and market-rows.json were from the last freeze, while its packs were the main tree's
data/packs, which the China run had already rewritten. One pack that doesn't fit makes the game refuse every market pack
that arrived with it.

## How places are matched

- A save holds zone ids, never place numbers. `saveFile.ts` `zoneNow`/`currentZones` maps a removed id through
  zone-successors.json. Nothing keeps an old Singapore.
- Place numbers come from the page's registry.json. Zone counts per place come from its market-rows.json (`cities.ts`
  `marketWorld`). A pack's `commute_place` is checked against those two only (`build.rs` `build_for`, line 550).
- `demandWorkerPacks.ts` `openPacks` adds the packs that arrived together, then composes once. If composing fails it takes
  out and refuses ALL of them, since the error names no pack. It tries once more, then they stay out until a reload.
- A game load waits for all its market packs and sends them together, so one bad pack costs the save its whole market.

## The run

Tree t8287 (registry of freeze 20261230-041116, 11,724 places; Singapore 11714 with 34 zones, correct), its own Vite,
asianita-day568, clock paused, 12-30 about 07:35.

- 275 market packs refused: 17 "market pack's place out of range" (nan, jix, xuz, ...), 258 "invalid commute between
  zones" (tyo, osa, sha, hon, sin, joo, ... kog, inl, klu, pnt).
- By the files, 40 of the 275 don't fit the tree's registry. All are from the China run. sin, joo, kog, pnt, klu and inl fit.
- The T-8287 probe printed `g.pageErrors().slice(-4)`. kog, pnt, klu and inl are the last four of the list, not the only four.

File checks over every market pack (own place, own zone count, commute and everyday targets):

| Game json | Packs | Packs that don't fit |
|---|---|---:|
| tree t8287 | data/packs (12-30 07:27) | 80 of 4,950 |
| tree t8287 | freeze 20261230-035528 | 0 of 4,950 |
| main working copy | data/packs | 0 of 4,950 |
| freeze 20261225-120044 (live) | its own | 0 of 4,944 |

Not run: a second game load on matching packs. The file checks stand in for it.

## Why trees mix them

`agent-tree.mjs` links the tree's data/packs to the main tree's. Since T-6940 (3469abab7, 12-18) it no longer copies the
world run's game json into a new tree, and no longer warns that they differ. Nothing points the tree's Vite at the freeze
its json came from. Only 8800 and release builds set TW_PACKS.

At 07:50, 14 trees had json that matches neither a freeze on disk nor the main working copy, and the other 63 matched a freeze but
would still be served data/packs.

## Live

- 56ff0943c has the registry and rows of freeze 20261225-120044 to the byte. Eight market packs fetched from its data
  folder (v0.5.2) equal that freeze's: sin joo kog pnt klu inl nan tyo.
- Each release reads its own data folder, so a data update can't mix with an older page.
- From live to the main working copy, 43 zones have new place numbers, no id is gone. A save made today opens on the next
  release with the new numbers, by id.
- The same batch refusal is in the live code, so a release that shipped one misfit pack would lose every market opened with
  it. `pack_integrity.py` checks a pack's own place and zone count, not the places its commuters go to.

## Fixes

1. **Vite serves the packs its json belongs to** (pick). In `checks/dev-nowatch.mjs`, with neither TW_PACKS nor TW_APP_DIR
   set: the freeze whose game/registry.json and market-rows.json equal the tree's, else data/packs if they equal the main
   working copy, else don't start and say why. About 40 min. No figures change for players. Test: a node test of the
   three cases, then this save opened in a tree with no refusals.
2. **Only the bad pack is refused** (pick, second). `MarketPacks::add` checks the pack's own zone count and its commute and
   everyday targets against the world, and names the pack and the place. `build.rs`, `intercity/tests.rs`. About 30 min
   with the WASM. No figures change where packs fit. Test: a good pack and one naming an unknown place, the good one opens.
3. **The release check reads the targets too**, in `pack_integrity.check` (`market_zones.naming_gone` has the scan, about 9 s).
   About 20 min.
4. Leaving out only the commuters to an unknown place: not recommended. The place number may belong to another town, so it
   would hide a wrong match, and no player needs it.

## Unsure

- The 07:12 page itself wasn't seen: the match is the same tree, the same save, the same last four names and the probe's slice.
- Whether any market opened in the run wasn't read. The list includes Tokyo, Osaka, Shanghai and Hong Kong.
- Game checks run in trees while a world run was writing may have had no long trips. Which ones wasn't checked.

Scripts and output: `artifacts/trainworld/scratch/t8428/`.
