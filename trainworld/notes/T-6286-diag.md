# T-6286 diagnosis: does a load change a saved fare, fare multiple or train count?

Read only, 12-13, master 17bf271c2 (the 0.5 beta) and tag v0.4.7.4 (live). Nothing run. Reports: feedback 1796958654
("fares reset or rise on every launch"), Discord 1579266705442734133 ("fare multiples and frequencies change by
themselves"). T-5634 ("Editing a line resets its fare settings") was closed 12-07 as already fixed.

## Premise

The general rule that should hold: **opening a save and saving it again with no player edit writes the same fares,
fare multiples and train counts** (a load is a fixed point). Where it fails, a player sees values move on relaunch.
Live branched from master on 11-26 (merge base 6692949a3, v0.4.7.1), so live lacks everything master landed after that.

## Observations

### 1. Live only: per-line fare multiples move to another line after a line is deleted (the main fare cause)

- The track save numbers lines densely (`sim/src/track/save.rs` at v0.4.7.4, top comment and `let lines = ... filter(line_ok)`),
  so after any deleted line every later line loads one id lower.
- Live writes the header's `fares.lines` (and `notes`, `lineDays`, shapes, hidden) under the ids as they were
  (`clock.worker.ts` save header at v0.4.7.4: `fares: { ...fares }`), and `loadFares` (`workers/clockFares.ts`) reads the
  keys as they are. So each line after the gap takes the multiple of the line above it; the last one's goes
  (`tidyLineFares` drops keys with no line).
- Holes come from more than the player deleting a line: live's quad-track twins (`sim/src/track/world.rs` `twin_ops` at
  v0.4.7.4) delete a twin line (`Op::Line { data: None }`) whenever a rerouting edit leaves the parent unable to run on
  both pairs, or the switch goes off. So an ordinary track edit near a quad-track line can shift every later line's
  multiple at the next load.
- Master fixed this on 11-29 (99bb00949 T-4747 / T-4713: `clockEdits.ts` `savedLineRecords` + `byLoadedId`, ids from
  `clockPanic.ts` `loadedLineIds`; 1d46ccf82 T-4764 for panic recovery). Neither is in v0.4.7.4. This is likely why
  T-5634 read as "already fixed": it was, on master only.
- **What the player sees (live):** after deleting a line or editing near a quad-track line, then relaunching, some
  lines' own fare multiple is now another line's (reads as "rose" or "reset"); line notes, icons, hidden state and money
  history move the same way. It happens once per gap, which for an active player is most launches. The shift is saved,
  so it can't be undone later.

### 2. Both versions: hand-set train counts lowered at every load where they are over the cap (deliberate, silent)

- `app/src/game/capLoad.ts` `lowerOverCap`, called from `workers/clockMain.ts` `restart` on every load but a panic
  rebuild (live: same code, `clockMain.ts` at v0.4.7.4). Each hand-set count above the panel's cap (whole trains the
  track runs plus one, `trainCap`) is lowered off the undo history, and the save is marked to be written
  (`saves.dirty ||= saves.loadLowered`).
- By design (T-3165) a track edit that lowers a cap leaves the count alone, so the panel can show 8 trains all session
  and 6 after relaunch. No message tells the player (no string for it in `i18n/messages/en.json`).
- **Not a fixed point.** Lowering one line at a time can tighten a line lowered earlier through shared track, so the
  next load lowers it again (notes/T-5505-p2-design.md section 2, "side observation"). Counts can creep down over
  several launches with no edit.
- **What the player sees (both):** train counts, and so headways and trains per hour, drop on relaunch with no edit.
  Yes, players would read this as "frequencies change by themselves", especially the repeat lowering.
- T-6398 (waits on Anita) repeats rounds until no line is over its cap, which makes it a fixed point but stays silent.
  Lines on an exact daily schedule are left out of it (and in effect on master too: their departures decide what runs).

### 3. Master only: load-time line mends can lower the cap, which feeds item 2

- `sim/src/track/world/load.rs` `reload_with` runs on every load: since dfd7cba60 (T-6392, 12-13, beta only) a stop
  neither direction serves is put back in the return trip (`runs::serve_unserved`); `keep_backs`, `settle_lines` and the
  older-save mends can also rewrite a line. A longer round trip or a busier shared track lowers the cap, and
  `lowerOverCap` then lowers the count on that load.
- Old 0.4 saves with twins: `save/decode.rs` (T-5476 fold, around line 1348) multiplies the parent's counts by its share
  count and drops the twin slots. Counts are meant to be kept, but rates are no longer taken from the save
  (`rates_from_save = false`), so trains per hour are settled again and can differ slightly on the first 0.5 load.
- T-6336 (reverted, re-landing after T-6398) mends lines that were broken at load so they run again. It will add
  lowerings on those lines and on lines sharing track with them, once, on real network starts and old saves.
- **What the player sees (beta):** on the first load of an older save, some counts drop once. It doesn't repeat unless
  item 2's leftover does.

### 4. Both versions: fares by city drop for a zone a replan removed (minor)

- `workers/saveFile.ts` `currentZones` carries `stars`, `goals`, `regions`, `notes` and more to a removed zone's
  successor (`zoneNow`), but not `fares.cityScales`. `clockFares.ts` `cityFares` then drops any key that isn't a
  current city (`isCity`). A player with fares by city on a zone renamed in a data update sees that city's multiple
  go back to default after the update. Once per data replan, not per launch.

### Paths checked that do not change anything on load

`loadFares` (master and live, same apart from imports): country scales (`keepOwn` with a reference country, else
`tidyOwn` to 0.01x), kind multiples (`tidyHsr`), transfer (`tidyTransfer`, capped to the base), curve (`tidyNodes`),
`basis`/`income`/start key conversions. All of these give the same result when applied twice, and the conversions are
skipped once the save carries `basis: "usd"` and `income`. The reference country is saved. Default fares follow
`countryIncome.json`, which hasn't changed since 10-27 (live and master have the same file, and the same `income.ts`). Nothing on the page sends a fare edit by itself: every
`setFares`/`setFareScale`/`setLineFare` call is a player action (`FareGraph.tsx`, `MoneyTab.tsx`, `LineMoney.tsx`,
`fareUndo.ts`). On master, line multiples stay on their lines across saves, deleted lines and panic recovery.
One gap stays open: the report's exact text and save were not available here, so which country, fare kind or line
type the player meant isn't known. Items 1 and 2 match the wording best.

## Recommended fix (simplest invariant)

- **Fares (item 1):** there's nothing to design. Master's T-4747 rule (per-line records written under the ids the load
  gives) already holds the invariant. It reaches live players only through the 0.5 publish or a 0.4.7.5 backport of
  99bb00949 (+ 1d46ccf82). Saves that already shifted keep the shift; the old pairing is lost, so it can't be repaired.
- **Counts (items 2 and 3):** the simplest model is **a save never holds a count over its cap**: lower the count inside
  the edit that lowers the cap (on the undo history, shown with that edit), so a load has nothing to lower and
  `lowerOverCap` becomes a fallback for older saves only. That reverses T-3165's "a cap that falls later leaves counts
  alone", which is a rule players reason about, so it's Anita's call. If she keeps load lowering, T-6398's rounds make
  it a fixed point (it stops creeping), and the remaining surprise is that it's silent.
- **Zones (item 4):** `currentZones` is the one owner of zone-keyed header fields; add `fares.cityScales` to it,
  through `zoneNow`, as `stars` and `notes` are.
- **Check:** this broke twice (T-5634, T-6286). A Rust or TS round-trip test: load a save with a deleted line, a line
  fare multiple, a by-city multiple and an over-cap count, save, load again, and require the second save's
  fares and counts to equal the first's.

## Reaches live players?

- Item 1: yes, live only, now. Fixed on master; needs the 0.5 publish or a backport.
- Item 2: yes, in both versions; the creeping part goes when T-6398 lands, in 0.5 only.
- Item 3: beta only (0.5), when it lands for players.
- Item 4: both, only at a data update that removes a zone.
