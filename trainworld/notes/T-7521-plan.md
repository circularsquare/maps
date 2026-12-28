# T-7521 Delete the old market drives layout

Read on master, 2026-12-27. Every player's data now has the new layout: 0.5.2 and 0.5.2.1 read freeze 20261225-120044, which holds
`market-zones.bin`, and so does `data/packs`. Of the freezes still kept, only 20261223-051216 lacks it.

## Present state

`market-drives.bin` ends in one of three ways: nothing after the ferries (before T-2424), every place's detours (before T-7520), or a u32 0
and the index of `market-zones.bin` (now). `pipeline/market_drives.py` writes only the last. Four readers still take all three:
`sim/src/demand/intercity/drives.rs` (`Table::listed` is an Option), `app/src/game/marketRule.ts` (`detoursIn` gives null),
`tools/ops/pack_integrity.py` (`zones_index` gives None) and `tools/deploy.py` (two tests for None).

## Rule

A drives table always ends in the index of `market-zones.bin`; anything else is refused as damaged. No table at all still means the rule's
drives, as today (a 404, the tests and tools that set none).

## Change

1. **drives.rs**: `listed` becomes `Vec<bool>`, empty with no table. `decode`: the tail must be `4 + 8n + 36` bytes and start with 0, else `bad()`;
   the branch that decodes every place's groups goes. `open` reads `listed.get(place).copied().unwrap_or(false)`. `close` always
   drops the place's detours. `heap_bytes` and the comments on `Drives`, `listed`, `decode` and `close` lose the old case.
2. **marketRule.ts**: `detoursIn` returns a Map. No table (`drivesHead` null) gives an empty one; a tail that isn't exactly `4 + 8n + 36` bytes, or a first u32 other than 0, throws (as in drives.rs), which
   `loadDrives` already retries and then rejects. `detours` is a Map or undefined before the first download; the 404 sets an empty Map.
3. **pack_integrity.py**: `zones_index` raises ValueError where it returned None, and always returns a dict. `drives_pair` drops its
   `is not None`. **deploy.py**: preflight's test becomes `if "market-zones.bin" not in live` after calling `served_zones_index` (keep the call:
   a table it can't read stops the publish); `detours_by_range` loses its None branch.
4. **Rust tests**, no new one:
   - `drives.rs` `bytes()` gets an index with every length 0, so `decodes_by_place_both_ways` stays as it is.
   - `zone_detours_by_place_and_zone` gives its groups to `open` place by place ("x" is unknown here, so its group goes; the asserts on `zone` stay).
   - `detours_by_place_are_those_of_the_whole_table` compares the old layout with the new. Keep its second half on `two` alone: a closed place's
     detours go, a wrong block is refused, a cut table is refused. Delete `one`, `whole`, `same` and the comparison. New name: `detours_open_and_close_with_their_place`.
   - `t4199.rs` `empty`: both tables get the index (no places: `0u32`, a u32 length, 32 bytes) and differ in the 32 bytes.
5. **Python tests**: `make_drives` (`test_freeze_carry.py`; `test_freeze_moved.py` uses it too, so its index is that of an empty `b""`) and `drives` (`test_pack_integrity.py`) end in an all-zero index, and the fixtures write the
   `market-zones.bin` it names beside the table. `test_a_table_that_indexes_the_zones_file_freezes_only_with_it` then only removes and restores that file.
   In the deploy tests the stand-in index `None` becomes `{}` and the served files include `market-zones.bin`; the case `(True, None, on_r2, False)` goes.
6. **Docs**: read the T-7520 paragraph of `docs/regional.md` (line 228) and drop any word of the older layouts.

**Expected results changed (approved here):** a table with no index is refused where it was read. Nothing else: the same trips on the same data.

## Deleted

The whole-table branch in Rust, both None cases in Python and the null case in TypeScript, and the test that compares the two layouts.

## Checks

Budget row "Trip figures, sim": `agent_cargo.py test intercity`, typecheck, `test_freeze_carry.py`, `test_freeze_moved.py`,
`test_market_drives_zones.py`. A worker may not run anything in tools/ops/: `test_pack_integrity.py`, and `pack_integrity.py` once on `data/packs`, are the orchestrator's before the landing. No game run in the tree; the landing's figure check must show no change at all.
No player text, no changelog item.

## Stop if

- Another reader of the table turns up (`git grep -n "TWD1\|market-drives.bin" -- trainworld`) that must still open the old layout.
- `pack_integrity.py` refuses `data/packs`.
- A Rust test outside `drives.rs` and `t4199.rs` fails.

## Production files

- `trainworld/sim/src/demand/intercity/drives.rs#Drives#Table#heap_bytes#decode#open#close`
- `trainworld/app/src/game/marketRule.ts#detoursIn#detours#loadDrives`
- `trainworld/tools/ops/pack_integrity.py`
- `trainworld/tools/deploy.py`
- `trainworld/docs/regional.md`
