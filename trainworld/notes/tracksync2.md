# tracksync2: master into tw/track (2026-11-23)

Second master merge of the day (the first was tracksync, 2fe3a1e1). Brought in T-4069 (Ctrl+click bus stops), T-4064,
T-4093 and the rest of master since 4ce79c63.

## Conflicts
- sim/src/track/save.rs: both sides took level 39 and a 42nd block. Master's 39 = `LBE1` (exact bus stops, T-4069);
  the track rework's 39 = `LBN1` (bundles, T-3949), 40 = TWT7, 41 = TWT7 body level 3. Merged: `LEVEL` 42, `BLOCKS`
  43, written and read in the order ... `LBO1`, `LBE1`, `LBN1`. `LBN1` stays last because a damaged `LBN1` skips the
  rest of the bytes and the test helper `save::bare_end` cuts at it. The pin test reads (42, 43).
- app/src/workers/saveFile.ts: `SAVE_LEVEL` 42 (the Rust test pins it to `LEVEL`).
- checks/INDEX.md: regenerated with tools/checks_index.py.
- docs/track-and-service.md (T-4069's line): `LBE1` now says level 42.

## Old saves
Every block is optional and read only if its tag is next, and no read compares the game level with anything from 39
to 41, so the two meanings of 39 never collide: a master save (level 39, ... `LBO1` `LBE1`, TWT6 body) reads `LBE1`
and finds bundles on load; a tw/track save (level 39-41, ... `LBO1` `LBN1`) skips the missing `LBE1`. Both are under 42,
so neither build's save is refused.

Checked with a scratch Rust test (removed; kept at scratchpad tracksync2/master_save_test.rs): T-4069's exact stop
beside a station, written as a master save (`encode_old` cut before `LBN1`: TWT6, `LBO1` then `LBE1`), loads on the
merged build with the stop still plain (KIND_MIDDLE, at 6120 m).
