T-6464 plan check. I read the plan, task, finding 5, T-6017's plan and master `981c0350a` (`save.rs`, `save/encode.rs`, `save/decode.rs`, `save/tests.rs`).

**Finding 5 is still true on master.** The last two commits touching save code were small: bb8904853 changed 9 lines in decode and 4 in encode, and ce4dec4ac only touched tests.
- `decode_read_at` is still one long function, `decode.rs:56-1423`, with hand-written tag checks such as `:145`, `:151`, `:159` and `:1283`.
- `encode_as` is still one long function, `encode.rs:96-1330`.
- `encode_as` still takes the production `old` flag (`encode.rs:96`, `:109`). `encode_old` is already `#[cfg(test)]` (`encode.rs:62`); `old_body` is not.

**The block order is written in three places today, and it still would be after this plan.**
- The `BLOCKS` list in `save.rs:314`.
- The new `write_blocks` call list.
- The new read call list in `decode_read_at`.

Nothing checks that the three agree. If a builder swaps two blocks in both call lists, every round-trip test still passes while old saves stop loading. The plan makes the two call lists explicitly "match BLOCKS" by hand, so the three-copy problem becomes permanent.

simpler exists: make `BLOCKS` a single table with one row per tag: `{ tag, write: Option<fn(&mut W, &EncodeCtx, tag)>, read: fn(&mut R, &mut DecodeCtx) -> Result }`. Encode and decode each become `for b in BLOCKS`.
- The steps master runs between blocks move into the reader that follows them. The Circle init (`decode.rs:1276-1281`) goes into `read_lbl1`, `share_ends` (`:1311-1317`) into `read_llt1`, and the line-day zeroing into `read_lbd1`. Each reader runs whether or not its tag is present.
- Read-only blocks get `write: None`. LBS1/LBS2, LFR1-3, LTE1/2 and LBL1/LKU1 become separate rows.
- An unknown tag still stops the reads exactly as master does.
- The first half of the source-scraping test (`tests.rs:540-549`) can then be deleted rather than patched, because a block that is written but not listed can no longer exist. Only the level-count half stays.
- The plan's patched scraper (looking for `w.tag(b"`) would still miss LBL1/LKU1, which master writes through a loop variable (`encode.rs:1271-1276`).
- Cost: the same single landing. The three tests that look up block positions (`save/tests.rs:69`, `:1318`, `wasm/exact_tests.rs:244`) change to `.tag`.

edit time ok: the same single pass. A call through a function pointer per block costs nothing measurable.

derived state: none.

visible: as asked.

limits: ok. There is no speed or memory stop rule. The plan changes only the scraper test; what it guards ("a written block is listed in BLOCKS") is named in the plan.

gaps: five.

1. **The byte-identity proof is not enough.**
   - Two saves don't cover every block. The plan never checks which of the 71 blocks those two saves actually contain. Most read-only legacy blocks (LHO1, LMN1, LTW1, LBO1, LPF1, LTW2, LXS2, LTE1, LFR1/2, LBS1) and rare writers (LMV1, LXD1, LBK1, LLG1, LBZ1, LPX1) are probably in neither save.
   - Re-encoding misses state that only decode sets. It cannot see the unread count that `decode_read` returns, or flags that never reach the bytes: `bundles_known`, `spreads_known`, `balloons_old` (`:1289`), `rates_from_save`/`pace_from_save` (`:208`, `:1377`) and `ends_state`. It also never reaches the error paths: truncated input and the damaged LBD1/LBN1 skip.
   - The plan relies on round-trip tests (new writer against new reader). These pass even when both sides change the format the same way.
   - Fix: during the build, keep master's `encode_as` and `decode_read_at` word for word as temporary test-only copies. Under test builds, make the new functions compare against those copies on every call.
     - Compare the bytes, the unread count, the `Err` strings and the flags above.
     - Run that through `agent_cargo.py test --full`. This covers body levels 7, 9, 12 and 13, `encode_at`, `encode_old` and the damaged-block tests.
     - Also run the ignored real-save tests: `legacy_merge_tests.rs:242`'s four saves plus the fetched saves under `artifacts/trainworld/scratch/*/fetched`.
     - Count which BLOCKS tags were seen, and either build one fixture for each unseen tag or name why none exists.
     - Delete the copies before reporting.
2. **`OutPlace` cannot move into `mid.rs`.** The body writer uses it (`encode.rs:1446-1481`), so it has to stay shared.
3. **`saved_stops` cannot move into `early.rs`.** The line writer (`encode.rs:137`) and LPF2 (`:1151`) use it too.
4. **`docs/code-map.md:66` would go stale**, because the plan leaves it untouched. It needs an owner at landing.
5. The plan's line "keep `encode_old`" is a no-op: it is already test-only. Only `old_body` and the production `old` flag actually change.

VERDICT: FAIL - redo simpler: one BLOCKS table of {tag, writer, reader} that both encode and decode loop over, with the steps between blocks moved into the next reader and the scraper test dropped; prove byte identity by comparing against master's encoder and decoder on every call in the full test suite and every save on disk.

CHECK: FAIL
