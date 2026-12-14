I checked the rewritten T-6464 plan against master (`981c0350a`). It answers the first check's simpler model and all five of its gaps. One reader is still missing from its table.

VERDICT: simplest
- The plan now uses the single table the first check asked for: one `BLOCKS` list of `{tag, write, read}` rows, which both encode and decode loop over.
- I searched for steps that run between blocks in master's `decode_read_at`. There are exactly the four the plan moves into readers: line_day zeroing (`decode.rs:311`), the one-way default (`:365`), the Circle init (`:1276`) and `share_ends` (`:1311`).
- The other statements between blocks are local setup only: `manual` (`:342`), the `ltw_*` lists (`:394-396`) and `whole_rail` (`:811`). All of them become `DecodeCtx` fields or helpers.
- `LTE1`/`LTE2` (`:1178`) and `LBL1`/`LKU1` (`:1282`) are already tag loops in master, so separate rows read them the same way.
- The `LFR1`/`LFR2`/`LFR3` reader takes its version from `tag[3]` (`:268`, `:290`), which the plan passes in.
- The block counts add up. Master writes 58 tags directly, plus `LBL1`/`LKU1` through a loop (`encode.rs:1271`), so 60 written. The plan's 11 read-only rows bring that to 71, matching `BLOCKS` (`save.rs:314`).

edit time ok: this is the same single pass, and it runs only on save and load.

derived state: none.

visible: as asked.

limits: ok. There is no speed or memory stop rule. The only test change drops the source-scraping half of one test, because the table makes an unlisted written block impossible (`tests.rs:540-549`).

How the first check's gaps were answered:
- **Gap 1 (byte-identity proof): answered.** Master's encoder and decoder stay as test-only copies during the build. Every call compares bytes, the unread count, error strings and the ten decode-only flags. This runs over `test --full` and the real saves, with a count of which tags were seen, and the copies are deleted before reporting.
- **Gaps 2 and 3: answered.** `OutPlace` and `saved_stops` move into `save.rs`, which is 640 lines today, as shared helpers. Their readers check out: `OutPlace` at `encode.rs:809` and `:1446-1481`; `saved_stops` at `encode.rs:137`, `:477` and `:1151`.
- **Gap 4: answered.** `docs/code-map.md:66` is updated.
- **Gap 5: answered.** The production `old` flag goes, and `old_body` becomes test-only. Master's `old` affects only the lines section (`encode.rs:109`, `:136`, `:146`, `:149`), never a trailing block, so `write_lines(…, flag)` with `write_blocks` covers it.
- **The block the plan says the table does not fit:** a save carrying two bus blocks (`LBS1` and `LBS2`) or two ferry blocks back to back. Master reads only the first; the table would read both. No build writes such a save, and the plan says so. Its "a `saw_bus` flag if desired" is left open, so a fix is to decide it in the plan (I'd say no flag).

gaps: one reader the table misses.
- `checks/overlap.mjs:22-25` lists `save.rs`, `save/encode.rs` and `save/decode.rs` as save-format hotspots: a launch that declares no files is refused while another tree holds one of them.
- After this plan, new blocks go into `save/blocks/{early,mid,late}.rs`, which are not on that list. A tree could then change the save format without declaring files, and the clash check would stop catching it.
- Fix: add `save/blocks.rs` and the three `save/blocks/*.rs` files to `HOTSPOTS`, and add `overlap.mjs` to the plan's production files.
- I also checked the rest of the readers. Every `BLOCKS` and `decode_read_at` reader matches the plan's table: tests only, plus `docs/architecture.md:815`, which is still true after the change. The done command, the fixture handling and the test edits are covered. Nothing prices or charges an edit, so that part doesn't apply.

Fixes:
1. Add the four new `save/blocks` files to `HOTSPOTS` in `trainworld/checks/overlap.mjs`, and list that file in the plan's production files.
2. Decide the `LBS1`/`LBS2` and `LFR*` parity question in the plan instead of "if desired" (I'd say no flag).

CHECK: PASS WITH FIXES
