# T-6464 plan: each save block is read and written side by side

Revised after Opus's plan check (`notes/T-6464-check.md`). Written against master `981c0350a` from Finding 5 of `notes/code-health-2026-12-13-track.md`. Paths are under `trainworld/sim/src/track/` unless noted. No code was changed or run.

## Simplest model and invariant
- **Invariant:** `BLOCKS` in `save.rs` is the single source of truth for trailing blocks — one ordered table of `Block { tag, write, read }` — and both `encode_as` and `decode_read_at` loop `for b in BLOCKS`. Every block's `write_<tag>` and `read_<tag>` live side by side in `save/blocks/{early,mid,late}.rs`, sharing `W::tag` / `W::indices` and `R::take_tag` / `R::each_index` over `EncodeCtx` and `DecodeCtx`. Every tag literal appears once (in `BLOCKS`), passed into its writer and reader; read-only blocks set `write: None`.
- **Why nothing simpler works:** today the block order is written in three places (`BLOCKS`, `encode_as`, `decode_read_at`) with nothing checking they agree. One `BLOCKS` table eliminates all three copies and makes an unlisted written block structurally impossible. Splitting the 71 side-by-side read/write pairs across `save/blocks/{early,mid,late}.rs` (~550–800 lines each) keeps every file well under the 2,000-line limit (`decode.rs` is 1,998 lines today; one combined `blocks.rs` would exceed 2,000 lines).
- **Where the table model differs from master on malformed inputs:**
  - `LBS1` / `LBS2` (`decode.rs:175-195`) and `LFR1` / `LFR2` / `LFR3` (`decode.rs:266-294`) use mutually exclusive `match`/`if` in master, so a malformed save carrying two bus or two ferry blocks back-to-back would leave the second as unread bytes; as separate `BLOCKS` rows, both would be read. No build ever writes such a save, so no guard flag is added.
  - Every other block — including `LTE1`/`LTE2`, `LBL1`/`LKU1`, damaged `LBD1`/`LBN1` (`r.skip_rest()`), and unknown tags stopping reads — matches master identically.
  - The four between-block steps move to the top of the reader that follows them (running whether or not the tag is present): zeroing unbuilt `line_day` in `read_lbd1`, `line_one_way` default in `read_low1`, `LoopKind::Circle` init in `read_lbl1`, and `runs::share_ends` in `read_llt1`.

## Places that change
- **`save.rs`:**
  - Add `mod blocks;`, `pub struct Block { pub tag: &'static [u8; 4], write: Option<fn(&mut W, &EncodeCtx, &[u8; 4])>, read: fn(&mut R, &mut DecodeCtx, &[u8; 4]) -> Result<(), String> }`, and replace `BLOCKS: [&[u8; 4]; 71]` with `pub const BLOCKS: [Block; 71]` in exact wire order.
  - Add `W::tag(&mut self, tag: &[u8; 4])`, `W::indices(&mut self, tag: &[u8; 4], ids: &[usize])`, `R::each_index(&mut self, f: impl FnMut(usize)) -> Result<(), String>`, and `R::skip_rest(&mut self)`.
  - Move `OutPlace` (used by `body_at` and `LPX1`) and `saved_stops` (used by `write_lines`, `LOS1`, and `LPF2`) here as shared `pub(super)` helpers alongside `put_place` / `put_slot` and the existing `save.rs` validators.
- **`save/blocks.rs` (new):**
  - `EncodeCtx<'a>` (`net`, `nodes`, `edges`, `lines`, `node_id`, `edge_id`, `line_id`) and `DecodeCtx<'a>` (`net`, `n_nodes`, `n_edges`, `n_lines`, `level`, `unknown`, `dead_node`, `manual`, `ltw_counts`, `ltw_parent`, `ltw1_twins`, with `whole_rail` and `dead_node` helpers); re-exports `early`, `mid`, `late`.
- **`save/blocks/early.rs` (new, blocks 1–30: `LUI1`..`LFD1`):**
  - Side-by-side `write_*` / `read_*` pairs (`LUI1` through `LFD1`, with `LBS1`, `LFR1`, `LFR2`, `LHO1`, `LMN1`, `LTW1` read-only), plus `read_days`, `read_lpd1`, `pin_old_buses`. `read_lbd1` zeros unbuilt `line_day` before `r.take_tag(tag)`; `read_low1` sets `one_way_default` before `r.take_tag(tag)`.
- **`save/blocks/mid.rs` (new, blocks 31–55: `LGN1`..`LRW2`):**
  - Side-by-side `write_*` / `read_*` pairs (`LGN1` through `LRW2`, with `LBO1`, `LPF1` read-only), plus `read_lmv1`.
- **`save/blocks/late.rs` (new, blocks 56–71: `LTW2`..`LLG1`):**
  - Side-by-side `write_*` / `read_*` pairs (`LTW2` through `LLG1`, with `LTW2`, `LXS2`, `LTE1` read-only; `read_llg1` keeps `r.u32()?` for 64-bit bounds parity), plus `fold_ltw`. `read_lbl1` sets `LoopKind::Circle` before `r.take_tag(tag)`; `read_llt1` runs `runs::share_ends` before `r.take_tag(tag)`.
- **`save/encode.rs`:**
  - Extract `write_lines(&mut w, &ctx, spans)` and `write_blocks(&mut w, &ctx)` (one loop: `for b in BLOCKS { if let Some(write) = b.write { write(w, c, b.tag); } }`).
  - Drop `old: bool` from production `encode_as(net, level, auto_xos)`; gate `old_body` under `#[cfg(test)]` so `encode_old` (already `#[cfg(test)]`) calls `old_body` -> `write_lines(..., false)` -> `write_blocks` and production/WASM builds compile out `old_body`.
- **`save/decode.rs`:**
  - `decode_read_at` reads header, body (`read_body` / `read_old_body`), and lines, builds `DecodeCtx`, loops `for b in BLOCKS { (b.read)(&mut r, &mut ctx, b.tag)?; }`, then runs `blocks::fold_ltw`, `fold_manual`, `bump_tram_dwell`, `fold_links`, `store_old_votes`. Drops from 1,998 lines to ~600 lines.
- **`save/tests.rs` and `wasm/exact_tests.rs`:**
  - Update `BLOCKS` lookups to `.tag` (`save/tests.rs:69-70`, `:559`, `:1318-1321`; `wasm/exact_tests.rs:244-245`).
  - In `every_written_block_is_listed_and_counted_in_the_level` (`save/tests.rs:539-562`), delete the source-scraping half (`:540-549`) — now impossible by construction — and keep the level-count half (`:551-561`).
- **`docs/code-map.md`:**
  - Update line 66 to include `save/blocks.rs` and `save/blocks/{early,mid,late}.rs` (note: `t6386b` also edits `docs/code-map.md`; ours at rebase).
- **`checks/overlap.mjs`:**
  - Add `trainworld/sim/src/track/save/blocks.rs` and `trainworld/sim/src/track/save/blocks/{early,mid,late}.rs` to `HOTSPOTS` (`checks/overlap.mjs:22-25`).

## Readers, from a search
- **Public save API (`save::{encode, encode_with_auto, decode, decode_at, decode_read, convert_frame, LEVEL, BODY_LEVEL}`):** unchanged.
- **`BLOCKS` (owner: `save.rs`):**
  - `trainworld/sim/src/track/save.rs:314`
  - `trainworld/sim/src/track/save/tests.rs:69`, `:70`, `:548`, `:559`, `:561`, `:1318`, `:1319`
  - `trainworld/sim/src/track/wasm/exact_tests.rs:244`, `:245`
- **`encode_old` / `old_body` (test-only; owner: `save/encode.rs` `#[cfg(test)]`):**
  - `trainworld/sim/src/track/save.rs:23`, `save/encode.rs:63`, `:110`, `:1333`
  - `trainworld/sim/src/track/frame_tests.rs:95`, `nudge/tests.rs:134`, `save/tests.rs:216`, `:222`, `:251`, `tests.rs:466`
- **`OutPlace` / `saved_stops` (shared `pub(super)` in `save.rs`):**
  - `OutPlace`: `save/encode.rs:809-831` (`LPX1`), `:1446-1481` (`body_at`)
  - `saved_stops`: `save/encode.rs:137` (`write_lines`), `:477` (`LOS1`), `:1151` (`LPF2`)
- **Docs & tooling:** `trainworld/docs/code-map.md:66`, `trainworld/checks/overlap.mjs:22-25` (`HOTSPOTS`).

## Deletes
- 54 manual `if r.0.get(r.1..r.1 + 4) == Some(b"...") { r.1 += 4;` tag checks in `decode_read_at`.
- 12 duplicated count-and-index loops across `encode_as` and `decode_read_at`.
- Two hand-synced copies of the 71-block order (in `encode_as` and `decode_read_at`).
- `old: bool` parameter in production `encode_as` and non-test compilation of `old_body`.
- Source-scraping half (`save/tests.rs:540-549`) of `every_written_block_is_listed_and_counted_in_the_level`.

## What the player will see
Nothing. Pure internal refactor of track save reading and writing; wire format and encoded bytes are identical. No player-facing text and no changelog item.

## Not asked for
None.

## Edit time and derived state
- **Edit time:** unchanged. Same single linear pass over nodes, edges, lines, and the 71-entry `BLOCKS` table; no whole-world scan in a loop, no skipped cache, no per-edit save work. `R::each_index` avoids temporary `Vec` allocation.
- **Derived state:** none.

## Production files
- `trainworld/sim/src/track/save.rs#Block#BLOCKS#W#R#OutPlace#saved_stops`
- `trainworld/sim/src/track/save/blocks.rs#*`
- `trainworld/sim/src/track/save/blocks/early.rs#*`
- `trainworld/sim/src/track/save/blocks/mid.rs#*`
- `trainworld/sim/src/track/save/blocks/late.rs#*`
- `trainworld/sim/src/track/save/encode.rs#encode_as#encode_old#old_body#write_lines#write_blocks`
- `trainworld/sim/src/track/save/decode.rs#decode_read_at`
- `trainworld/sim/src/track/save/tests.rs#every_written_block_is_listed_and_counted_in_the_level` (+ `.tag` lookups)
- `trainworld/sim/src/track/wasm/exact_tests.rs#lxs1_round_trip` (`.tag` lookup)
- `trainworld/docs/code-map.md`
- `trainworld/checks/overlap.mjs#HOTSPOTS`

## Done command, byte-identity proof, and tests
- **Byte-identity proof (temporary test-only oracle, deleted before reporting):**
  - Keep master's `encode_as` and `decode_read_at` word for word as `#[cfg(test)]` copies (`master_encode_as`, `master_decode_read_at`).
  - Under `#[cfg(test)]`, every call to `encode_as` / `encode_old` and `decode_read_at` runs both the new implementation and the master copy and asserts equality on: encoded bytes, decoded `Ok` vs `Err` string, `unread` count, `encode(&new_net) == encode(&old_net)`, and decode-only flags (`bundles_known`, `spreads_known`, `balloons_old`, `rates_from_save`, `pace_from_save`, `ends_state`, `axes_old`, `faces_old`, `legacy_old`, `conns_old`).
  - Record a per-tag seen counter across `BLOCKS` during runs.
  - Run `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (covers body levels 7/9/12/13, `encode_at`, `encode_old`, and damaged-block tests).
  - Also run the ignored real-save tests (`legacy_merge_tests.rs:242`'s four repo saves + `T-6111-helsinki-day105.save` + any fetched saves under `artifacts/trainworld/scratch/*/fetched`).
  - Print the seen-tag count across all 71 `BLOCKS` entries; for any unseen tag, either run a one-off fixture exercising it or name why none exists.
  - Delete the temporary master copies and tag counter before final checks and reporting.
- **Final stop rules:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `node trainworld/checks/gates.mjs --change refactor`
- **Budget:** Trip figures, sim (full suite used during the temporary oracle proof; final run `agent_cargo.py test` + gates; no figure diff needed).

## Estimate
- **About 60–75 min**, Gemini Neon (matches Finding 5's 60 min estimate plus the temporary master-oracle verification across `test --full` and real saves).

VERDICT: simplest
