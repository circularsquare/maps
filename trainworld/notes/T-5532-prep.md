# T-5532 Prep: Consolidate Split/Join Track-Reference Remap Sites

Read-only audit & 1-shot implementation plan on `tw/t5532-remap-prep` (master `daa75bf06`, post-`T-5414`, pre-`T-5484`).
Implements Anita's Option B choice for `T-5522` (`DECISIONS.md` 2026-12-06; `notes/T-5522-design.md` §3 "A cheaper hybrid"):
one shared `TrackRemap` helper with **zero save-format change**, unit tests, and **net non-test lines `<= 0`**.

---

## 1. Governing Rules & Invariants

From `trainworld/docs/track-rules.md` and `trainworld/sim/src/track/invariants.rs`:

| Row | Summary | Why it constrains `T-5532` |
|---|---|---|
| **R1–R2** (`:51-52`) | Every track is its own unit; a piece bundles `1..=MAX_TRACKS` (16) side-by-side tracks. | Track `key` is 4-bit (`0..16`, `net.rs:1525`), so a join key-map fits in `[u8; 16]`. |
| **R3–R4** (`:53-54`) | A placed rail never moves when other track is laid, split, joined, or branched beside it; drawn path depends only on its own offset profile. | Remap must preserve ground position (`s - len1` on split, `off + (len - s)` on flipped join). |
| **R5** (`:55`) | New track starts at clicked end and finishes on the rail it joins. | Route/branch splits cut host pieces via `Op::Split` and rely on exact part/chainage remap. |
| **R7** (`:57`) | Splitting cuts stored offset profile (`lateral.rs::slice_lateral`); joining concatenates profiles. | `TrackEase` + `Push` slicing stays in `lateral.rs` (it also handles `end_station_shift` `shift: [f64; 2]`); `Op::JoinSpread` stays an apply-time op so multi-join batches compose. |
| **R18, R22–R25** (`:86, 90-93`) | Line is a closed stop list (`RunStop`: station, single track, side); pinned stops never move; Auto stops may re-pick; train passes each `Via` on its own track. | Post-`T-5484`, `RunStop::side`/`place` and `Via` are the only stop/waypoint refs carried across joins/splits. |
| **R32–R34** (`:115-117`) | Edit applies first; untouched lines keep their stored cycle unchanged; touched lines reroute or mark broken; `LineImpact` reports affected lines. | `world/impact.rs::follows` must keep recognizing carried `Op::Line` ops (including split/join/cut remaps) as non-player edits. |
| **I1** (`invariants.rs:5`) | Every running rail line's stored cycle closes (`run 0` + `run 1` pass `steps_on`). | Both `line_path` and `line_back` must be remapped in lockstep, preserving running order on `dir == 0` vs `dir == 1`. |
| **I2** (`invariants.rs:6`) | Every stored stop matches where the train stands (node, side, place). | `RunStop::side` (`^= flip`) and `RunStop::place` (`joined_key`) must stay in sync with `PlatformAt::On` and `PathEntry`. |
| **I3** (`invariants.rs:7`) | Placed rails never move (> 1 cm). | Split/join chainage and `TrackEase`/`Push` transforms must remain bit-for-bit equivalent. |

---

## 2. Audit of All Remap Sites on Master (5 Named + 1 Extra Found)

### 2.1 The 5 Named Sites + 6th Site (`legacy.rs`)

| # | File & Function | Lines | Operation & Exact Behavior |
|---|---|---|---|
| **1** | `sim/src/track/world/ops.rs` `Op::Split` | `:818-921` (`:850-913` remap) | **1 -> 2 split** of `edge` at `len1` into `[edge, new_edge]`, cut part `c = anchors(< len1).len()`. Same keys, no flip. Anchors with `mid >= len1` -> `(new_edge, mid - len1)`. `Via` with `v.s >= len1` -> `(new_edge, v.s - len1)`. Path: `j < c` keep; `j > c` -> `(new_edge, j - c)`; `j == c` -> `[p, (new_edge, 0)]` if `dir == 0` else `[(new_edge, 0), p]`. Reads records mid-batch (`anchors_by_record`). `slice_lateral` (`lateral.rs:286-315`) splits `TrackEase` + `Push`. |
| **2** | `sim/src/track/wasm/edits.rs` `unjoin_near_after` | `:702-874` (`:763-871` remap) | **N -> 1 join** of `order` pieces onto `e` with `(flip, len, off, cuts, base, joined_key)`. Anchors: `slots_moved(joined_key)` + `(e, off + if flip { len - mid } else { mid })`. `Via`: `(e, joined_key, off + if flip { len - s } else { s })`. Path: `key = joined_key`, `part = base + if flip { cuts.saturating_sub(j) } else { j }`, `dir = path_dir(p) ^ flip as u32` (note: `edits.rs:763-765` `forward`'s `fwd` is always `flip as u32`, so `forward` is redundant!), dedups consecutive identical `PathEntry`. Emits `Op::JoinSpread` (`ops.rs:733-801`) for `Push`. Calls `plats_renamed_after` + `ones_flipped_after` for `RunStop`. Batch-aware via `prior` (`last_line`, `last_back`). |
| **3** | `sim/src/track/derived.rs` `cut_path`, `uncut_path` + 3 callers | `derived.rs:250-286`; `wasm/stations.rs:948-988`; `wasm/draw.rs:253-278`; `wasm/links.rs:1249-1286` | **1 -> 1 anchor cut / uncut** on `e` at cut index `k`. `cut_path` is mathematically identical to `Op::Split`'s path remap with `second_edge = e, second_base = k + 1`! `uncut_path` shifts `j > k` down by 1 and dedups adjacent collapsed parts `k` and `k + 1`. `stations.rs` reads `prior`; `draw.rs` (`clear_lines`) also flips `ones_flipped` when `flipped` and skips bus/ferry; `links.rs` folds multiple `cuts` in descending `k` order and patches existing `Op::Line` in `ops` while dropping `back` if a removed station was in `b.stops`. |
| **4** | `sim/src/track/wasm/copy.rs` `paste_ops` | `:318-369` (`:324, 339, 341, 364`) | **1 -> 1 subgraph copy** via `ids.edge` / `ids.node` maps. Same keys, parts, dirs, `s`. `PlatformAt::On` drops if piece not in `picked` and runs `face_planned` if built. `d.path` maps `with_piece(p, ids.edge[&pe])`; `b.path` returns `Option<Vec<PathEntry>>` (drops `Op::Back` if any piece not in `picked`). `d.vias` remaps both `piece` and `hop` nodes via `ids.node`. `d.runs` remaps `node` and `serves`. |
| **5** | `sim/src/track/world/impact.rs` `follows` | `:122-133` (`:124`) | **Carry-detection predicate** (not a mutating remap): strips entries on `pieces`, zeros parts (`with_part(p, 0)`), dedups, and checks `kept(&now.path) == kept(&d.path) && bare(&now) == bare(d)` with `at`-station `RunStop` side/place masked. |
| **6 (Extra)** | `sim/src/track/legacy.rs` `merge_ops` | `:436-511` (`:440-509` remap) | **2 -> 1 legacy station merge** (called from `world/load.rs:125`): joins `[gone, keep]` or `[keep, gone]` around station node `n` into `keep`, inserting a new anchor cut between them (`bases = [0, order[0].cuts + 1]`). Otherwise **identical** to `edits.rs::unjoin_near_after` (same anchor rewrite, same path part/dir/key remap, same `plats_renamed` + `ones_flipped`). Currently omits `vias` (legacy saves predate `Via`), and harmlessly benefits from `TrackRemap::Join` dedup + `vias` support. |

### 2.2 Other Sites Checked (Out of Scope / Not Added by `T-5414`)

- **`T-5414` (`5579a239e`) added zero new remap sites.** `wasm/mend.rs` (`:1-164`) delegates all track edits to `lay_line` -> `Op::Split` and does no manual reference rewriting.
- **`world/reroute.rs::rekey_edges` (`:239-274`)** remaps `PathEntry` track keys via `net.rekeyed(p)` after a piece's track count changes in place (doubling/reducing a piece). It is not a split/join/cut remap and stays separate.
- **`wasm/draw.rs::Remap` (`:16-19, 148-177`)** is a lightweight `Vec<(u32, u32, bool)>` tracking old->new piece ids and flip flags across `with_clear` sketch retries so the caller's tool input targets the joined piece. Keep separate (or rename locally if confusing).
- **`save/encode.rs` (`:15-35, 75-77`)** renumbers pieces densely on save; untouched (zero save-format change).
- **`Network::auto_turnbacks: Vec<u32>` (`net.rs:1190`)** stores piece ids of auto-laid turnback crossovers; never remapped on split/join today (stale ids are filtered by `edge_ok` on read). Leave as-is.

### 2.3 What Disappears in `T-5484` vs Survives `T-5484`

`T-5532` lands **after `T-5484`** (`notes/T-5484-design.md`, `notes/T-5484-prep.md`).

- **Deleted by `T-5484` (do NOT carry into `TrackRemap`):**
  - `LineData::ones`, `LineData::picks`, `LineData::plats` and `Network::line_ones`, `line_picks`, `line_plats`, `picks_due`.
  - The T-5197 `restore_plats` double-`Op::Line` workaround in `world/ops.rs:901-903,910-912`, `wasm/stations.rs:973-975,985-987`, `wasm/links.rs:1268-1270,1283-1285`, and `world/reroute.rs:257-259,269-271` (existed only because `set_line` called `tidy_plats`).
  - `copy.rs:342-344` (`d.ones`, `d.picks`, `d.plats`).
  - `impact.rs:127-128` (`b.plats`, `b.ones` masking in `follows`).
  - `net.rs:633-637` (`self.plats` loop in `plats_moved`) and `net.rs:657-659` (`self.ones` loop in `ones_flipped`).
- **Survives `T-5484` (handled by `TrackRemap` / kept helpers):**
  - `LineData::path: Vec<PathEntry>` and `Network::line_back: Vec<Option<RoutedBack>>` (`RoutedBack::path`).
  - `LineData::vias: Vec<Via>` (`piece, key, s, hop, hop_idx, run`).
  - `LineData::runs: [Vec<RunStop>; 2]` (`RunStop::side`, `RunStop::place` — updated by `plats_renamed[_after]` and `ones_flipped[_after]` in `world/ops.rs`).
  - `StationData::at: PlatformsAt` (`PlatformAt::On { piece, key, mid, face }` and `PlatformAt::Slot(u8)`).
  - `Station::spread: Vec<Push>` (sliced in `lateral.rs::slice_lateral`, joined at apply-time in `Op::JoinSpread`).
  - `Tracks::eases: Vec<TrackEase>` (sliced/joined in `lateral.rs`).

---

## 3. Shared Remap Helper API (`trainworld/sim/src/track/remap.rs`)

Add `pub mod remap;` to `trainworld/sim/src/track/mod.rs` (sibling of `lateral.rs`, `derived.rs`, `vias.rs`, avoiding circular deps with `world`).

### 3.1 Types

```rust
use std::collections::HashMap;
use super::net::{
    entry_part, path_dir, path_edge, path_key, path_part, with_part, with_piece,
    Network, PathEntry, PlatformAt, RoutedBack, Tracks,
};
use super::vias::Via;
use super::world::{last_back, last_line, Op};

/// One source piece in a `TrackRemap::Join` onto `target`.
#[derive(Clone, Debug)]
pub struct JoinPart {
    pub piece: u32,
    pub flip: bool,
    pub len: f64,
    pub off: f64,
    pub cuts: u32,
    pub base: u32,
    /// `keys[old_key] = new_key` (`MAX_TRACKS == 16`, identity for unused slots).
    pub keys: [u8; 16],
}

impl JoinPart {
    pub fn new(piece: u32, flip: bool, len: f64, off: f64, cuts: u32, base: u32, target: &Tracks, from: &Tracks) -> Self {
        let mut keys = core::array::from_fn(|i| i as u8);
        for r in from.recs() {
            keys[r.key as usize] = target.joined_key(from, r.key, flip);
        }
        Self { piece, flip, len, off, cuts, base, keys }
    }
}

/// One structural track edit's mapping for piece/track/part/chainage references.
#[derive(Clone, Debug)]
pub enum TrackRemap<'a> {
    /// Split `edge` at chainage `len1` (anchor count `cut_part` before `len1`) into `[edge, new_edge]`.
    Split { edge: u32, new_edge: u32, len1: f64, cut_part: u32 },
    /// Insert anchor cut `k` on `edge` (same piece; parts >= `k` shift up).
    Cut { edge: u32, k: u32 },
    /// Remove anchor cut `k` on `edge` (parts > `k` shift down; `k` and `k+1` collapse).
    Uncut { edge: u32, k: u32 },
    /// Join ordered `parts` onto `target` (`unjoin_near_after` and `legacy::merge_ops`).
    Join { target: u32, parts: Vec<JoinPart> },
    /// Subgraph copy piece-id map (`wasm/copy.rs`).
    Copy { edges: &'a HashMap<u32, u32> },
}
```

### 3.2 Core Methods

1. **`touches_piece(&self, e: u32) -> bool`** — true iff `e` is rewritten by this remap.
2. **`remap_path(&self, path: &[PathEntry]) -> Vec<PathEntry>`** — unified implementation:
   - `Split { edge, new_edge, cut_part, .. }` -> `split_entries(path, *edge, *new_edge, *cut_part, 0)`
   - `Cut { edge, k }` -> `split_entries(path, *edge, *edge, *k, *k + 1)`
   - `Uncut { edge, k }` -> exact `derived::uncut_path` logic (collapses adjacent `k` / `k + 1` via `out.last() == Some(&q)`).
   - `Join { target, parts }` -> looks up `pt` by `path_edge(p)`; computes `key = pt.keys[path_key(p) as usize]`, `part = pt.base + if pt.flip { pt.cuts.saturating_sub(j) } else { j }`, `dir = path_dir(p) ^ pt.flip as u32`; emits `entry_part(*target, key, part, dir)` if `out.last() != Some(&step)`.
   - `Copy { edges }` -> maps `with_piece(p, edges.get(&pe).copied().unwrap_or(pe))`.
3. **`try_remap_path(&self, path: &[PathEntry]) -> Option<Vec<PathEntry>>`** — for `copy.rs:364` (`Copy` returns `None` if any `path_edge(p)` is absent from `edges`).
4. **`remap_vias(&self, vias: &mut [Via]) -> bool`** — returns true if any via changed:
   - `Split`: `v.piece == edge && v.s as f64 >= len1` -> `(v.piece, v.s) = (new_edge, v.s - len1 as f32)`.
   - `Join`: matches `pt` -> `(v.piece, v.key, v.s) = (target, pt.keys[v.key as usize], (pt.off + if pt.flip { pt.len - v.s as f64 } else { v.s as f64 }) as f32)`.
   - `Cut | Uncut | Copy`: `false`.
5. **`anchor_ops(&self, net: &Network, anchors: &[(u32, f64)]) -> (Vec<Op>, Vec<(u32, bool, [u8; 16])>)`**:
   - `Split { new_edge, len1, .. }`: rewrites `anchors` with `mid >= len1` (`PlatformAt::On { piece, mid, .. }` -> `(new_edge, mid - len1)`), emitting `Op::Station`.
   - `Join { target, parts }`: iterates `parts` and `net.anchors_on(pt.piece)`, applies `sd.at.slots_moved(|k| pt.keys[k as usize])` + `PlatformAt::On` `(target, pt.off + if pt.flip { pt.len - mid } else { mid })`, emits `Op::Station` when `sd != was`, and records `(node, pt.flip, pt.keys)` in `renamed` for `plats_renamed_after` / `ones_flipped_after`.
6. **`line_ops(&self, net: &Network, prior: &[Op]) -> Vec<Op>`**:
   - Single shared loop replacing the 5 duplicated `for l in 0..net.line_count()` loops in `world/ops.rs`, `wasm/edits.rs`, `wasm/stations.rs`, `wasm/draw.rs`, and `legacy.rs`.
   - Reads `d` and `back` from `last_line(prior, l)` / `last_back(prior, l)` falling back to `net.line_data(l)` / `net.line_back[l]`.
   - Skips lines where neither `d.path`, `d.vias` (for `Split`/`Join`), nor `back.path` touches the remapped piece(s).
   - Remaps `d.path`, `d.vias`, and `back.path`; emits `Op::Line` (when forward or vias changed) and re-emits `Op::Back` whenever `back` is `Some` (since `Op::Line` clears `line_back`).
7. **`strip_pieces(path: &[PathEntry], pieces: &[u32]) -> Vec<PathEntry>`**:
   - Shared helper for `world/impact.rs:124` (`follows`), removing direct `with_part` usage from `impact.rs`.

### 3.3 Per-Site Wiring After Consolidation

- **`world/ops.rs` (`Op::Split`, `:850-913`):**
  Construct `TrackRemap::Split { edge, new_edge, len1, cut_part: c }`; call `remap.anchor_ops(n, &anchors)` and `remap.line_ops(n, &[])`.
- **`wasm/edits.rs` (`unjoin_near_after`, `:763-871`):**
  Delete `forward`; build `parts: Vec<JoinPart>` directly from `pieces`; construct `TrackRemap::Join { target: e, parts }`; call `remap.anchor_ops(net, &[])`, `Op::JoinSpread` (reusing `parts`'s key map), `remap.line_ops(net, prior)`, and `plats_renamed_after` / `ones_flipped_after` over `renamed`.
- **`derived.rs` (`:250-286`):**
  Delete `cut_path` and `uncut_path` (one copy per rule); update `derived_tests.rs:62,65` to call `TrackRemap::Cut { edge: e, k }.remap_path(...)`.
- **`wasm/stations.rs` (`anchor_plan`, `:951-988`):**
  Replace 38-line loop with `let line_ops = TrackRemap::Cut { edge: e, k }.line_ops(net, prior);`.
- **`wasm/draw.rs` (`clear_lines`, `:253-278`):**
  Replace 22-line loop with `let mut out = TrackRemap::Cut { edge: w, k }.line_ops(net, &[]);` plus `if flipped { crate::track::world::ones_flipped(net, &mut out, |n| n == m); }` (verify bus/ferry lines have empty `path`, so `line_ops` skips them automatically).
- **`wasm/links.rs` (`:1259, 1278`):**
  Replace `net.uncut_path(&p, e, k)` with `TrackRemap::Uncut { edge: e, k }.remap_path(&p)` (keep its bespoke `ops` in-place patch and `keep_back` station filter).
- **`wasm/copy.rs` (`:339, 364`):**
  Use `let remap = TrackRemap::Copy { edges: &ids.edge };` -> `remap.remap_path(&d.path)` and `remap.try_remap_path(&b.path)`.
- **`world/impact.rs` (`:124`):**
  Replace `kept` closure with `crate::track::remap::strip_pieces(&now.path, pieces) == crate::track::remap::strip_pieces(&d.path, pieces)`.
- **`legacy.rs` (`merge_ops`, `:440-509`):**
  Build 2 `JoinPart`s with `base = 0` and `base = order[0].cuts + 1`; construct `TrackRemap::Join { target: keep, parts }`; call `remap.anchor_ops(net, &[])`, `remap.line_ops(net, &[])`, and `plats_renamed` / `ones_flipped`.

---

## 4. Line Budget & 2,000-Line File Cap Check

Measured on current `master` (`daa75bf06`), adjusted for `T-5484` having already removed `restore_plats` (~5L each in `ops.rs`, `stations.rs`, `links.rs`):

| File | Current lines | Delta (non-test) | Post-edit lines | Under 2,000? |
|---|---:|---:|---:|:---:|
| `sim/src/track/remap.rs` *(new)* | 0 | +165 | ~165 *(+~130 tests)* | Yes |
| `sim/src/track/mod.rs` | 125 | +1 | 126 | Yes |
| `sim/src/track/world/ops.rs` | 1,302 | −46 | ~1,256 | Yes |
| `sim/src/track/wasm/edits.rs` | 1,426 | −66 | ~1,360 | Yes |
| `sim/src/track/derived.rs` | 535 | −35 | ~500 | Yes |
| `sim/src/track/wasm/stations.rs` | 1,764 | −32 | ~1,732 | Yes |
| `sim/src/track/wasm/draw.rs` | 1,335 | −18 | ~1,317 | Yes |
| `sim/src/track/wasm/links.rs` | 1,505 | 0 | ~1,505 | Yes |
| `sim/src/track/wasm/copy.rs` | 418 | 0 | ~418 | Yes |
| `sim/src/track/world/impact.rs` | 333 | −1 | ~332 | Yes |
| `sim/src/track/legacy.rs` | 511 | −40 | ~471 | Yes |
| **Net non-test total** | | **−72** | | **Strictly `<= 0`** |

Every touched file stays well below the 2,000-line cap (`wasm/stations.rs` is highest at ~1,732 and *shrinks* by 32 lines).

---

## 5. Exact Unit Tests to Add (`track/remap.rs` `#[cfg(test)] mod tests`)

1. **`split_path_dir0_and_dir1_across_cut_part`**:
   - Piece `e` with parts `0, 1, 2` split at `cut_part = 1`: verifies `j < 1` unchanged, `j == 1` expands to `[e/1, new/0]` for `dir == 0` and `[new/0, e/1]` for `dir == 1`, `j == 2` shifts to `new/1`, and entries on other pieces are untouched.
2. **`split_via_and_platform_boundary`**:
   - `Via` and `PlatformAt::On` at `s < len1` stay on `edge`; at `s == len1` and `s > len1` move to `new_edge` with `s - len1`; entries on other pieces are untouched.
3. **`join_two_and_three_pieces_forward_with_dedup`**:
   - Joins `[e0, e1, e2]` onto `e1` with non-zero `cuts` and key permutation `[0->1, 1->0]`; verifies `part = base + j`, key remap, consecutive identical entries across the dissolved joint collapse to one `PathEntry`, and `Via` chainage shifts by `off`.
4. **`join_reversed_piece_flips_dir_part_key_and_s`**:
   - Joins `[e0 (flip=false), e1 (flip=true, len=400, cuts=2)]` onto `e0`: verifies `dir` flips (`0 <-> 1`), `part = base + (2 - j)`, `key` permutes, `Via.s` maps to `off + (400.0 - s)`, and `PlatformAt::On.mid` maps to `off + (400.0 - mid)`.
5. **`join_with_inserted_cut_matches_legacy_merge`**:
   - Two `JoinPart`s with `bases = [0, cuts0 + 1]` (exact `legacy::merge_ops` shape) with `flip = true` on `gone`: verifies parts on `gone` start after the inserted station cut and never collapse into `keep`'s parts.
6. **`cut_and_uncut_roundtrip_both_dirs`**:
   - `Cut { edge, k }` followed by `Uncut { edge, k }` on paths running `dir == 0` and `dir == 1` across parts `0..3` returns the original path identically; also verifies multi-cut descending fold.
7. **`copy_full_and_missing_piece`**:
   - `Copy` remaps present pieces via `remap_path` and `try_remap_path`; returns `None` from `try_remap_path` when any entry references a piece outside `edges`, while `remap_path` passes out-of-map pieces through unchanged.
8. **`out_of_range_and_deleted_piece_safe`**:
   - `Join` with stale `part > cuts` uses `saturating_sub` (no underflow panic); `Split` / `Cut` / `Uncut` / `Join` on a piece id not in the remap leaves `PathEntry` and `Via` untouched.

Plus existing integration tests that exercise every site end-to-end:
`derived_tests`, `legacy_merge_tests`, `world::impact_tests` (`t5417_split_back_vias`), `wasm::copy_tests`, `wasm::spread_tests`, `wasm::vias_tests`, `wasm::anchor_tests`, `wasm::station_join_tests`, `invariants_tests`.

---

## 6. What Could Go Wrong & Undo Cost

1. **`Op::Split` mid-batch `anchors_by_record` vs `net.anchors_on`**:
   `Op::Split` (`ops.rs:829`) runs mid-batch before derived views update, so it *must* pass its pre-computed `anchors: &[(u32, f64)]` into `anchor_ops` rather than reading `net.anchors_on(edge)`. Passing `anchors` explicitly in `anchor_ops` preserves this invariant.
2. **`wasm/draw.rs::clear_lines` `ones_flipped` when a line stops at `m` without running over `w`**:
   If `flipped == true` and a line stops at `m` (already routed elsewhere or broken), `clear_lines` still flips its `RunStop::side` at `m`. Calling `ones_flipped(net, &mut out, |n| n == m)` after `remap.line_ops(net, &[])` preserves that exact behavior because `lines_renamed` patches any `Op::Line` already in `out` or appends a new one.
3. **`world/impact.rs::follows` with `Via` on remapped pieces**:
   Today `follows` (`:125-132`) masks `path`, `runs`, (and pre-`T-5484` `plats`/`ones`), but does **not** mask `vias` on `pieces`. Do not change `follows` semantics in `T-5532` (keep it a pure mechanical refactor using `strip_pieces`) so `impact_tests` behavior is unchanged; note as a separate follow-up if ever hit.
4. **Undo cost**:
   Zero save-format change, zero WASM/TS API change, isolated to `sim/src/track/`. Reverting is a single clean `git revert` of one commit with zero migration or player-save impact.
