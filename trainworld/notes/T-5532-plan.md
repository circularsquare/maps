# T-5532 plan: one remap carries every reference across a split, a join or an anchor cut

The plan file could not be written: Write is disabled in this session, so the plan is below in full. Nothing was run, and no files were changed.

Written against master a8c9a1229, with T-5484 and all its stages landed. Paths are under `trainworld/sim/src/track/` unless they start with `docs/`. This plan replaces notes/T-5532-prep.md. That note was written before T-5484, so its `Op::Back`, `restore_plats`, `line_ops` loop and `wasm/edits.rs` site no longer exist. The join now lives in `world/join.rs`.

## Context
- A path entry, a platform, a waypoint and a run stop each name a place by piece, track key, part or metres along.
- A split, a join and an anchor cut rename pieces, keys and parts, so each of those edits must rewrite every reference on the pieces it touches.
- Five places do this by hand today, and they have drifted apart:
  - the old-save merge skips waypoints;
  - the Split skips a line whose only use of the piece is a waypoint;
  - the station cut finds earlier ops of the same edit with its own lookup, which misses ops inside a batch;
  - the join makes three passes over every line where one would do.
- Anita decided on 12-06 (DECISIONS.md, T-5522) to gather these into one helper with no save change, after T-5484.
- T-5481 waits on this task: its landing 1 makes split and join carry an end station using this helper.

## 1. Simplest model and invariant
- **Invariant:** a split, a join or an anchor cut renames every stored place on the pieces it rewrites, using one rule per kind of reference (path entry, platform, waypoint, run stop). Each edit states its mapping once, as a `TrackRemap` value, and no other code rewrites a reference across these edits.
- **Rule rows enforced:**
  - R3: no rail moves, because chainage is carried exactly.
  - R22: a pinned stop keeps its station, track and side.
  - R25: a waypoint stays on its own track.
  - R32: lines the edit did not touch keep their cycle.
  - R7 stays where it is (`slice_lateral`, `Op::JoinSpread`). No new row.
- **The store-once model is rails** (T-5522 option 2). References would name a rail id that splits never change, and every carrier would go. Anita turned it down on 12-06: no save change before 0.5, revisit only if split bugs still bite after T-5484.
  - Within her call, references stay positional, so each structural edit has to rewrite them.
  - The least code is one mapping per edit, one function per reference kind, and the one existing pass that writes each carried line once (`lines_renamed`).
- **On the edge:** `Cut` and `Uncut` exist only because a path entry counts its parts from the anchors along its piece. Rails would remove them too, but Anita declined that.
- **Left out on purpose:**
  - `wasm/copy.rs` renumbers whole pieces into another game, with no part, key or chainage change, and drops what isn't copied. `with_piece` is already its one function.
  - `impact.rs` `follows` compares lines and rewrites nothing.
  - Folding either into the helper would add an arm to every method with no rule shared. So the five copies are: Split, join, old-save merge, anchor cut, anchor uncut. TASKS' Goal says "all 5 split/join copies"; this plan reads those five as the ones just listed.

## The helper (new `world/remap.rs`, about 150 lines)
- **`pub(crate) enum TrackRemap`**, one variant per kind of edit:
  - `Split { edge, new_edge, len1: f64, c: u32 }`
  - `Cut { edge, k }`
  - `Uncut { edge, k }`
  - `Join { onto, parts: Vec<JoinPart> }`
- **`pub(crate) struct JoinPart { piece, flip, len, off, base, cuts, keys: [u8; MAX_TRACKS], stations: Vec<u32> }`**
  - Derives Clone, Debug and PartialEq, because it goes into `Op::JoinSpread`.
  - `JoinPart::new(net, onto: &Tracks, piece, flip, off, base)` sets:
    - `len` from `edge_len`;
    - `stations` from `stops_cut_on(piece)`, and `cuts` as their count;
    - `keys`: identity, then `keys[r.key] = onto.joined_key(&net.edge_recs[piece], r.key, flip)` for each track record.
- **`entry(p)`** returns one entry, or two in running order:
  - Split and Cut share one private rule, `cut(p, edge, c, into, base)`:
    - part j < c: unchanged;
    - j == c: `[p, (into, base)]`, reversed when running direction 1;
    - j > c: `(into, base + j - c)`.
    - Split uses `into = new_edge, base = 0`.
    - Cut uses `into = edge, base = k + 1`. This gives exactly what `cut_path` gives today.
  - Uncut: j > k becomes j - 1.
  - Join: `entry_part(onto, keys[key], base + (flip ? cuts.saturating_sub(j) : j), dir ^ flip)`.
- **`path(&[PathEntry])`** maps each entry, and pushes a remapped entry only when it differs from the last one pushed. That is the join's dedup today, and it is equivalent to `uncut_path`'s two special cases.
- **`place(piece, key, s: f64)`** is the one rule for a place on a track:
  - Split: `s >= len1` on `edge` becomes `(new_edge, s - len1)`.
  - Join: becomes `(onto, keys[key], off + (flip ? len - s : s), flip)`.
  - Cut and Uncut: nothing moves.
- **Built on `place`:**
  - `platform(&mut PlatformAt)` also swaps the face when flipped (`net::spread_face_swap`). This is T-5481's seam: its `Where::End` arm goes here.
  - `via(&mut Via)`.
- **`stop(&mut RunStop)`** (Join only): for a stop at a part's station on side 0 or 1, the side flips (`^= flip`) and the place maps through `keys`.
- **`line(&mut LineData) -> bool`** applies `path` to the path and the kept return, then `via` to each waypoint, then `stop` to each run stop.
- **`touches(net, l)`** is true where the line's path, kept return or waypoints use a piece, or (for Join) where a run stop is at a part's station.
- **`station_ops(net, nodes)`** returns an `Op::Station` for each station whose platforms changed.
- **`carry_lines(net, ops, prior, remaps: &[TrackRemap])`** is `lines_renamed` with `touches` as its filter and the folded `line` calls as its rename. `lines_renamed` (ops.rs:172) becomes `pub(super)`; its rule does not change.

## 2. Steps
1. **New files `world/remap.rs` and `world/remap_tests.rs`.**
   - `world.rs`: add `mod remap;` and `pub(crate) use remap::{carry_lines, JoinPart, TrackRemap};`.
   - `world/ops.rs`: `lines_renamed` becomes `pub(super)`.
2. **`world/ops.rs` `Op::Split` (:881-974).** Keep everything through `c` (:915). Replace :916-966 with:
   - `remap = TrackRemap::Split { edge, new_edge, len1, c }`;
   - `ops = remap.station_ops(n, anchors.iter().map(|a| a.0))`;
   - `ops.extend(spread_ops)`;
   - `carry_lines(n, &mut ops, &[], from_ref(&remap))`.

   The anchors are still read from records before the first apply (T-4037).
3. **`world/join.rs` `join_within` (:197-300).**
   - Build the `JoinPart`s from the piece iterator at :205, accumulating `off += len` and `base += cuts`.
   - Ops, in this order:
     - `Op::Edge`;
     - `station_ops` over all parts' stations;
     - `Op::JoinSpread { target, parts: parts.clone() }`;
     - the existing deletes (:239-242);
     - `carry_lines(net, &mut ops, prior, ..)`.
   - Delete `forward` (:198-200): its direction always equals the part's flip.
   - Also delete `order`, `renamed`, the anchor loop, the tuple build (:231-237), `joined_path`, the line loop and the two `_after` calls (:296-300).
   - Keep the debug_assert.
4. **`Op::JoinSpread` takes `Vec<JoinPart>`** (world.rs:95-99).
   - The apply at ops.rs:796-864 reads named fields and `keys[p.key]` instead of the tuple and the `key_map` search.
5. **`legacy.rs` `merge_ops` (:439-505).**
   - Two `JoinPart`s built against `m.joined.tracks`, with bases `[0, first.cuts + 1]`.
   - Ops, in this order:
     - the two `Op::Edge`;
     - `station_ops`;
     - the merged station `n` (:459-462, unchanged);
     - `carry_lines(net, &mut ops, &[], ..)`.
   - Delete the rest of the remap and line code, and the `plats_renamed` and `ones_flipped` calls.
6. **`wasm/stations.rs` `anchor_plan`.**
   - Keep `k` (:991).
   - Replace :992-1016 with `carry_lines(net, &mut line_ops, prior, &[TrackRemap::Cut { edge: e, k }])`.
   - This also drops the hand-rolled lookup of earlier ops (:997-1000).
7. **`wasm/draw.rs` `clear_lines` (:210-234).**
   - The body becomes `carry_lines(net, &mut out, &[], &[Cut { edge: w, k }])`, then `if flipped { ones_flipped(net, &mut out, |n| n == m) }`.
   - Bus and ferry lines have empty paths, so they drop out without their own check.
8. **`wasm/links.rs` (:1288-1314).**
   - Build one `Uncut` per cut, in the existing descending order.
   - Then `let mut uncut = vec![]; carry_lines(net, &mut uncut, &ops, &remaps); ops.extend(uncut);`.
   - With `ops` passed as `prior`, a line the reroute already set is uncut from that data. It is written as a second `Op::Line`, with the same final data, undo and impact.
   - I chose this over widening `lines_renamed` to rename lines already in `ops` for every caller. That widening would double-rename at `rebuild.rs:1280` and `crossings.rs:193`.
9. **Deletes and comment fixes.**
   - `derived.rs` `cut_path` and `uncut_path` (:247-286).
   - `net.rs` `carried_onto` (:365-376); trim the join clause from `slots_moved`'s doc (:354-356).
   - `ops.rs` `plats_renamed_after` (:57-66) and `ones_flipped_after` (:74-83). `plats_renamed` and `ones_flipped` call `lines_renamed` directly. Trim the re-export at world.rs:28.
   - Fix the comments naming `cut_path` (legacy.rs:434, draw.rs:207, derived_tests.rs:43).
   - Drop imports that become unused (join.rs:5 `Tracks`, world.rs:7 `with_piece`/`with_part` if flagged).
10. **`derived_tests.rs` `anchor`** (:50-64): its loop becomes `carry_lines` with `Cut`.
11. **Docs.**
    - `docs/track-and-service.md`:1131-1132: "`TrackRemap` (world/remap.rs) writes a path in parts at a new cut and takes one away, as it carries every path, platform, waypoint and stop across a split or a join."
    - `docs/track-rules.md`: R32's Code column adds `world/remap.rs` `TrackRemap`.
    - `docs/code-map.md`:77: append the `world/remap.rs` line.

## 3. Readers, from grep, with the owner after
- **`cut_path`** (derived.rs:250): derived_tests.rs:59, :61; draw.rs:227, :229; stations.rs:1008, :1012. Owner after: `TrackRemap::path` (Cut).
- **`uncut_path`** (derived.rs:270): links.rs:1294, :1298. Owner after: `TrackRemap::path` (Uncut).
- **`carried_onto`** (net.rs:367): join.rs:222; legacy.rs:452. Owner after: `TrackRemap::platform`.
- **`slots_moved`** (net.rs:357):
  - Go: join.rs:221, legacy.rs:451.
  - Stay, because they handle tracks added or removed beside a station: crossings.rs:331, links.rs:1519, oneway.rs:669.
- **`joined_key`** (tracks.rs:494):
  - join.rs:212, used at :221, :234, :251, :285, :297.
  - legacy.rs:442, used at :451, :474, :501.
  - Owner after: `JoinPart::new` only.
- **`plats_renamed_after`** (ops.rs:58): join.rs:296, world.rs:28, ops.rs:54. **`ones_flipped_after`** (ops.rs:75): join.rs:300, world.rs:28, ops.rs:71. Both go.
- **`plats_renamed`** (ops.rs:53):
  - Stays for: passing.rs:335, crossings.rs:193, draw.rs:195, links.rs:1323, rebuild.rs:1280, overtake/tests.rs:89, impact_tests.rs:569.
  - legacy.rs:500 goes.
- **`ones_flipped`** (ops.rs:70): legacy.rs:504 goes; `clear_lines` gains a call, replacing draw.rs:225.
- **`lines_renamed`** (ops.rs:172): ops.rs:59, :76, plus the new `carry_lines`. It stays the one pass that writes each carried line once.
- **`last_line`** (ops.rs:34): join.rs:271 moves into `carry_lines`. The hand-rolled copy at stations.rs:997-1000 goes.
- **`Op::JoinSpread`** (world.rs:95):
  - Writer: join.rs:231-238. Apply: ops.rs:796-864.
  - invariants.rs:320 matches it with a `{ .. }` pattern, so no edit.
  - Owner of its part list: the join's `JoinPart`s.
- **The line loops replaced:** ops.rs:946-966, join.rs:266-293, legacy.rs:479-498, stations.rs:996-1016, draw.rs:215-232, links.rs:1288-1314.
- **Waypoint carries:** ops.rs:957-959 and join.rs:282-287 go. copy.rs:350 and crossovers.rs:2336-2394 stay (see the last section).

## 4. Deletes
- `Network::cut_path` and `Network::uncut_path` (derived.rs:247-286)
- `PlatformsAt::carried_onto` (net.rs:365-376)
- `plats_renamed_after` and `ones_flipped_after` (ops.rs:57-66, :74-83), and their re-exports
- In `Op::Split`: the anchor loop, `split_path` and the line loop (ops.rs:916-966)
- In `join_within`: `forward`, `order`, `renamed`, the anchor loop, the tuple build, `joined_path`, the line loop and the two rename calls (join.rs:198-300, keeping the edge and delete ops)
- In `merge_ops`: the remap, anchor and line code, and the rename calls (legacy.rs:439-504)
- The line loops in stations.rs:992-1016, draw.rs:213-233 and links.rs:1288-1314
- `Op::JoinSpread`'s tuple type and its `key_map` search
- **Net non-test lines:** about -300 / +170, so about **-130**. The Goal asks for 0 or fewer.

## 5. What the player will see
Nothing. Every split, join, station placement, station removal and old-save merge leaves the same lines, platforms, stops and waypoints as before. The internal differences:
- A line whose numbering doesn't change no longer gets an empty line write.
- Deleting a station writes the uncut line after its reroute, instead of inside it.
- Old-save merges now carry waypoints, which saves that old don't have.
- Split's waypoint chainage is worked in f64, as the join's already is. That differs by at most the last bit of an f32.

No player text and no changelog item.

## 6. Edit time
**Ok.**
- `carry_lines` is one pass over the lines, with one path scan per line, as each site does today.
- The join drops from three passes over every line to one.
- `anchors_by_record` and `stops_cut_on` are read as today.
- No whole-world scan inside a loop over stops, pairs or lines; no cache skipped; nothing added per edit or preview.

## 7. Derived state
**None new.** The remap value lives only while one edit builds its ops.
- The join's platform, path, stop and spread renames now read one `JoinPart` list, where today they read two lists built from one `order`.
- `line_ones` and `line_plats` stay read caches, rebuilt by `set_line` from runs.

## 8. Production files
- **Code:** world/remap.rs (new), world.rs, world/ops.rs, world/join.rs, legacy.rs, derived.rs, net.rs, wasm/stations.rs, wasm/draw.rs, wasm/links.rs
- **Tests:** world/remap_tests.rs (new), derived_tests.rs
- **Docs:** docs/track-and-service.md, docs/track-rules.md (R32 Code column), docs/code-map.md
- **Overlap with open trees:** none on these files.
  - Open trees: t5348 (compile, cycle, validate, shunt, stubturn), t5901 and t5910 (demand, boarding), t5878 (strokeWidth.test.ts).
  - t5348 may edit track-rules.md R27 while this edits R32; whichever lands second rebases.

## 9. Done command, tests, fixture
- **Commands:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`. No `--full`, because no routes move.
  - `node trainworld/checks/gates.mjs --change refactor`.
  - `rg "cut_path|uncut_path|carried_onto|plats_renamed_after|ones_flipped_after" trainworld/sim/src` should find nothing.
  - No WASM build or app typecheck: nothing changes on the WASM or TypeScript side.
  - The NYC figure diff can be skipped, because loading a current save runs none of this code.
- **New pure unit tests** in world/remap_tests.rs, built from `entry_part` and `Via` / `PlatformAt::On` / `RunStop` literals, with no world:
  1. `split_and_cut_share_the_part_rule`: dir 0 and dir 1 paths over parts 0..2; Split at c=1; Cut at k=1 matches the old `cut_path` output written out; other pieces untouched.
  2. `cut_then_uncut_gives_the_path_back`: both directions, plus two descending uncuts folded as links.rs does.
  3. `join_flipped_maps_part_key_dir_and_merges_the_joint`: cuts=2, flipped, keys swapped; the two entries across the joint become one.
  4. `place_moves_waypoints_and_platforms`: Split at s below, at and above len1; flipped Join gives `off + len - s`, the key mapped and the face swapped.
  5. `join_turns_stops_at_its_stations`: sides 0 and 1 flip and their place maps; side 2 and an unlisted station stay.
- **Integration tests already in the suite:**
  - derived_tests.rs
  - legacy_merge_tests.rs
  - impact_tests.rs: `t5417_split_back_vias` (:335) and :974
  - exact_tests.rs :1007
  - vias_tests.rs :109
  - plats_tests.rs :121
  - stop_pass_tests.rs :336
  - lanes_tests.rs :1464-1509
  - spread_tests.rs :1887 and :2198
  - bundle_ways_tests.rs :258
  - anchor_tests.rs
  - station_join_tests.rs
- **Fixture to copy** if a join case needs a world: plats_tests.rs:121-142 (W - M - C joined across M).
- An assert that pinned an empty line write or a line-op count gets deleted, never loosened (DECISIONS 12-06).

## 10. Estimate and builder
- **Similar finished work** (Neon refactors on 12-09, launch to landing): T-5676 took 52 min (+65/-113), T-5677 took 77 min (+124/-143), T-5675 took 137 min (+260/-243).
- **This task:** about +270/-330 across 12 files, mechanical against the API above. **About 85 minutes** (75-95), so one landing. That is under the 150-minute line, so no Fable split is needed.
- **Builder:** Gemini Neon, with an Opus review before landing.
- **Safe stop if the run fills:** land the Split, Cut and Uncut half (steps 1, 2, 6-8, 10 and the cut/uncut deletes). Leave Join, the legacy merge, the JoinSpread parts, `carried_onto` and the `_after` pair as the remaining task. Each half nets negative lines on its own.

## Found on the way (not this landing; file or drop)
1. **crossovers.rs:2336-2394 `build_pending_line`** finds a pending edit's waypoints again after its crossovers split their pieces. It does this by geometry, scanning every piece for each waypoint. It could be carried exactly by the splits' `TrackRemap::Split`, once Op::Split's `len1`/`c` work (ops.rs:892-915) becomes a shared constructor.
2. **stations.rs:991** counts only the net's anchors when it works out the cut index, not anchors an earlier station of the same edit put on the same piece (the loop at :768). If one edit can place two anchors on one piece, the second cut renumbers wrongly. Worth checking before filing.
3. **impact.rs:148-153 `follows`** compares waypoints without masking them. So a split or join that carries a waypoint lists that line as the player's edit, and the line is routed again. This was already there before this task. Fixing it changes R32 behaviour, so it would be its own task.

VERDICT: simplest
edit time ok
derived state: none
visible: nothing
on the edge: rails (T-5522 option 2) would delete every carrier, Cut and Uncut included. Anita declined rails on 12-06, so within her decision this is the simplest model.
