# T-5861 plan: every station on track stored on its home piece (landing 3 of notes/T-5481-design.md)

## Second run (orchestrator, 12-10; part of the plan, read first)
The first run (tree t5861, 12-09) stopped on its stop rule, not a crash: full suite 1684 passed, 36 failed, 11 of them
real. Those 11 became T-5978's groundwork; 9 of the 36 now pass on master. Its diff is a reference only:
artifacts/trainworld/review/t5861-run1.patch and t5861-run1-notes.md (why: artifacts/trainworld/review/stale-trees-2026-12-10.md).
Start fresh from master. Changes from the plan below:
1. Build `TrackRemap::Home` on master's `home_pick` / `home_at`; only the Slot arm is new. Don't re-implement a home pick.
2. Also delete the station tool's 2-port anchor arm (T-4877), which T-5978's plan put here.
3. The 27 known test-side failures (17 Slot/Axis label updates, 7 legacy_merge setups, t4036's setup, the capacity test
   expecting 1, t4033's raw Op::Edge step) are expected work, listed in the first run's notes; stop only on a failure
   outside them.
4. Save level 82 (T-6029 took 81).
5. Two more done checks: no exact line newly broken after loading the real saves (exact lines now break rather than
   move), and `RunStop::one` survives the old-save conversion.
6. Estimate 100-150 min plus those test edits; the safe-stop clause below stands.

Read-only round (Opus, 2026-12-09). Written against master 905c8372d (T-5481 L1a 9e704aec2 and L1b T-5914 have landed) plus notes/T-5860-plan.md, which is building in `.tw-trees/t5860`. I read that tree's diff only to confirm one fix it already has. Paths are under `trainworld/sim/src/track/` unless they start with `docs/`, `notes/` or `save-levels/` (`trainworld/sim/save-levels/`). Save this as `trainworld/notes/T-5861-plan.md`.

## Context
- **What exists now.** After L1a, L1b and T-5860, a station on a joint or track end *can* be stored on one home piece (`PlatformAt::On { piece, key, along: Where::End(i) }`). Every reader and tool handles that, and split, join, re-lay and delete carry it.
- **Nothing writes one yet:**
  - the station tool still places a node station by axis (empty `at`, so `set_station` makes `PlatformPlace::Axis`, net/stations.rs:920-931);
  - old saves still load their stations by slot (save/decode.rs:1745-1746).
- **What that leaves.** T-5655's mirror step (`turned_ops`, world/reroute.rs:107-120) still has work to do, and it is the derive-and-repair step T-5481 exists to remove.
- **This landing** switches every station on track to its home piece and deletes the turning at edit time.

## 1. Simplest model and invariant
**Model:**
- A station on track stores its platforms on one home piece.
- The home is picked once, the first time a station stands on track without one, by one function, `TrackRemap::home`.
- The same call renames what lines stored against the old form (stop sides, picks), the way T-5914's hand-over already does through `carry_lines`.
- Load, paste and the edit chain call it. Nothing else picks a home, and nothing turns a station.

**Invariant:** *after any load, paste or edit, every station whose node has 1 or 2 track ends has all its platforms as `Where::End` on one live home piece ending there (`home_end(n)` is Some).*
- So a stop's side and a platform's track count along that piece.
- No later edit changes which track a platform or pinned stop is on, or which way its trains arrive, unless the player edits it.
- Rows R14, R15, R18, R22, R32; precedence line 2. No new row.

**Why nothing simpler works:**
- **The station tool writes `End` itself** (the design's "station_ops places End platforms"). The same home pick is still needed in two other cases:
  - A station whose track was removed. T-5914's hand-over leaves it by axis when no piece is in line (stations.rs:412-414).
  - A pasted old clip.
  - One function picking the home is simpler than a second copy of the "widest piece" rule inside the tool. The by-axis form the tool writes lives only inside one edit; it is never seen after the edit and never saved.
- **Validate refuses an on-track station with no home** (the design's "invalid state"). That would break drawing track back to a station whose track was removed, which works today ("waits for new track", stations.rs:1028).
- **Convert right after the first derive, in `turn_old_axes`'s place, with decode writing slots into the load table** (the design's spot). It doesn't fit one landing:
  - `migrate_runs`, `keep_backs`, the fill loop and `merge_old_stations` (for saves at level 47 or below) all read slot and by-axis stations (world/load.rs:47-83).
  - `station_merge_within` refuses every by-track station (legacy.rs:313). Converting first would silently stop old saves' joint stations becoming anchors.
  - `convert_frame` re-encodes an old save without loading it (save/frame.rs:14-26), so a load table would also have to be written back.
  - That is about 60-70 more minutes, past 150. It is split off below.
- **A marker in the save's millimetres** (the design). The ids already say it. An anchor's node has no ports, so an `On` platform whose station's node is an end of its piece can only be at that end. Decode reads `End(i)` from `edge_a`/`edge_b`, and the writer puts 0 there. No reserved value, no new constant.

**On the edge:** the home step runs in the edit chain, where the T-5655 step was. It fires once per station:
- when a station is placed at a node;
- when a removed station's track comes back;
- when a station is pasted.

It stores the result and never picks again. It is not a repair of derived state: a station with no track has nothing stored to keep.

## 2. Changes from the design, found in the code
1. **The `derive_node` heading line is already in** (L1a, net/derive.rs:336-340; `home_end_heading` at :367-378).
2. **The station tool doesn't change.** Its node branches (wasm/stations.rs:700-718, :735-748, :750-764) keep writing an empty `at`, and the edit's home step stores the home before lines route.
3. **The load table, the old-save ruler and deleting `Slot` move to the split-off task.**
   - Decode still builds `Slot`, and `turn_old_axes` stays to turn saves at level 75 and below.
   - The load conversion runs after `merge_old_stations`, so every step before it reads the network exactly as master does.
4. **T-5706 is closed** by paste running `turn_old_axes` on an old clip, then the paste edit's home step.
5. **A station whose track was removed getting track back** was not in the design. The home step covers it, with the stop-side flip from the T-5481 review's finding 8.
6. **Review finding 8.** A westward home flips every stop side there. `TrackRemap::Home` carries `flip`, applied once by `stop_place` (the hand-over's rule) and told to `Frozen` through `carry`.
7. **Review finding 5.** An `End` was saved as a distance. Decode's node rule plus the level bump fix it.
8. **T-5860's `one` fix is required.** `anchor_laid_on` must read `one` by the compass for `End` too. The t5860 tree has this (its stations.rs:549); master's :528 still has `along = 1`. So T-5861 must start after T-5860 lands.
9. **T-5862 can't be pure deletion as filed.** `Slot`, `Turned`, `turn_old_axes`, `axis_swap` and the save writer's slot form are still read before the load conversion. Filing text is at the end.

## 3. Steps

### A. One home step (world/remap.rs, the owner of renaming across structural edits)
1. **`TrackRemap::Home { node, flip: bool, keys: [Option<u8>; MAX_TRACKS] }`** beside `Hand` (:59). `keys` is indexed by the old axis slot.
   - `stop_place` (:231-233) and `touches` (:287) share `Hand`'s arms through an or-pattern.
   - The other arms: `has_piece` (:99) is false, `place` (:134) returns `(p, None)`, `end` (:185) returns None.
2. **`TrackRemap::home(net, n) -> Option<(Self, PlatformsAt)>`.**
   - **Applies when:** `n` is live, a station, not `trackless`, has 1 or 2 ports, and `home_of(n)` is None.
   - **Home:** the piece ending at `n` with the most tracks, lowest id on a tie.
   - **`flip`:** `(node_heading[n] - d).cos() < 0`, with `d = geom::pos_at(edge_pieces(h), End(i).s(len)).2`. This is `derive_node`'s own test (derive.rs:336-340), so the side flips exactly when the heading does.
   - **Platforms:**
     - If all platforms are `Slot(s)` and each maps through `slot_on(n, h, Slot(s))` (stations.rs:613), each becomes `On { h, key, End(i), face: 0 }`, and `keys[s]` is that key.
     - Otherwise, `anchor_laid(h, End(i), station_one(n), false)` (stations.rs:508), with every key None, which frees the picks.
3. **`pub(crate) fn home_ops(net, nodes) -> (Vec<Op>, Vec<TrackRemap>)`.** It writes one `Op::Station` per converted station, then calls `carry_lines(net, &mut ops, &[], &homes)` (:318).

### B. Callers
4. **world/reroute.rs.** Replace the T-5655 block (:107-120) with `home_ops(&self.net, &der.nodes)` under `pre.as_mut()`.
   - Apply with `apply_and_derive_with`, then `merge_derived`, then `inv = Batch[inv2, inv]`, then `frozen.carry(&homes)`.
   - It stays before `anchor_follow_ops` (:123).
5. **world/load.rs `reload_with`.** Inside `if load`, after `merge_old_stations` (:81-83) and before `lay_old_loops` (:85):
   - run `home_ops` over all nodes and `apply_raw` the batch (no undo kept, as merge does);
   - derive once.
6. **`turn_old_axes` (load.rs:194-235)** becomes `pub(crate) fn turn_old_axes(net: &mut Network)`. Its body only touches the network today.
7. **wasm/copy.rs `paste` (:157-167).** Also derive the clip when `src.axes_old`, and call `turn_old_axes(&mut src)`. The paste edit's home step then stores the pasted stations' homes.

### C. Delete the turning at edit time
8. **net/derive.rs:** remove the push at :153-155 and `turned_round` at :559-566.
9. **net.rs:1145-1146:** remove `Derived::turned`, and its entry in reroute.rs:412.
10. **world/ops.rs:** remove `turned_ops` (:146-158). `Turned`'s doc (:76-81) becomes load-only.
11. **world/impact.rs:** remove `Frozen::turn` (:59-66).

### D. Save
12. **save.rs `put_place` (:582-586):** an `End` writes 0 in place of the millimetres.
13. **One helper, `where_on(net, node, piece, mm) -> Where`.** It returns `End(0)` when the node is `edge_a`, `End(1)` when it is `edge_b`, else `Mid`.
    - Read by `resolve_place` (:591-597, which gains `node`; its caller is decode.rs:766) and by the station block (decode.rs:1748).
    - No level check is needed, since validate refused such platforms before this landing.
14. **New file `save-levels/T-5861.level`** (makes the level 81): "T-5861: adds no bytes; a platform on a piece that ends at its station's node stands at that end (Where::End), its distance written as 0; older builds would read a distance there, so they refuse such a save".
15. **net.rs:556 doc:** "flipped by the axis turn (until <split-off id>)".

### E. Docs
16. **docs/track-and-service.md:**
    - **:1089-1092:** a station on a track end or joint is stored on its home piece, picked once (on placement, when its track is drawn back, or on paste). Only a station with no track goes by its node's axis.
    - **:1108:** `Axis` is for a station with no track, and an older save's node station converts as it loads.
    - **:1131:** the `TrackRemap` sentence gains "and gives a station on track with no home piece one, renaming its lines' stops there".
    - **:1145-1152:** drop the `turned_ops` sentence.
17. **docs/track-rules.md:** the Code columns of R14 (:80), R22 (:98) and R32 (:132) add `TrackRemap::Home`.

**Safe stop if the run fills:** land D, A, 5, 6 and 7 with tests 1 and 2, and file step 4 plus part C (with test 3) as their own task. Loads and pastes switch over, and `turned_ops` keeps guarding stations that edits make.

## 4. Readers, from grep, with the owner
- **`Derived::turned`** (net.rs:1146, goes):
  - writer: derive.rs:153-154;
  - readers: reroute.rs:111 and :412.
- **`turned_round`** (derive.rs:563, goes): caller derive.rs:153.
- **`turned_ops`** (ops.rs:149, goes): caller reroute.rs:112.
- **`Frozen::turn`** (impact.rs:61, goes): caller reroute.rs:117.
- **`Turned`** (ops.rs:82-144; owner world/ops.rs until the split-off):
  - reroute.rs:111 (goes);
  - impact.rs:61 (goes);
  - load.rs:220 (stays).
- **`turn_old_axes`** (load.rs:199): callers load.rs:38 and the new paste call.
- **`home_end_heading`** (derive.rs:368): callers :153 (goes) and :336.
- **`TrackRemap`** (remap.rs:50, owner):
  - arms: `has_piece` :95, `place` :134, `end` :185, `stop_place` :222, `touches` :273;
  - consumers: `carry_lines` :318 (through `lines_renamed`, ops.rs:163) and `Frozen::carry` (impact.rs:70).
- **New callers of existing functions:**
  - `home_of` (stations.rs:375), `anchor_laid` (:508) and `slot_on` (:613) are now called by `TrackRemap::home`;
  - `home_end` (:383) is now read by the real-save test.
- **Save:**
  - `put_place` (save.rs:575): called from encode.rs:806 and :1397;
  - `resolve_place` (save.rs:591): called from decode.rs:766. The station block's own copy (decode.rs:1745-1749) moves onto `where_on`;
  - `keyed_piece`, `plat_slot` and `plat_place` (save.rs:505, :557, :566) are unchanged; they already find a home station's piece.
- **Unchanged:**
  - validate.rs:293-311 (the split-off tightens it);
  - the `Axis` writer in `set_station` (stations.rs:920-931);
  - save/frame.rs:113;
  - merge, keep_backs and migrate_runs.

## Deletes
```
## Deletes
- world/reroute.rs:107-120, the T-5655 step: no edit turns a station
- world/ops.rs:146-158 turned_ops
- net/derive.rs:153-155 the turned push, :559-566 turned_round
- net.rs:1145-1146 Derived::turned, and its entry in world/reroute.rs:412
- world/impact.rs:59-66 Frozen::turn
- save/decode.rs:1745-1749's own piece-and-slot read (both read where_on)
- docs/track-and-service.md:1148-1149 "turned_ops never touches it"
```

## 5. What the player will see
Nothing in normal play.
- A station placed on a track end or joint serves the same tracks as before.
- Old saves load with every platform and pinned stop on the same track and side.
- A station whose track was removed and then drawn back keeps its stops' directions.
- Pasting a clip from a save at level 75 or below now keeps its joint stations on their tracks (T-5706).
- Saves written from this build show older builds the usual "saved on a newer version" message.
- No new player text, and no changelog item.

## 6. Edit time
**Ok.**
- The home step reads only the edit's own derived nodes. For each it does a few field reads, and real work only for a node station just placed, a station whose track came back, or a paste.
- That work is one `anchor_laid`, one `carry_lines` pass (O(lines × stops), the same cost `turned_ops` paid when it fired), and one small derive.
- A preview pays the same as the edit, since previews are dry runs of it.
- On load: one pass over nodes, one `carry_lines`, one derive.
- No whole-world scan inside a loop over stops, pairs or lines; no cache skipped; nothing added per save.

## 7. Derived state
**None new.** The home is stored once and moves only through split, join and delete. `Home` lives for one load or edit, as `Hand` does. The edit-time derive-and-mirror goes.

## 8. Production files
- **Code:**
  - world/remap.rs, reroute.rs, load.rs, ops.rs, impact.rs;
  - net/derive.rs, net.rs;
  - save.rs, save/decode.rs;
  - wasm/copy.rs;
  - sim/save-levels/T-5861.level.
- **Tests:**
  - save/tests.rs, wasm/platpic_tests.rs;
  - wasm/mend_tests.rs (one assertion);
  - wasm/tests/scenes.rs (the `node_station` comment at :294-297);
  - existing tests that assert `Slot` or `Axis` on a node station the tool placed. Grep finds 39 hits across 12 test files mentioning `Slot`, `Axis` or turning; the suite lists which ones actually change.
- **Docs:** docs/track-and-service.md, docs/track-rules.md.
- **Overlap:** t5860 lands first. Check `agent-tree.mjs list` at launch for open trees touching reroute.rs, load.rs or save.rs.

## 9. Done command, tests, fixtures
**Commands:**
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (loaded saves route through converted stations).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`, with an assertion added at mend_tests.rs:354: after load, every station with 1-2 track ends has `home_end`; print the count converted.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/load-invariants.mjs` (the save check allowed near a change to loading).
- `node trainworld/checks/gates.mjs --change refactor`.
- `git grep -n -e turned_ops -e turned_round -e "der.turned" -e "frozen.turn(" trainworld/sim/src` finds nothing.
- At landing, the orchestrator runs the NYC figure diff. Expect no line to move; anything over 1% is a conversion bug.

**Tests:**
1. **`t5861_old_save_stations_go_onto_home_pieces`** (save/tests.rs). Fixture: `t5600-west-node-station.net` at `T5600_LEVEL` (:1884). After load:
   - West, Mid and East each have `home_end`;
   - `t5600_tracks` (:1897) gives `(vec![-2.0, 2.0], -2.0)`, with its pinned place read as `On { home, key, End(i), 0 }`;
   - L runs and keeps its return;
   - `station_tracks`, build price and upkeep equal the values recorded by running the same test body on master first;
   - re-saving and loading at `LEVEL` converts nothing, and the saved bytes are equal.
2. **`t5861_pasting_an_old_clip_keeps_its_tracks`** (save/tests.rs). Paste the same fixture at `T5600_LEVEL` into `api_rich()`. The platforms end up at -2 and +2, and the pinned stop on -2. This closes T-5706.
3. **Rewrite `t5655_swinging_a_terminus...` (:2003) as a `t5861_` test** with the same body: East is `home_end` straight from the station tool, then the same tracks, arrival side and "no impact" assertions through both swings.
4. **`t5861_a_station_given_its_track_back_keeps_its_stops`** (platpic_tests.rs).
   - Fixture: `node_station(0, 0, vec![])` (:465), plus station W (`station`, :60) and line W-M (`line`, :96).
   - Cut the piece into M with `add_point_middle`, then delete the half ending at M.
   - Draw a double from the cut back to M, once toward M and once from M.
   - Each time: M is `home_end` on the new piece; L's stops at M have that piece's end side (t5655's `arrive` check); L runs; undo restores the saved bytes.
5. **Existing tests** that see `Slot` or `Axis` at a node the tool placed: assert the home form on the same physical tracks (`t5600_off`, :1888). If one fails for any other reason, stop and report it.

If a test shape doesn't come out in 2 runs, stop and report the shape needed.

## 10. Estimate and builder
**Similar finished runs** (launch to landing):
- T-5914: 81 min (+289/-79), the remap this reuses;
- T-5656: 94 min, a load-time turn of stored platforms;
- T-5654: 107 min;
- T-5655: 134 min, the closest semantic care.

**This landing:** about +150/-60 of production code plus about 200 lines of new tests, plus the existing tests that change. **About 120 minutes (100-150)**, so one landing.

**Builder:** Gemini Neon (her 12-08: Neon builds track rework), with an Opus review before landing. TASKS.md says "Opus, flagged". Keep the flag: before landing, the Opus review, the NYC figure diff and load-invariants.

## Filing text for the split-off (new id, before T-5862)
- **Line:** track-simplify. **Priority:** P1. **After:** `{after:T-5861}`. T-5862 becomes `{after:<new id>}`.
- **Title:** Old saves convert before anything reads them
- **Context:** Split from T-5861 (notes/T-5861-plan.md, section 2.3). About 90 minutes, Neon. In order:
  - decode puts slot numbers in the load table and never builds Slot;
  - `TrackRemap::home` runs right after the first derive with the save's ruler (`turn_old_axes` folded in, the table's line rows converted too);
  - `merge_old_stations` takes home stations (legacy.rs:313);
  - `convert_frame` keeps the table;
  - validate refuses an on-track station with no home;
  - then Slot, Turned, `turn_old_axes`, `axis_swap`, and the Slot arms of `platform_on`, `axis_slot`, `slot_on` and `put_place` go.
- **Goal:** An old save's stations are on their home pieces before any line is routed, and nothing in the game holds a platform by slot.
- **T-5862's Context becomes:** "Landing 4 of notes/T-5481-design.md, pure deletion: the by-slot and by-axis branches of the five edit tools, axis_relay_ops, shift_slot_stations, axis_slots, the slot_station guards, and clear_station_ops if T-5860's finding 3 was taken. Check whether StationData::one can read its way from the platforms, else leave it to T-5656. Sonnet, about 50 minutes."

VERDICT: simplest
edit time ok
derived state: none new
visible: nothing in normal play; an old clip's joint stations paste onto their tracks; new saves refuse older builds
on the edge: the home step sits in the edit chain where the mirror step was; it stores a home once, for a station on track that has none, and is the only place a home is picked
gaps: T-5862 as filed can't be pure deletion; the split-off is filed above

**For the orchestrator** (nothing here is for Anita):
- **Save level: yes, one file is needed** (`save-levels/T-5861.level`, level 81). Existing bytes get a new meaning, so older builds must refuse the new saves.
- **Split-off:** file the new task and retarget T-5862, using the filing text above.
- **Builder conflict:** TASKS.md says Opus; her 12-08 rule says Neon builds track rework. This plan picks Neon with an Opus review, keeping the flag. Your call.
