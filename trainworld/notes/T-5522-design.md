# T-5522: stable names for a place on a track (design look, read-only)

The code was read in tree `t5522-stable-track-refs`, branched from master `a7d2cef99`, before T-5472 and T-5484 land. No
code was changed. Line numbers are from that tree. This note goes to Fable/Carbon for review and to Anita for sign-off
before anything is built.

## 1. Short answer (for Anita)

- **Question.** A line, platform or waypoint has to say which track it means and where on it. That name should not
  change when the track's piece is cut in two.
- **What breaks the names today.** Every saved name is "piece, track key, metres along the piece". Laying a crossover,
  branching off mid-piece or placing a station cuts or renumbers pieces. Each of those edits rewrites every name on the
  piece, including names on tracks the edit never touches. Five places in the code each do this rewrite by hand.
- **Proposed name: the rail.** A *rail* is one single track as the player drew it. Its id never changes. A place on it
  is "rail id, metres along the rail". Splitting a piece copies the rail id onto both halves, so none of these names
  changes.
- **Pieces stay.** They are still how track is saved and drawn (item 10). The rail is just an id on each track record
  inside a piece.
- **T-5484 is not blocked.** T-5484 already stores stops by station node and platform (`RunStop`), not by piece. It
  can go ahead as designed. Only the meaning of the stop's `place` field changes later.
- **Not proposed for 0.5:**
  - Cutting only the touched tracks (option 1).
  - Giving each single track its own saved segment (option 3). This would drop pieces from saves, against item 10.

## 2. The rule, and how today's names fare

**Rule.** A stored reference names a single track, and a place on it, by something only an edit of that same track can
change. Edits that only change how tracks are stored (split, join, cut, renumber, save and load) never rewrite a
reference. Any piece-level form a reader needs is worked out from the stored form in one place, the way derived parts
are worked out from anchors today (`derived.rs:1-17`).

### Every stored reference today

| Reference | Type, file | Names |
|---|---|---|
| Line path, return path | `PathEntry` (`net.rs:1516-1555`): piece in 26 bits, part, key in 4 bits, dir, packed into a u64 | piece, key, part index, dir |
| Platform on an anchor | `PlatformAt::On` (`net.rs:378-381`) | piece, key, mid |
| Platform at a node | `PlatformAt::Slot` (`net.rs:379`) | slot across the node |
| Waypoint | `Via` (`vias.rs:18-30`) | piece, key, s |
| Spread push | `Push` (`net/spread.rs:48-60`) | piece, key, s range |
| Lateral profile | `TrackEase` (`lateral.rs:106`), stored inside the piece's `Tracks` | key, window |
| Turnback crossovers | `Network::auto_turnbacks: Vec<u32>` (`net.rs:1190`) | piece ids |
| Stop (T-5416, kept by T-5484) | `RunStop` (`runs.rs:23-32`) | station node, side, `place` (a slot, or a key on the anchor's piece) |
| Track-to-track connection | `TrackRec::end` (`tracks.rs:112-116`) | end ids, unique across the network and never reused |

The last two rows already have names that survive a split. `RunStop.place` is commented "stable across piece splits".
Track end ids are saved and never reused.

### Where references are rewritten by hand

1. **`Op::Split`** (`world/ops.rs:818-921`). It moves:
   - anchors (`:852-862`)
   - spreads, through `slice_lateral` (`lateral.rs:286-315`)
   - paths and return paths, renumbering parts (`:865-913`)
   - waypoints (`:897-900`)

   It also restores platform picks (`:901-911`).
2. **The join in `unjoin_near_after`** (`wasm/edits.rs:702-874`). It renames:
   - anchors (`:779-797`)
   - spreads, through `Op::JoinSpread` (`ops.rs:733-800`)
   - paths, through `joined_path` (`:814-834`)
   - waypoints (`:852-856`)
   - platform picks, through `plats_renamed_after` (`ops.rs:67`)
   - one-way flips, through `ones_flipped_after` (`ops.rs:84`)
3. **Station anchor cuts.**
   - `cut_path` and `uncut_path` (`derived.rs:250-286`) are called from `wasm/stations.rs:972,981`, `wasm/draw.rs:271,274` and `wasm/links.rs:1259,1278`.
   - Part indexes are positions along the piece (`derived.rs:112`: "every track of the piece is cut alike"). Adding one station therefore renumbers the parts of every line on every track of that piece.
4. **`wasm/copy.rs:339,364`** renames paths with `with_piece`.
5. **`world/impact.rs:120`** resets parts to 0.
6. **Save** (`save/encode.rs:15-35, 75-77`). Pieces are written as dense indexes and paths as `slot + 1 + 17 * part`. Piece ids are not kept across a save in any case.

### What causes a split

`Op::Split` is created in these places:
- crossovers: `crossovers.rs:787` (two splits, three halves), `:1026-1090`
- branches and route ends: `draw.rs:84`, `route.rs:897, 2576`
- stations: `stations.rs:696`
- `links.rs:1064`, `flyover.rs:648`, `rebuild.rs:1533, 1635`, `loops.rs:308`
- add a point: `edits.rs:425`

A crossover on 2 tracks of a quad splits all 4 tracks. It rewrites the lines on the 2 tracks it never touches, and the
undo history holds whole copies of those lines (`Op::Line` inverses).

## 3. The options

### Option 1: cut only the touched track(s) inside the piece

**What it is.**
- Widen `DerivedEdges.cuts` (`derived.rs:83`, today `(piece, chainage, node)`, and every track of the piece is cut) to also say which tracks are cut.
- A crossover or a mid-piece branch then makes a real switch node on its own tracks only. It stops splitting the host piece.
- Station anchors would cut only the station's own tracks (item 4: a station on the middle 2 tracks of a quad).

**1. Saves.**
- A new block for switch cuts, or a wider anchor record, plus one `save-levels/*.level` file. The anchor cuts themselves are worked out from station records and are not saved.
- Older saves load as they are: hosts that were already split stay as 3 pieces, which is valid storage.
- No conflict with T-5484.

**2. T-5484 stops.** No change. `RunStop` is already node-based.

**3. Item 10.** Keeps pieces as storage.

**4. Cost.** High, and it does not reach the goal.
- The compile has no junction at a cut today (`derived.rs:13`: "No junction stands at a cut", `d_inner_to`). A switch inside a piece needs ports, moves and track-end ids at a node that is not a piece end. That is new work in `compile.rs`, `net/conns.rs` and `stubturn.rs`.
- The crossover planner (`crossovers.rs:778-1090`, the `XoEnd::Split` paths) and the route splits (`route.rs:468-608, 715-897`) would be rewritten.
- The app draws crossover ends at piece nodes today.
- Names are still positional. A new cut on a track still renumbers that track's parts (`cut_path`), and `Op::Split` stays with all its carrying code for the other split causes. It makes rewrites happen less often; it does not remove them.
- Rough size: +600 to +900 lines, about −150.

### Option 2: per-track ids that survive splits (rails)

**What it is.**
- `TrackRec` gets `rail: u32`, unique across the network and never reused (like `end`), and `at`: the rail's chainage, in cm, at the piece's a end, plus a flip bit.
- The two halves of a split copy the record, as they already do. Only the second half's `at` moves on by `len1`. Keys are unchanged.
- One rail index, worked out the way `DerivedEdges` is, maps `(rail, m)` to `(piece, key, s)`. The piece holding a point is the one whose `at` is the last at or before `m`, so reshaping a piece never makes two pieces claim the same point.
- **Stored form:**
  - a platform is `(rail, mid)`
  - a waypoint is `(rail, m)`
  - a push is `(rail, [m0, m1])`. A push that runs on past a plain joint (T-4940) no longer needs a special case.
  - `RunStop.place` is a rail id
  - turnbacks are rail ids
  - a path entry is `(rail, dir, m_in, m_out)`. Pieces over the same rail in a row become one entry, and a turn at a cut stays two entries.
- **The piece form stays derived.** `PathEntry` and the `PlatformAt::On` / `Via` / `Push` fields are worked out in one place after each compile. Their 123 `path_edge(` sites (44 files) and 128 `PlatformAt::On` sites (28 files) stay as they are. Only writers convert.
- **Joins.**
  - Joining two halves of the same rail with matching `at` (removing a crossover or a station) rewrites nothing.
  - Joining two rails that were drawn separately keeps one of them. The other gets a session-only alias (`B → A, offset, flip`), which undo removes. A save writes canonical rail ids, so the alias table is never saved.

**1. Saves.**
- TWT7 body level 13 adds `rail` and `at` to each track record, a few bytes per track.
- A new block holds paths and the small references in rail form. One `save-levels/T-xxxx.level` file.
- Older saves, pre-rework (TWT4-6) ones included, load as follows: each piece's track gets a fresh rail with `at = 0`, and every reference converts one-to-one from `(piece, key, s)`. An optional pass can merge chains through plain joints into one rail.
- Round trip must be byte-identical on NYC and Tallinn (the same check T-5484 uses).
- T-5484's LRS1 `place` (a key) converts on load to the rail of the anchor's track: one line.

**2. T-5484 stops.**
- A stop is `(station node, rail, side)`, which is exactly the rules' "each stop naming a station, a single track and a side" (`docs/track-rules.md:31`).
- T-5484 can keep `RunStop.place: Option<u8>` as designed. The rail task changes only that field's type.
- Its widened Auto acceptance (`net/cycle.rs:479`) then compares rails instead of keys. Keys can be renamed by a join; rails cannot.

**3. Item 10.** Keeps pieces as storage and drawing. The rail is an id inside the piece's track record, like `end`. It is item 1, "single track is the only real unit", given a name.

**4. Cost.** Two tasks, each with its own level file.

- **R1 (rails and small references):**
  - Adds: `tracks.rs`, `net/store.rs` (allocator), `net/paths.rs` `split_plan` (`at` on the second half), a new `rails.rs` (index, resolve, alias, about 150 lines), save encode/decode, and the writers that build `PlatformAt::On`, `Via` and `Push`.
  - Deletes:
    - in `Op::Split`, the anchor, waypoint and spread carrying (`ops.rs:828-862, 897-900`)
    - `Op::JoinSpread` and its op (`ops.rs:733-800`, `world.rs:96-100`)
    - the spread half of `slice_lateral`
    - in the join, the anchor and waypoint renames (`edits.rs:779-797, 852-856`)
    - `plats_renamed_after` and the pick side of `plats_moved` (`net.rs:631`)
  - About +450 / −400.
- **R2 (paths):**
  - Adds: rail-form paths with the piece form derived; the router's output converts in one function.
  - Deletes:
    - the path rewrite in `Op::Split` (`ops.rs:865-913`)
    - `cut_path`, `uncut_path` and their three callers' loops (`stations.rs:950-988`, `draw.rs:271-274`, `links.rs:1249-1286`)
    - `joined_path` and its loop (`edits.rs:812-864`)
    - `copy.rs`'s `with_piece` renames
  - After R2, `Op::Split` is Node + Edge + Edge. Its inverse no longer copies whole lines.
  - About +300 / −450.
- **Risks.**
  - The derived views must be refreshed before reads in the middle of a batch. Today `Op::Split` reads records mid-batch (`ops.rs:828`, "a batch's ops before this one are not derived").
  - Float `m` at boundaries: snap to the nearest node within 1 cm.
  - Save churn twice before 0.5.
- **Reward.** No feature after this adds a carrier. Splits stop rewriting lines on tracks they don't touch.

### Option 3: each single track its own segment (T-5489)

**What it is.** Bundled centrelines are replaced by single-rail primitives, so a piece holds one rail.

**1. Saves.** A new network format (TWT8), with a converter for every save, as T-3953 was.

**2. T-5484 stops.** Stops name the segment, but segments still split, so references still need carrying unless rails (option 2) come too.

**3. Item 10.** Against it: "not a rewrite that drops pieces from saves".

**4. Cost.** Everything that lays tracks, draws them, picks them or computes offsets changes:
- `compile.rs` layout, `lateral.rs`, `spread.rs`
- every drawing tool
- the app's renderer and `pick.ts`

That is weeks of work and the highest risk. It also does not answer the question on its own, since splitting a single segment still renames.

**Keep it parked after 0.5.** If it is ever built, rails from option 2 carry over unchanged as segment ids.

### A cheaper hybrid that was considered: one remap function

- Each storage op (split, join, cut, copy) would emit a remap from old to new `(piece, key, s, part)`. One `remap_refs` function would apply it to every kind of reference.
- No save change. About +150 / −300.
- It gathers the five carriers into one, but names still change, undo still copies lines, and a split still rewrites untouched tracks' lines.
- It is a fallback if Anita doesn't want another save change before 0.5. It is not the answer to "a stable name".

## 4. Recommendation

1. **Option 2, as R1 then R2,** filed after T-5484 and before T-5486 (auto-laid crossovers, which add more splits) and T-5475 S1. R1 alone already removes every carrier except paths.
2. **T-5484 goes ahead unchanged.** Its stop model (`RunStop`: node, side, place) doesn't name pieces. Only `place`'s type changes in R1, with a one-line load conversion. Its `{after:T-5522}` can be dropped once this note is signed off.
3. **Option 1** stays a separate later question. With rails in place, it only saves pieces and the join on removal. It would matter for item 4 only if cutting all tracks at a station turns out to be visible, and it is not visible today.
4. **Option 3 (T-5489)** stays post-0.5.

## 5. Open questions

**For Fable/Carbon:**
- Should path entries name their in/out points by `m` (cm) or by node id? Nodes are exact, but a join deletes plain-joint nodes.
- Should `PlatformAt::Slot` platforms (at a node between two pieces) name the a-side rail or both rails? Level 48 turned old station nodes into anchors, so how many `Slot` platforms remain in real saves?
- Can the derived piece-form path be refreshed only for lines over changed rails, within the edit_bench budget?
- Alias table compared with rewriting on joins of rails drawn separately: which is simpler to test?

**For Anita:**
- Rails as the name of a single track (option 2), with two save-level bumps before 0.5: yes, or the remap-only fallback (no save change)?
- Should cutting only a station's own tracks (option 1 for anchors) be in 0.5 for item 4, or later?
