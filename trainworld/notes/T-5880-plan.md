# T-5880 plan: a station's push is stored once, in its spread

**Orchestrator 14, 12-10 15:00 (the second Opus review's findings 1 and 2, artifacts/trainworld/claude-reviews/t5880-review.md, taken):**
- `opened_spreads` also exempts a laid end whose own piece already carries the station's push (`has_own_push`: the split
  halves a crossover leaves inside the S). Those halves are the station's own tracks (E1), so they recompute with it;
  refusing them broke mend's cycle crossovers inside an S.
- Clicking a spread station to start a branch puts the junction past the station's stored S (`branch_end`), not 5 m past
  the platform end, so branching from a spread station works. What the player will see: a branch started at a spread
  station leaves after its S curve.

**Orchestrator, 12-10 13:00 (from artifacts/trainworld/review/island-end-i3-diagnosis-2026-12-10.md):** add one step to
`t5880_station_past_extension_keeps_rails_joined`: delete the station, place a new island at the same anchor, rails meet
within 1 mm (her 12-10 re-add case). Existing saves' stale eases are T-6070's, not this task's.

**Round 3 (12-10), after the Opus code review of the first build** (artifacts/trainworld/review/t5880-code-written-review.md,
VERDICT FAIL, redo simpler). What changed and why:
- **The laid-end check after the fact goes** (`end_meets_drawn`, `opened_ends`). The refusal is now decided once, in
  `opened_spreads`, from stored data at the laid end. The geometric check couldn't see E16 links, and it let a 2-track
  branch through by shortening the station's S. Review taken.
- **One departure from the review: crossovers are not refused.** The review refuses every non-plain laid end, E16 links
  included. But the game's own Terminal scissors are laid "nearest the platform within the terminal throat"
  (turns.rs:164-191, `ensure_terminal_scissors` :422). The crossover spot search keeps clear of platforms and
  branches, but not of S curves (crossovers.rs:300-325). So refusing crossovers would refuse scissors at every spread
  terminal. A crossover joins two of the station's own pushed tracks and follows both by E16 (drawn.rs:87-119). Its
  rails meet before and after any station edit, so it never breaks the invariant. Her "refuse any branch started on a
  station's curve" is kept for every track that leaves the bundle. If she means crossovers too, the scissors must first
  move past the S, and that is a task of its own.
- **The seam test is symmetric**: `full + full_m > dist`, with m's own full S. The way-out reach covers m's S, and the
  beside scan stays at its old bound. Seamed neighbours are refreshed until none are new. Review taken.
- **Test fixes** as the review rules (fixture reads the anchor; reference station placed at the same anchor; t5399's
  seams come from a case table). Added: a 2-track branch case, an uneven-curve seam case, and a crossover-in-S case.
- Her answers stand: refuse track laid past a station too close to rejoin; refuse any branch started on a station's
  curve, single track included; close stations keep their tracks spread. Old saves are not migrated.

Paths are under `trainworld/sim/src/track/`. Written against master 2d09c6a81 and the tree `.tw-trees/t5880`.

## The case (confirmed by reading, then by the first build's tests)
- An island at a double's dead end is anchored 3 m back from the end (wasm/stations.rs:946-947). Its push runs open over
  those 3 m to node `nb`.
- On master, extending from `nb` pins a ±3 m `TrackEase` on `ext`, aimed at the drawn rail (push included). Deleting the
  station leaves `e` at ±2 m and `ext` at ±5 m. Lengthening it lays the engine's S onto `ext` on top of that ease (±8 m).

## Simplest model and invariant
- **Invariant: no stored ease holds any part of a station's push.** A push reaches past a node only as a push stored in
  its own station's spread. So every joint meets with and without pushes, and deleting or re-spreading a station moves
  both sides of the joint together.
- Four parts, one landing:
  1. **Push-free ends** (kept from the tree). `end_eases` and the route's pinned ends aim at stored offsets only.
  2. **The station carries its push** (kept). A laid end at a **plain continuation** sends the station into `opened`,
     and its strict recompute (`compute_station_spread_in` over its stored pieces plus the laid ones) carries the S, or
     refuses `NoRoomToSpread`. A plain continuation is a node of two ports, both pieces with the same track count.
     `pushed_legs` maps the same push across such a joint, so the rails meet by construction.
  3. **Every other laid end meeting a push is refused, from stored data.** A laid end whose node has a stored push that
     is non-zero (> 1e-6 m) at the end of a piece across is refused `NoRoomToSpread` in `opened_spreads` before any
     recompute, unless the node is a plain continuation or the laid piece is a crossover single
     (`is_crossover_single`). This covers a turnout or branch of any track count (E16-linked singles included), a
     track-count change at the platform end (a 1-track extension of a double-track dead-end island), and the stub
     tracks the line repair lays.
  4. **Facing S curves seam symmetrically.** Two matching facing pushes seam (open to `dist / 2`) when
     `full + full_m > dist`. Here `full_m = s_len(|d|, m's own spread speed)`, worked out as for our own S
     (spread.rs:1091-1093) over m's platform span on its piece. Non-matching pushes are unchanged.
- **Why nothing simpler works.**
  - Repair (re-ease ends after spread changes) keeps the copy and can't tell which end holds it.
  - A hand-built push leg double-counts on a short piece between two open ends, so it would need a copy of the seam rule.
  - A check after the fact misses E16 links and multi-track branches (the review's Ruling 2).
- R8 gains: spread is also worked out when track is laid at a plain continuation its push reaches. The refusal list adds
  branches and track-count changes where a push reaches.

## Changes
- **What the builder keeps from `.tw-trees/t5880`** (its diff, read-only here):
  - drawn.rs (`push_v_at` gone), lateral.rs (`taper_lens` and `pin_end_ramps` without speeds), draw.rs (one call);
  - ends.rs `end_off`, `end_target`, `end_eases`, `leads_at` and `LaidEnds.pinned`, all as built;
  - route.rs push-free `end_target_offs`/`route_end_targets` with signs from `w`, and pinned ends moved into `pinned`;
  - reroute.rs `marked` collecting `pinned`, `spread_plan` `mut`, and the call to `opened_spreads` after `end_ops`;
  - ops.rs: the `opened` field, its early-return check, and the opened-owner loop after `laid_validate`;
  - spread.rs `opened_spreads`' walk over laid ends and ports.
- **What changes in the tree:**
  - **net/spread.rs `opened_spreads`**:
    - returns `(opened owners with their laid pieces, refused nodes)`;
    - the E16 skip (:1603) goes;
    - per laid end that meets a non-zero push: a plain continuation sends the owner to `opened`; a crossover single
      skips; anything else adds the node to the refused list.
  - **world/ops.rs**:
    - `SpreadPlan.opened_ends` becomes `refused: Vec<u32>` (nodes);
    - `apply_spread_updates` turns each refused node into `NoRoomToSpread` when `validate`, before the opened loop
      (no recompute is wasted);
    - the post-pass block calling `end_meets_drawn` goes.
  - **world/ops.rs, the seamed refresh**: the second pass repeats its S-only refresh over newly seamed stations until a
    round adds none. Today's `ignored` list (ops.rs:432-433) becomes the next round's input. Each station is refreshed
    at most once per edit (`done`).
  - **net/spread.rs `spread_group`**:
    - `Stop::Station` seams when `same_shift && full + full_m > dist`;
    - the `way_out` reach for the station stop is `full + s_len(|d|, v_cap(piece))` (the longest matching S possible);
    - the `beside` scan in `room_out` keeps its bound at `full + SPREAD_CLEAR_M` (pass it in), so other stops cost what
      they did.
  - **ends.rs `end_meets_drawn`**: deleted.
  - **wasm/mend.rs**: where the repair keeps a sketch (mend.rs:105-111), it first runs `opened_spreads` on the laid
    edges. A refused end drops that candidate the way a candidate that doesn't fit is dropped. Crossovers are exempt,
    so Terminal scissors are unaffected. The worker says in its report which of mend's laid kinds can meet a push.

## Deletes
- ends.rs `end_meets_drawn`; ops.rs `opened_ends` and its post-pass; spread.rs's E16 skip in `opened_spreads`.
- Earlier rounds (kept deleted): `push_v_at`, `taper_lens`'s speed, `pin_end_ramps`' per-slot speed, `owed_v`,
  `spread_push_at` in `end_off`, `end_target_offs`' push-speed pairs.
- Tests: t5127 step 4 (the linear taper's width 5 m before the end), now covered by t5880's comparison with the
  station-placed-after world.

## Readers, from a search (one owner each)
| Thing | Owner | Readers |
|---|---|---|
| `opened_spreads` | spread.rs (tree :1594) | reroute.rs after `end_ops`; new: mend.rs:105-111 |
| `SpreadPlan.refused` (was `opened_ends`) | ops.rs `SpreadPlan` | ops.rs `apply_spread_updates` (early return, refusal) |
| `end_meets_drawn` | ends.rs (tree :224) | ops.rs (tree :458-465) only; both go |
| `Stop::Station` seam | spread.rs:1186 | every `spread_group` compute: placement, `refresh_stored_spread_s`, `compute_station_spread_in`, legacy init |
| seamed list | spread.rs `spread_groups_raw` | ops.rs:335 (`record_result`), :428-434 (second pass) |
| `is_crossover_single` | net (existing) | spread.rs:1341; new: `opened_spreads` |
| `end_off` | ends.rs:49 | ends.rs:111, :148, :185; `leads_at` adds the push back |
| `end_target_offs` | route.rs:1794 | route.rs:1773, :1775 |
| `Op::Laid` contents | ends.rs:35 | reroute.rs:394 (`marked`); route.rs:1461-1463; route.rs:2591 |
| `end_ops` | reroute.rs:377 | reroute.rs:98; mend.rs:108 |

## What the player will see
Deleting or lengthening a station at the end of a double track that was extended later no longer leaves the rails
broken at the old end. Track laid straight on past such a station curves back in as it would if the station had been
built after it. Refused with the existing "No room to spread out tracks here." (reused):
- extending past a station into a junction, ramp or another station too close for its tracks to rejoin;
- starting any branch, single or double, where a station's tracks are still curving apart;
- narrowing a double to single right at a station's spread end.

Crossovers laid there, by hand or as a Terminal's scissors, still go ahead. Two stations close together on one double
keep their tracks spread between them, and an edit to one can straighten a chain of such neighbours. The ack is
a-2026-12-10-5: it needs the track-count case and the crossover exemption added. Changelog: one fix item (track,
`--fix`), "Deleting or lengthening a station at the end of extended track no longer leaves the rails broken there."

## Edit time and derived state
- Edit time ok. `opened_spreads` is ports times the pushes on one piece per laid end, from the cached index. The
  recompute runs only at a plain continuation that meets a push. The seamed loop refreshes each flipped station once per
  edit, so the cost is that of a platform edit times the chain length. The beside scan keeps its old bound, and only
  the station-stop walk reaches further.
- Derived state: one copy fewer. Nothing new to keep in sync.
- Old saves: eases already laid onto pushes stay as stored, so deleting such a station still breaks there. Saves from
  before stored ends (`store_all_ends` on load, world/load.rs:97-102) now ease push-free with no recompute, so an
  extension past a station loads broken by 3 m. Not migrated (saves are hers). Say both in the report.

## Tests (what each must show)
- **spread_tests.rs `t5880_station_past_extension_keeps_rails_joined`** (fixture as `t5127_...`):
  - step 1: ±5 m over the platform as `anchor_of(se)` and `platform_len` give it, not up to `len`; rails meet at `nb`
    within 1 mm; `ext` has no eases and carries the station's push;
  - step 2: the reference world places the station with kind 3 on `re` at the anchor chainage read from `a`, and `ext`'s
    rails match within 1 mm every 10 m;
  - steps 3-5 as built (delete, undo, longer platform, `ext` drawn toward `nb`).
- **`t5127_...`**: step 1 takes the same platform window; step 4 goes; step 5 keeps the engine's result.
- **Turnouts on an S** (`t5880_turnout_on_station_s_refused`): at the same joint, a 1-track branch and a 2-track branch
  are each refused `NoRoomToSpread`, preview and edit alike, and the station's spread is unchanged after each. Also a
  1-track extension at the island's dead end is refused.
- **Crossover in an S**: a hand-laid crossover between the island's two tracks inside its S goes ahead. Then
  `remove_station`, and its rails meet both tracks within 1 mm.
- **`t5399_...`**: the expected seam comes from the case table (35, 65 and 140 m seam; 400 m does not). A seamed case
  holds the spread width at mid within 0.02 m; the unseamed case tapers to pitch.
- **Uneven seam** (new, spread_tests.rs): facing islands, one on a straight and one on a curve, at a distance between
  their two S lengths summed and twice the longer. Both seam, and the rails meet at the midpoint within 1 mm.
- **Stop rules:** `t5578_cut_and_laid_parts_meet_at_every_end`, save/tests.rs:1861, and the turns tests that lay
  Terminal scissors must pass unchanged in meaning. A failure there is the first unexpected failure: stop and ask.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `node trainworld/checks/gates.mjs --change fix`.
- Budget "Trip figures, sim". The seam change drops S speed limits between close matching stations, so the
  orchestrator's landing figure diff on the NYC save is worth running.
- Docs (not code, so not in the list): track-rules.md R8, plus the refusal row (branches and track-count changes where a
  push reaches; crossovers exempt).

## Production files
- trainworld/sim/src/track/net/spread.rs#opened_spreads#spread_group#room_out
- trainworld/sim/src/track/world/ops.rs#SpreadPlan#apply_spread_updates
- trainworld/sim/src/track/ends.rs#end_meets_drawn
- trainworld/sim/src/track/wasm/mend.rs (the keep step at :105-111)
- trainworld/sim/src/track/world/reroute.rs#apply_rerouted_inner
- trainworld/sim/src/track/wasm/spread_tests.rs#t5880_station_past_extension_keeps_rails_joined#t5880_turnout_on_station_s_refused#t5127_extending_past_dead_end_island_station_keeps_station_s
- trainworld/sim/src/track/wasm/offset_tests.rs#t5399_spread_double_to_spread_double_invariant
- Unchanged from the tree: drawn.rs, lateral.rs, wasm/route.rs, wasm/draw.rs, the rest of ends.rs.

## Overlap
- No in-flight tree touched these files at the first check. T-5881 is planned after this lands.

## Estimate and builder
- The rework on the tree: about 80 lines changed and 3 new test cases. **45-60 min, Gemini Neon** (resume the same
  agent; it knows the tree). The first build took one run, and T-5127-sized follow-ups took 40-80 min.

VERDICT: simplest
