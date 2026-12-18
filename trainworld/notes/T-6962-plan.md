# T-6962 plan: Add a track keeps the part that fit

**Call made mid-build, 12-18 03:32 (orchestrator, to t6962):** Opus review: PASS (artifacts/trainworld/claude-reviews/t6962.md); read its note on a test shape and add the test if it names one that fails on master, else say why none. Then run the full Rust suite (agent_cargo.py test --full) and the gates, and report. A failing test: fix your own code and carry on; ask (question.py) before changing a test's expected result, loosening a check or changing a rule.

Written 12-18 against master 62d0acd5f (T-6954 landed as fa40d50c8, T-6959 as daf0aa1b9). Paths are under
`trainworld/sim/src/track/` unless they start with `app/`. Read-only: nothing here was run.

## The fault (from the code)
`add_track_plan` (wasm/crossings.rs): whole pick as one priced `trial`; refused, blame through `blamed_pieces` and one
priced trial of the rest; every segment not placed by a batch goes through `try_segment_alone`, which trials it on the
untouched world (the batch trials roll themselves back). The plan's ops are then every placed segment's ops together,
and one final `trial` of them. A blamed segment that fits alone but clashes with the rest, or two alone segments that
clash with each other, make that final trial refuse: the preview shows `[-1, 0, total]` and `add_track` runs a batch
the world refuses, so the whole Add is refused though the second try had an accepted set (review
artifacts/trainworld/claude-reviews/t6954.md, item 2). The second case is the same fault, not in the review.

## Simplest model and invariant
- **Invariant (T-6959's, shared):** what the plan has accepted stays applied while the rest are tried, so every
  segment is tried on top of exactly what will be built with it, then everything kept is rolled back once. The plan's
  ops are the accepted items in acceptance order, and the final priced trial is that same sequence as one batch.
- **The plan:**
  1. The whole-pick try and the blamed retry stay as today: priced `trial` on the untouched world. The common case
     (first try accepted) is still one trial (`t4024_side_and_refusals` asserts it).
  2. If any segment is left to try alone: build each such segment's tries (side, then the other side when `side` is
     0; joined, then loose unless a ring) with `segment_ops` on the untouched world, before anything is kept, as
     master builds them. Then keep the accepted batch (one checked apply of the ops that trial accepted), and walk
     the alone segments in pick order, each try applied on top of what is kept: accepted, kept; refused, that one
     apply rolls back and the try's issue maps to the segment's reason exactly as `try_segment_alone` maps it today.
  3. Roll back everything kept, in reverse, once, before anything reads the network.
  4. If step 2 kept a segment, one priced `trial` of the plan's ops (as today when a segment was placed alone).
     Sequential and batch applies should agree, so it should accept. If it refuses: the plan falls back to the first
     accepted item alone, which a single checked apply on the untouched world accepted: the batch set with its
     existing trial (the task's stated fix), else the first segment kept in step 2, priced with one more `trial` of
     its ops (the same call `dry_apply` made, so it accepts). Every other segment takes the refused trial's first
     issue, mapped as in step 2. The worker reports if any test reaches this.
- **Shared, not a second copy:** the keep stack (inverses plus `line_broken` saved before the first keep, rolled back
  once) moves from `plan_edges`' `try_keep` closure into one small helper in world/history.rs that both planners use.
  `plan_edges` passes its new-flat-crossings check to it; Add a track passes none. Behaviour of `plan_edges` is unchanged.
- **Why nothing simpler works:**
  - The task's literal fix (final trial refused: use the second try's set) drops every alone-placed segment that did
    fit, does nothing when the first try had no blamed retry or it was refused, and leaves the alone-against-alone
    clash refusing everything. It repairs after the fact what trying on top of the accepted set never gets wrong.
  - Trying alone segments together as one batch would need blame again: back to rounds.
  - The kept stack is in the code twice already (wasm/edits.rs `dry`, `plan_edges`); this is its third user, so it
    becomes one helper instead of a third copy.
- **Track rules:** adds 0 rows, removes 0. docs/track-and-service.md "Add a track" already says "a segment that
  cannot take one is skipped and named"; this makes it true in the clash case. No doc text changes.

## Goals
No goal problem. The plan removes a whole-Add refusal and adds none. Track 4 covers drawing and Track 9 stations;
Add a track serves neither directly, and both get no new refusal. Step 4's fallback places fewer segments than were
accepted only if a batch disagrees with the same applies made one after another, and it never refuses everything when
something was accepted. Performance 1: truer (alone tries are no longer priced).

## What the player will see
On a big Add a track where one segment fits alone but clashes with the rest (or two segments clash with each other),
the preview and the click now add the track on every segment that fits and skip the clashing one, with the usual
"Added a track on {done} of {total} segments." and its reason. Before, the whole Add was refused. Where the side is
left to the game, a segment whose first side clashes with the rest may now take its other side, as it would alone.
Rare. No new player text (the done-of-total text and reasons are reused). One changelog item, area track, `--fix`:
"Add a track on a big selection no longer refuses everything when one segment clashes with the rest."

## Not asked for
- Should the preview mark the skipped segments on the map (a faint red on their pieces), so the player sees which
  part will not take a track? Out of this build either way.

## Changes
- **world/history.rs:** a small kept-stack type (inverses, `line_broken` saved before the first keep) with two
  `TrackWorld` methods: keep (`dry_apply` with mend off, then an optional check on the result; a failed check rolls
  back that one apply and is its issues) and roll back all (reverse, once, restore the saved flags; nothing when
  nothing was kept). Doc comment: the caller must roll back before reading the network or returning.
- **wasm/rebuild.rs `plan_edges`:** the `try_keep` closure and its two locals give way to the helper (the
  new-flat-crossings check passed in); its final `roll_back` becomes the helper's. Nothing else moves.
- **wasm/crossings.rs**
  - `add_track_plan`: steps 2-4 above. `batch_trial` and the accepted batch's ops stay as the first accepted item;
    `step3_placed` becomes "kept a segment in step 2". The plan's ops are assembled in acceptance order (batch set,
    then step-2 segments in pick order), not by segment index. Doc comment says the rest are tried on top of what was
    accepted. No early return between the first keep and the roll back.
  - `try_segment_alone`: split into building a segment's tries on the untouched world (`segment_ops` per side and
    join, keeping its stop rules: a `segment_ops` refusal ends that side, a ring skips the loose try) and walking them
    with the keep; the reason mapping and `why` (first refused segment in pick order) are unchanged.
- **wasm/addtrack_tests.rs:** one new test (below).

## Readers, from a search (each with its one owner)
- **`add_track_plan`** (owner crossings.rs; signature and `AddPlan` unchanged): crossings.rs:33 (`add_track`), :44
  (`preview_add_track`).
- **`add_track` / `preview_add_track`:** app/src/workers/clockEdits.ts:255, :783; checks/incremental-state-rows.mjs:255;
  bin/edit_fuzz.rs:328; tests: addtrack_tests.rs (19 calls), offset_tests.rs:792, :981, :1168, spread_tests.rs (9),
  blueprint_tests.rs:532, :570 (multi-segment picks), invariants_tests.rs:230-231, :469, :557, t4116_tests.rs:51,
  connect_tests.rs:429, edit_table_tests.rs:35, lane_preview_tests.rs:106, platpic_tests.rs:68, trackflip_tests.rs:125,
  trackpaths_tests.rs:10, tests/scenes.rs:349. Answer shapes unchanged.
- **`try_segment_alone`** (owner crossings.rs): crossings.rs:167 only.
- **`AddPlan`** (owner crossings.rs:12): :33, :44, :195.
- **`blamed_pieces`** (owner rebuild.rs:975; unchanged): crossings.rs:135, rebuild.rs:1261.
- **`dry_apply`** (owner history.rs:361): edits.rs:1271, history.rs:371 (`trial_check`), rebuild.rs:1203 (moves into
  the helper); new: the helper, reached from crossings.rs.
- **`roll_back`** (owner history.rs:535): edits.rs:1254, history.rs:324, :373, rebuild.rs:1206, :1334 (both move into
  the helper).
- **`try_keep`** (rebuild.rs:1201, closure; leaves): rebuild.rs:1254, :1296, :1323.
- **`trial`** (owner history.rs:291): crossings.rs:126, :150, :191 stay; :211 (alone tries) leaves.
- **Count scopes:** `tw.trial` read by addtrack_tests.rs:385 (`trial_stats`, asserted at :211); `tw.dry` by
  rebuild_tests.rs:535 (unchanged: the helper still calls `dry_apply` once per try).
- **Open trees:** none of the 11 open trees changes crossings.rs, rebuild.rs, history.rs or addtrack_tests.rs
  (`git diff master...tw/<tree>`, committed only, 12-18).
- **Not folded, named:** wasm/edits.rs `dry` keeps its own stack (it saves `line_broken` up front and restores other
  fields too); folding it into the helper is a later refactor, not this build.

## Deletes
- `plan_edges`' `try_keep` closure, its `kept` / `saved_flags` locals and its own `roll_back` call.
- The priced `trial` per alone try in `try_segment_alone` (its price was thrown away).
- Assembling the plan's ops by segment index.

## Edit time and derived state
- **Edit time:** first try accepted: unchanged (one trial). Alone step: master priced every alone try (two cost
  scans each, thrown away); now each is one checked apply, plus one apply of the accepted batch to keep and one
  roll back per kept item. The final trial as today; one more only in step 4's fallback. Up to 4 `segment_ops` per
  alone segment are built up front instead of lazily (local work on that segment's pieces). No whole-world scan inside
  a loop over segments, stops, pairs or lines; no cache skipped.
- **Derived state:** none kept. The stack lives inside one `add_track_plan` (or `plan_edges`) call and is rolled
  back before the final trial or the plan's tail reads the network.

## Tests (what each must show)
- **`t6962_a_clashing_segment_is_skipped`** (addtrack_tests.rs): a pick of three segments where two fit alone but
  not together and the third is clear. On master first (same session): preview `[-1, 0, 3]`. After: preview
  `[price > 0, 2, 3]`, `issue_kinds` names the skipped one's reason, `add_track` returns 0, the blueprint cost rises
  by the preview's price, the skipped segment's pieces keep their track count, and `tw.trial` counts 3 (whole pick,
  the rest, the final price) with the alone tries unpriced. Picking only the two clashing segments gives `[price, 1, 2]`.
- **Shape to try first:** a narrow Y of singles (stem and two branches from `test_util` `free` ends, as this file's
  scenes are drawn), the two branches picked with a third far piece, the side chosen so both new tracks face each
  other at the junction. Second: T-6752's "ways meet head on" shape (offset_tests.rs) split across two picked segments.
  T-6954 found plain parallel spacing raises no refusal (notes/T-6954.md: crossings check centre lines).
- **Stop rule:** if neither shape gives master's `[-1, 0, n]` in 2 tries, drop the new test, write the shape needed in
  notes/T-6962.md, and report it (T-6954's rule). Production edits still land on the reading and the existing suite.
- **Must still pass:** all of addtrack_tests.rs (`t4024_side_and_refusals` keeps `trials == 1`), the multi-segment
  Add a track picks in blueprint_tests.rs, offset_tests.rs Add a track tests, all of rebuild_tests.rs (including the
  `tw.dry` count in `one_refused_piece_does_not_leave_the_rest_ramping_at_every_node`, and
  `ramps_beyond_a_rebuilt_part`), double_tests.rs.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6962_a_clashing_segment_is_skipped -- --nocapture`
  (on master first for the `[-1, 0, 3]`, then after)
- `node trainworld/checks/gates.mjs --change fix`
- Budget row "Trip figures, sim", default suite (nothing moves routes or capacity). No WASM build or game check: no
  app code changes and the answer shapes are the same. NYC figure diff can be skipped: services are untouched.

## Production files
- trainworld/sim/src/track/world/history.rs#dry_apply#roll_back (new kept-stack type and its two methods beside them)
- trainworld/sim/src/track/wasm/crossings.rs#add_track_plan#try_segment_alone
- trainworld/sim/src/track/wasm/rebuild.rs#plan_edges
- trainworld/sim/src/track/wasm/addtrack_tests.rs#t6962_a_clashing_segment_is_skipped
- trainworld/notes/T-6962.md (master-vs-after preview, or the shape needed)
- Docs: none. Read only: wasm/edits.rs (`dry`), net/edit.rs, net/validate.rs, wasm/offset_tests.rs.

## Estimate and builder
- Similar: t6954 (`add_track_plan`'s tries, +127/-37, Neon) 38 min launch to landing; t6959 (`plan_edges`' kept
  stack, +90/-73, Neon, a mid-build review fix) 38 min.
- This one: about +70/-50 across three files, one new test whose fixture may take its two tries: **about 45 min**.
- **Builder: Gemini Neon** (sim/ only).

VERDICT: simplest
