# T-6396 diagnosis: the quad case's last assertion (offset_tests.rs:145)

Read only, 12-13, on the t6396 tree's diff against HEAD; nothing run.

**Verdict: (a), the test picks the wrong rail.** The production change is not at fault and the sign convention is fine.

## Premise the failed run assumed
That `track_of(&a, quad)` (the first track id of the quad piece) is the outer track the new single was joined to, the
one at +6 m.

## Observation that tests it
- `track_of` is `a.w.net.piece_tracks(e).next()`, the lowest id in the piece's block. Ids come from compile.rs `layout`
  (lines 133-140): "in id order (a to b first, then across from the right)". Slots are taken right to left
  (`(0..n).rev()`), so for a quad laid a to b along +x the first id is slot 3, offset `((n-1-slot) - 1.5) * 4` = -6 m:
  the south (right) outer track.
- The join is `set_route_join(&[1500.0, 6.0 * k, ...])`, a point at y = +6 m, i.e. left of a to b: slot 0, offset +6 m
  (same sign convention as route.rs:1428 and drawn.rs `track_end_offs`, "m left looking a to b"). So the test checks the
  outer track on the far side from the join.
- [-6.0, -6.0] is that track exactly where the quad laid it, with no ease (both ends equal). A moved rail would show
  unequal ends or a value outside {+-2, +-6}. Nothing in the diff touches existing tracks: `route_end_targets` and
  `end_target_offs` only choose the new route's shift, and the quad itself was laid with both ends on open ground,
  where `mid` still gives None on both sides (or `quad` skips `route_end_targets` entirely), so its shift is 0 as on
  master. The id order does not depend on the second route either, so master would give [-6, -6] here too.
- `check(&a, q, 6.0)` passed just before line 145: the new single stores `off` 600 and runs at +6 m, on the join's side.

## What the worker should change next
- Change only the test. Best: record the quad's stored ends before the third `add_route` and assert they are identical
  after (R3, existing rails stay put), for all four tracks:
  `let before: Vec<_> = a.w.net.piece_tracks(quad).map(|t| stored_ends(&a.w.net)[t.0 as usize]).collect();`
  then the same after, `assert_eq!(after, before, ...)`. Find `quad` with `on_edge(&a, 750.0, 0.0)[1] as u32` before the
  third route (the quad piece is not split by it).
- If a single-track assertion is wanted instead, pick the joined track by its offset, not its id:
  `let t = a.w.net.piece_tracks(quad).find(|&t| a.w.net.track(t).off == 6.0).unwrap();` then
  `assert_eq!(stored_ends(&a.w.net)[t.0 as usize], [6.0, 6.0], "the quad's outer rail stays at 6 m")`.
- The first case's `track_of(&a, s1)` is fine (a single has one track).
- Then rerun `agent_cargo.py test t6396`, and the full suite per the plan's stop rule.
