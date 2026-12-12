# T-6186 design 2: the new track's ramps (orchestrator 20, 12-11)

Read only, from `git diff 8bb76f65f` of tw/t6186 (uncommitted work included); lines are its `wasm/crossings.rs`.

## Premise, and whether the pinch is real
- The plan assumed the kept neighbour is a lone single whose ramps are Smooth `taper_lens(1, d)` with the same end
  deltas d the new track gets, so the two ramps are equal and the gap is monotone (plan "What stays put").
- True for her shapes A and B (picks side by side, d_new = d_kept). False in two shapes a player can draw:
  - P already has 2+ tracks (allowed, crossings.rs:422). A double from quad slots 0,1 to quad slots 1,2 has Linear 40 m
    ramps (`Shape::of`, lateral.rs:47; lateral.rs:93); a Smooth 80 m single beside it, slot 2 to 3, comes to ~2.6 m.
  - Picks not side by side: D0 to Q0, then D1 to Q3. New d = [2, -2], a full-length S (lateral.rs:96) beside the kept
    80 m ramps: ~2.2 m at s = 80 m.
- `matched_ease` (crossings.rs:558-600) rebuilds a ramp from the neighbour's lengths with its own length rule, and
  returns None for windowed, several or overlapping records (568, 570, 589); the caller then falls to the old refusal
  or flat crossing (490). That breaks the goal and R70.

## Call: (b), one rule
- Ramp records of one track add up (lateral.rs:203). **The new track's ramps are its neighbour's records copied under
  the new key, plus one `taper_lens(1, r, p_len)` record (`Shape::Smooth`) for the remainder r**: at each of P's ends,
  r[w] = `ease_d[w]` minus the neighbour's own ramp there (`track_laid_at(P, adj_key, end)` minus
  `track_own(P, adj_key)`, read before the edit). No remainder record when r is [0, 0].
- Why: the copy is the neighbour's rail moved a pitch, whatever its shape, lengths, windows or count. Only r differs; a
  record's two ramps never sum past 1 (`ease_value`), so the gap stays between the smaller end gap and a pitch.
  Side-by-side picks give r = 0, so A and B get the plan's result. Worked: third track [0, 0]; D1-Q2 [0, -4]; D1-Q3 [0, -8].
  No fallback: every stroke past the plan's gates builds. No track-rules row changes.
- Her a-60 answer ("i think not easing makes sense", on an ack saying a single between two tracks runs straight from
  one to the other): it weighs against the plan's fixed Smooth ramp, not against copying. The copy follows however the
  kept single was laid, and the remainder goes through `taper_lens(1)`, the one owner of how a single eases. **The
  plan does not do what that ack told her**: the kept single still eases to the middle over 80 m. Making a single run
  straight is a change to `taper_lens(1)` and the single's laying, not to T-6186; under this rule T-6186 then needs no
  change. Orchestrator: file that as its own task, or correct the ack with her.

## Resume note for the worker
- crossings.rs: delete `matched_ease` and the `None => return None` after it. New ramps: every `TrackEase` of `adj_key`
  in `d.tracks.eases()` copied with `key = new_key`; then r per end as above; if r is not 0, push
  `TrackEase::from_m(new_key, r, [0.0, p_len], taper_lens(1, r, p_len), Shape::Smooth)`. Drop imports left unused.
- Keep `t6186_ramped_singles_and_third_track_never_pinch` unchanged (all three cases should pass); reword its doc
  comment to the rule. A case that fails: stop and ask; don't change the test or the rule.
- notes/T-6186.md item 5 still names the removed `has_parallel_single`: correct it.
- Run `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then `node trainworld/checks/gates.mjs --change fix`.
- Add no rule, fallback or special case beyond this note.
