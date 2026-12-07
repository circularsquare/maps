# Brief: keep-rails-r2 (T-5544, run 2)

You are `keep-rails-r2`, an Opus worker on T-5544, in tree `.tw-trees/t5544-keep-rails-stationary` (the previous
worker's tree; its work is uncommitted there). Read trainworld/CLAUDE.md, `docs/track-rules.md`, `notes/T-5544.md`, and
the previous report (`venv\Scripts\python.exe trainworld/tools/reports.py show r-655a0eef --full` from the maps root).
The invariant stays: apart from spreading a station, Move and deleting, an edit never moves a rail that exists before
and after it.

## Decided (orchestrator, 12-06, from the track-rules precedence: existing rails stay put, then the cheapest automatic
## choice that joins cleanly)

- **Station loop on single track ending where double track starts**: the kept single stays where it is; the loop's new
  track goes on the side that lines up with the double's other track, so the joint merges. Where neither side lines up,
  the side rule from `Want::left` applies.
- **A platform across a joint whose rails don't line up is refused** (same as any unjoinable joint), with the existing
  refusal message.

## What's left

1. `fewer_gone` 4->2 keeps slots 0 and 2 on every piece, which on a reversed piece are the opposite physical rails:
   apply the same physical-side rule you'd use for 1->N (`Want::left`), not a new branch. Let
   `r3_track_count_edits_keep_placed_rails` run through 4->2 and 4->3.
2. The station loop meeting double track, per the decision above; the two T-5418 tests
   (`t5418_station_loop_meets_double`, `a_joint_that_cannot_be_merged_says_so` "single | double" at 900) then assert the
   decided behaviour. If a test pins the old centred layout, update it to the rule; don't add a special case to keep it.
3. Changelog item (area track, `--note "fixes unreleased T-5544"` only if it fixes unreleased behaviour), the wiki/docs
   check for "re-centres", and one game screenshot of a 1->2 and 2->1 change on a small new game showing rails in place
   (`artifacts/trainworld/review/t5544-rails.png`).

`wasm/rebuild.rs` is at exactly 2,000 lines: any addition there needs an equal cut in the same file.

## Checks and stop rule

Budget row: Trip figures, sim (Rust tests + the real-save invariant check `t5531_real_saves_hold_invariants`); no
benchmarks. Done: `agent_cargo.py test` all green, `line-limit.mjs`, `branch-delta.mjs --change fix`. At most 3 full test
runs (filter while iterating). If 4->2 or the loop rule needs a change outside the files the previous run touched, or a
fix turns into stacking a special case, stop and report the shape. Report 10-30 lines leading with the invariant.
