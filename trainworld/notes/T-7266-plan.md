# T-7266 plan: a line's spare time is split again when a line beside it goes

Refreshed 12-27 against master (5b739c4fd) by reading; nothing was run. The long version (df798eb58, 12-24) passed its check with fixes, all
folded in here (notes/T-7266-check.md). Since then the settle moved to `world/settle.rs`; the fault and the change are the same.

**Rule:** a headway line splits its spare time between its two ends by the lines it shares track with now: evenly when it meets nobody, and
always within the room at its ends.
Exception, there today and kept: a period where the player nudged the line or moved a train keeps its times.

## True today
- `world/settle.rs#services_settle` places only the lines the edit changed. `spacing.rs#place` then looks for their neighbours in the capacity
  tables as they are after the edit, so a line that was deleted, rerouted or emptied has none and the lines it left are never looked at.
- When such a line is edited later, `seed_split` only clamps its old split to the room, and `place_pass` skips a line that meets nobody.
- What a player sees: two lines share the end T, each stands all its spare time at its own far end. Delete one, and the other still does, so
  its trains queue outside that far end, up to about 4 minutes (worked out, no player report). An edit of that line or a neighbour may mend
  it; a load doesn't.
- The edit already keeps the lines beside the changed ones from before it: `Begun::was_sharing` (history.rs, `services_begin`).

## The change (about 60 lines in, 25 out, test apart)
1. `spacing.rs`, new `beside(net, svc, lines)`: the running rail lines sharing a resource with `lines`, without them. It is the `near` and
   `others` code moved out of `place`, which takes the list as an argument instead. `place` still drops from it whatever is in `mine`, sorts
   it and removes doubles, so no caller can pass a line twice.
2. `services_settle`: the weekday list is `beside(&direct)` plus `b.was_sharing`, minus `direct`, built **before** `t.weekend` joins `direct`.
   For `place_weekend` it is then extended with `beside(&t.weekend)`. `was_sharing` can name deleted lines and buses: keep running rail only.
3. `load.rs`: `place_departures(lines, beside)` and `place_weekend(lines, nudged, beside)` pass it on. `place_weekend` also starts when only a
   line in `beside` has weekend rates of its own, and gives its inner `place_departures` those lines only. In `rebuild_service` the two calls
   for every line pass an empty list; the call for moved lines there passes `beside(&moved)`, the one in `retime_with` `beside(&w_moved)`.
4. `other_lines_on_end` takes the period and skips lines with no trains in it; `end_room` drops its own copy of that test. `seed_share` and
   `has_seed` are read per period.
5. `place_pass`: in a period where the line meets nobody, has no seed and has 1 s of spare or more, the split is 0.5 clamped to `share_range`.
   Also for a line that shares nothing at all, which today leaves early because no lattice is made for it. Its phase stays.
6. docs/track-and-service.md, "Where the spare time stands": a line that meets no other stands half at each end within their room; only lines
   with trains in that period count; the lines beside an edit are those before it and after it.

**Goes away:** the neighbour search inside `place`, the second "has trains" test, and "keeps whatever it had" for a line that meets nobody.
No new state. The readers of the split don't change, nor does the save format; old saves aren't placed again on load (a-2026-12-20-11).

## Traps
- `place_weekend` asserts in tests that every line to place is inside the settle's scope. `was_sharing` is a seed of that scope, so it holds.
- T-7653 also moves waits at line ends. They share no function, but the second to land repeats T-7653's day-511 save check.
- Left alone: a line two steps away keeps its split until it or a neighbour is edited, and so does an edit that changes the day's rows.

## Proof
- `spacing.rs#t7106_spare_stands_where_its_ends_have_room`, extended in place with its Y without Terminals (a new `#[test]` would raise the
  count of tests no rule row names, `checks/track-rules.mjs`): both lines at 600 s, line A about 3.2 km so its spare is 400-600 s (assert that first; not reached in 2 runs: stop and report).
  Both running: A's split is 1.0. B deleted: 0.5, and no end is held over 600 s. Undo: 1.0. B at 0 trains, and B rerouted: 0.5. A with its
  own weekend rate: its weekend split is 0.5 too. On master the "deleted" step gives 1.0.
- Unchanged: the rest of that test, `trains_take_even_turns_at_a_merge`, `weekend_departures_are_placed_on_the_weekend_service`,
  `t7314_settle_leaves_other_lines_alone`. `agent_cargo.py test --full`, `agent_cargo.py wasm`, then `edit-work.mjs <tree> --saves typical`
  and `--saves big`: a count above master's means stop and report.
- Player text: none. Changelog, `scheduling`, `--fix`: "Trains no longer queue outside a terminus after the line they shared the other end with
  is deleted."

## Production files
- `trainworld/sim/src/track/spacing.rs#*`
- `trainworld/sim/src/track/world/settle.rs#services_settle`
- `trainworld/sim/src/track/world/load.rs#place_departures#place_weekend#rebuild_service#retime_with`
- `trainworld/docs/track-and-service.md`

**Size:** 85 lines and one longer test, about 60 minutes. Opus: which lines are placed again is easy to get wrong without a sound.
