# T-7266 plan: a line's waiting split follows the lines beside it

**From the check (passed with fixes, T-7266-check.md); these win over the steps below:**
- `services_settle` builds the weekday neighbors before `t.weekend` joins `direct`, then adds the neighbors of `t.weekend` for `place_weekend`
  only. Otherwise a weekend-only edit would place weekday departures.
- `place_weekend` calls `place_departures` itself (load.rs:866): it gets the weekend neighbors too, only those with weekend rates of their own.
- Build the tree's WASM (`agent_cargo.py wasm`) before `edit-work.mjs`.

From reading master at df798eb58 on 12-24. Nothing was run; figures marked (worked out) are arithmetic from the code.

## What the fault is

The task's "passing split" is `Network::line_split`: the share of a headway line's spare time (what its round trip leaves over to fill whole headways) that its trains stand at the last stop. The rest is stood at the first stop. It has nothing to do with passing stations.

It is real on master:
- `services_settle` (world/history.rs:1752) places only the lines the edit changed directly. `spacing::place` (spacing.rs:143) then finds their neighbours in the capacity tables after the edit. A line deleted, rerouted away or back in blueprint has no users there any more, so the line it left is never looked at.
- When that line is edited later, its split is only clamped to the room at its ends (`seed_split`, spacing.rs:259). `place_pass` skips a line that meets nobody (spacing.rs:338 and 381), so a lopsided split that fits stays for good.
- `seed_share` counts a partner with no trains in that period as sharing the end, so a partner set to 0 trains still pushes all the spare to the other end.

## What a player sees

- **Trains waiting outside a terminus.** Two lines fork from T, neither end has a Terminal, both run on headways. T has one turning place for both, so each line stands all its spare at its own far end (split 1.0). Delete one: the other still does. At a 10 minute headway with 7 minutes spare, a train holds the far platform 3 + 7 + 1 = 11 minutes, so every train waits about 1 minute short of the crossover (`terminalBays.ts`), up to 4 minutes at worst (worked out). Split evenly it would hold each end 7.5 minutes and nobody waits.
- **How often:** only lines set by headway, only after a neighbour goes, and only where the spare is over the headway minus 4 minutes at a one-place end. That is about 4 in 10 such lines at 10 minutes if spare is spread evenly (worked out). No player has reported it. How many lines in real saves are set by headway was not counted.
- **Not visible:** train counts, headways, passenger waits (taken from the headway) and ride times do not read the split. Trips read it only through each stop's first and last train times (`span.rs` 313). The task's own case (a line every 4 hours linking runs) only changes whether the train standing at an end is drawn there or leaves service: a stand over 1 hour is not linked (`HANDOVER_MAX_S`). Nobody would notice that.
- **Does it mend itself?** The queue mends at the next edit of that line, of a station it stops at, or of a line beside it. It does not mend on an edit elsewhere or on a load (`LSP1` is saved and `phases_placed` keeps it).

Worth fixing, but small: P3 is fairer than P2, and it can wait for a quiet slot.

## Rule
A headway line splits its spare time by the lines it shares track with now: evenly when it meets nobody, always within the room at its ends. Exceptions: a period the player nudged or moved a train in keeps its times (existing, keep).

Every edit works the split out again for the lines it changed and the lines beside them, before or after the edit.

## Why this model
- **Working it out on every read** is not simpler: the split is chosen together with the departure times against every line met, and those keep their old value unless another is 10% better, so that lines do not jump at each edit. It has to be kept.
- **So one owner, one set of lines.** `spacing::place` stays the only place that decides it. The missing part is who it is called for. The edit already keeps `Begun::was_sharing`, the lines beside the changed ones before the edit, for the settle. The placing should use the same list, with no new state and no case per kind of edit.

## Other values that depend on neighbours

- Rates (`line_tph`): right already, the settle's scope includes `was_sharing`.
- Whole-gap waits (`line_end_k`): right already, through `was_end_k`.
- In-step pacing (`line_pace`): worked out at every settle.
- Departure phase (`line_phase`): kept on purpose ("an edit elsewhere moves no one"). On a line alone it only shifts the whole pattern, so an old one is harmless.
- Weekend split (`line_split_rest`): same fault, and one more: `place_weekend` does nothing when none of the edited lines has weekend rates of its own, even if a neighbour has. Fixed here.
- Left as is: a line two steps away, whose neighbour's rate moved in the settle, keeps its split until it or a neighbour is edited. Placing every line a settle moves would cost edit time on a busy trunk, for a change of at most one turning place.
- Left as is: an edit that also changes how the day is split into rows (`reslot`) returns before the placing.

## Change
1. **world/load.rs, new `beside(&self, lines) -> Vec<u32>`:** the running rail lines sharing a resource with `lines`, without them. This is the `near`/`others` code moved out of `spacing::place`.
2. **world/history.rs `services_settle`:** after `direct` is complete (weekend lines included), `beside(&direct)` plus `b.was_sharing`, minus `direct`, sorted once. Pass it to `place_departures` and `place_weekend`. `was_sharing` can name deleted lines and buses: drop lines that are not running rail before reading their spare time.
3. **`place_departures(lines, beside)` and `place_weekend(lines, nudged, beside)`** pass it on to `spacing::place(net, svc, lines, beside, phase, split)`. `place_weekend` runs when any line in `lines` or `beside` has weekend rates of its own. The calls in load.rs at 350 and 356 place every line and pass an empty list; 358 and 659 pass `beside(&moved)`.
4. **spacing.rs `other_lines_on_end`** takes the slot and skips lines with no trains in it; `end_room` drops its own copy of that test. `seed_share` and `has_seed` are then read per slot.
5. **spacing.rs `place_pass`:** in a slot where the line meets nobody, has no seed and has at least 1 s of spare, the split becomes 0.5 clamped to `share_range`. This must also cover a line with no shared resource at all, which today leaves at line 338 because no lattice is made for it. Its phase stays.
6. **docs/track-and-service.md "Where the spare time stands":** add "a line that meets no other stands half at each end, within their room", "counting only lines with trains in that period", and that the lines beside an edit are those before or after it.

## Every reader of the split (none changes)

`Service::lattice` (reverse departure offsets), `timing.rs` 226 (memo key), 549 and 840 (stand at an end), `spacing.rs`, `boarding.rs` 745 and `span.rs` 313 (keys, the second through the lattice), `LineTables::line_moved` and `history.rs` 95, 1181, 1228 (undo), `wasm/mend.rs` 42, saves in `early.rs` 432 and 1178 and `mid.rs` 114. A line whose split moves is already retimed and undone through `line_moved` and the timing key, as neighbours moved by `place` are today. Save format unchanged. Old saves are not re-placed on load (the call made for a-2026-12-20-11 stands).

## What goes away
The neighbour search inside `spacing::place`, the second "has trains in this slot" test in `end_room`, and the "keeps whatever it had" case for a line that meets nobody.

## Edit time
No whole-save scan and nothing kept in step: `was_sharing` is already built on every edit. Most edits leave the same neighbours, so the work is the same as now. Deleting or rerouting a trunk line adds one split pass over the lines it shared with, the same pass that adding it back runs today. A neighbour with its own weekend rates can now start the weekend placing where it was skipped. Check: 1 `node trainworld/checks/edit-work.mjs <tree>`. If any edit's count is above master's in that run, stop and report it.

## Production files
- trainworld/sim/src/track/spacing.rs
- trainworld/sim/src/track/world/load.rs
- trainworld/sim/src/track/world/history.rs
- trainworld/docs/track-and-service.md

Shared with t7617: only docs/track-and-service.md (different section). t7552 and t7561: none. T-7586 and T-7587 also plan edits to that doc. Unlanded t7505 changes world/history.rs and t6366 world/load.rs.

## Tests
One Rust test in spacing.rs, `t7266_split_follows_the_lines_beside_it`, copying the Y of `t7106_spare_stands_where_its_ends_have_room` without Terminals. Both lines at 600 s, line A about 3.2 km long so its spare is between 400 and 600 s. Assert that spare first; if 2 runs do not reach it, stop and report the shape you need.
- Both lines running: A's split is 1.0 (same on master).
- B deleted: A's split is 0.5, and turnaround + its share of the spare + 60 s is at most 600 s at both ends. Master: 1.0, over 600 s at the far end.
- Undo: 1.0 again. Then the same 0.5 after B is set to 0 trains, and after B is rerouted onto its own track.
- With A on its own weekend rate and B not: A's weekend split is 0.5 after B is deleted.
Existing tests keep their expected values: `trains_take_even_turns_at_a_merge`, `t7106_...`, `weekend_departures_are_placed_on_the_weekend_service`, `t7314_settle_leaves_other_lines_alone`. Run `agent_cargo.py test --full`.

## What moves in player figures

Nothing in fares, costs or train counts. Trips on the affected line can move slightly, because its first and last reverse trains move; not measured. Reverse departures of a headway line move by up to half its spare time when its last neighbour goes, and once at the next edit of a line left alone earlier. Changelog, scheduling, `--fix`: "Trains no longer queue outside a terminus after the line they shared the other end with is deleted." No in-game text.
