# T-6488 plan: a waypoint stays on the track it was put on (goal Track 6)

**Her call 12-18 (to orchestrator 19), replacing this plan's return copy; a replan follows:** "of course a waypoint should use
the exact rtack you clicked. thats the entire point of a waypoint ... the waypoint is not supposed to affet the other direction.
the waypoint goes at a specific spot in the exact order, and only affects one run. it shouuld work just like an exact stop,
which also only goes on one run." So: no copy onto the other run (`hop_vias`' return copy goes), no partner hits, and R53's
test `a_waypoint_on_double_track_stores_a_joined_return` changes its expected result by her word.

No goal is made less true (checked below). One landing, Neon, 40-50 min. Separate from T-6485 (a different stored fact; no
shared function).

## What master does today (read 12-18; T-7007, T-6574, T-7021 and T-6517 don't touch vias)
- A waypoint is stored once: `Via { piece, key, s, hop, hop_idx, run }`. The fact is right; the fault is in reading it back.
- **Row 4 (the track):** `Network::via_hits` counts a path entry on the waypoint's track **or on its partner**, whatever way
  the entry runs. So a run going the waypoint's own way can pass it on the other track of the pair. That is T-6689's 0/2 that
  became 3/1. On ordinary double track this is harmless, because only one track of the pair runs each way. On track that runs
  both ways (passing loops, doubles set both ways) a train can skip the clicked track.
- **Why the partner was let in:** `via_slot` tries run 0 first on a paired track. A waypoint clicked on the track running
  against run 0 was stored as run 0 and passed on the partner. Old saves hold such waypoints.
- **The return copy:** `hop_vias` copies a run-0 waypoint on a paired track onto run 1's reversed hop with the same key.
  The return passes it on the partner only because `via_hits` lets it.
- **Row 8 (the hop):** `vias_now` re-reads each waypoint's hop from the stored path after every edit; `hop_vias` falls back
  to the nearest hop only when the hop's own stops are gone. That fallback is the automatic choice the precedence rule allows,
  since the player's hop no longer exists. With hits narrowed (below), a waypoint can't be read onto a hop where a train ran
  the other track the same way. **No separate change.**

## Simplest model and invariant
**Invariant: a waypoint is passed on its own track by a run going its way, and on the other track of its pair by a run going
the other way.**
- `via_hits`: an entry on the waypoint's own track hits. An entry on its partner hits only where the own track doesn't run
  that entry's direction.
- `hop_vias`: a copy it makes onto a hop running the other way from the waypoint's own names the partner's key. Those copies
  are the reversed-stops flip and the return copy found as the reversed pair or by the mirror fallback. A copy found as the
  waypoint's own pair keeps its key.
- With both: one-way pairs pass exactly as today (old saves keep running). On both-ways pairs, the waypoint's run uses the
  clicked track and the return uses the other one (the joined return, `partner_entry`'s meaning).
- **Why nothing simpler works:**
  - Own key only (the survey's fix) breaks every old waypoint clicked on the track running against run 0. Its line would
    break at its next re-route.
  - Direction-aware hits alone, with no partner key on the copy, put both runs on the clicked track of a both-ways pair. A
    passing loop could then no longer pass trains.
  - Dropping the return copy lets the return take another corridor. That breaks the premise of R53's test
    `a_waypoint_on_double_track_stores_a_joined_return`.
- **Precedence:** player act (the clicked track) over the cheapest automatic choice (any track of the pair).
- **Track rules: 0 rows added, 0 removed, 1 rewritten.** R25 becomes, 26 words: "A run passes each waypoint in order on its own
  track; the run going the other way passes it on the other track of its pair." Code column gains `hop_vias`. It states the
  return behaviour the game already has, so it adds no rule. R52 is unchanged (an unpaired one-way waypoint still changes run).

## Changes
1. **vias.rs `via_hits`:** the partner clause gets the direction condition. The own track's compiled way must lack the
   entry's direction (the bit `path_dir` names), the way `via_has_partner` reads ways. Its doc comment says the rule, not
   `partner_back`'s history.
2. **vias.rs:** one helper gives a waypoint's partner key where the partner runs the other way. `via_has_partner` becomes
   that helper answering yes or no.
3. **vias.rs `hop_vias`:** the copies onto a reversed hop take the helper's key (both branches that make copies).
4. **docs/track-rules.md R25** as above.

## Readers, from a search (owner first)
- `via_hits` (vias.rs:104): net/cycle.rs:449 (`past_vias`, the router), perdir.rs:585 (explicit return-run waypoints),
  runs.rs:140 (`serve_walk`), vias.rs:127 (`path_hits_vias_in_hop`, used by `via_slot`), vias.rs:305 (`vias_now`).
  All call it with a stored or copied target; none needs editing.
- `hop_vias` (vias.rs:163): net/cycle.rs:1302 (`cycle_vias`) only. Its output feeds routing targets and is never stored, so
  a copy's partner key never reaches the save.
- `via_has_partner` (vias.rs:79): vias.rs:193, :214 (`hop_vias`), :265 (`set_via_runs`), wasm/vias.rs:247 (`via_slot`).
- `partner_entry` (compile.rs:514) is read, not changed: it is what the return copy now names.

## Deletes
- The unconditional partner clause in `via_hits`.
- No rows; no switches or probes added.

## What the player will see
On ordinary double track nothing changes. On track that runs both ways (passing loops, or a double set both ways), a line with
a waypoint now runs on the clicked track going the waypoint's way, and on the other track of the pair coming back. Before,
either track counted, so a train could skip the clicked one. In old saves such a line moves onto the clicked track the next
time it is routed, or shows broken if it can't get there ("or the line says it can't", the task's goal).

## Not asked for
None. The return using the other track of the pair is what the game already does on ordinary double track (the joined return).
Making it exact on both-ways track is part of the fix: without it the return would also be forced onto the clicked track.

## Goals
- **Track 6:** true for waypoints once this lands.
- **Track 3, Track 4, Track 9:** untouched (no new refusal; a waypoint click is refused only where no route passes it, as now).
- **Performance 1:** untouched (constant work per path entry).

## Edit time and derived state
- **Edit time ok.** `via_hits` looks up the own track's way only for an entry on the partner: constant time. `hop_vias` does
  one partner lookup per copy. No scan, no cache skipped.
- **Derived state: none.** Copies are made fresh for each route, as now.

## Tests (wasm/vias_tests.rs; fixture `test_util::scenes::double_line()`, as `a_waypoint_on_double_track_stores_a_joined_return`)
Write the first one before the fix and show it failing on master.
- **`t6488_both_ways_pair_runs_on_the_clicked_track`:** `double_line` with both tracks set both ways through the direction
  edit, as a player does. Put the waypoint (free click, `add_line_via`) on the track run 0 does not use. Expect run 0 on that
  track and run 1 on the other track in the waypoint's piece. On master run 0 stays where it was.
- **`t6488_click_on_the_track_against_run_0`:** `double_line` as built (one way each). Put the waypoint on the track running
  against run 0. Expect the line to run, and both runs' paths to equal the line's paths before the click. That pins today's
  behaviour and old saves.
- **Unchanged and must pass:** `a_waypoint_on_double_track_stores_a_joined_return`,
  `t6040_one_way_waypoint_moves_on_reverse_or_refuses`, `t6040_route_cycle_blocks_wrong_way_via_loop`,
  `t6022_unreachable_waypoint_breaks_line`, T-6689's four-track fixture with its key asserts.
- **Stop rules:** a test whose expected keys or paths change is a stop: report it with expected and got, and your read.
  A held-saves line that changes is a stop: name the save, the line and the waypoint.

## Done command and budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (moves routes)
- `node trainworld/checks/held-saves.mjs` (load repairs route lines with waypoints; expect no change, since her saves' waypoints
  are on one-way pairs)
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "Trip figures, sim". No WASM build, no app change.

## Production files
```
trainworld/sim/src/track/vias.rs#via_hits#via_has_partner#hop_vias
trainworld/sim/src/track/wasm/vias.rs#via_slot
trainworld/sim/src/track/wasm/vias_tests.rs
trainworld/docs/track-rules.md
```
- wasm/vias.rs only if `via_has_partner`'s name changes; otherwise it stays read-only.
- **Clashes:** vias.rs is `impl Network` but not net.rs. No save.rs. T-6485 edits two helper calls in wasm/vias_tests.rs:
  text rebase only, either order. Runs beside T-6485, T-6516, T-7005 and the drawing tree.

## Estimate
T-6486 (a stored-pick reader fix, +26/-25) took 22 min Astra; T-6040's waypoint work took longer (+164/-71). This is about 20
production lines, two tests and a held-saves run: **40-50 min, Neon.**

VERDICT: simplest
