# T-5543 plan: reverse right past a switch on two-way track

Read-only plan (2026-12-08). Not done on master: `her_r3_reverse_right_past_a_switch` (sim/src/track/her_cases_tests.rs:100)
is still `#[ignore = "T-5543: R3"]` and fails as recorded in notes/T-5785.md (Spur - East 8592 m against about 4600 m
expected). Its blocker T-5670 (every whole-line edit on the one router) is archived, so it can start now.

## Why it happens today

A train may turn back only where the node table (`compile.rs` ~:620-636, `NodeTracks::turns`) holds a turn move, and the
table holds them only at a station or a bare end (`station || bare`, same track only). A switch on two-way track has
none, so the router (`net/cycle.rs` ~:796) runs on to the next track end. On one-way multi-track the stub turn
(`stubturn.rs`) covers the crossover case; on two-way track `stub_at` finds no wrong-way legs and gives up, so
two-way double track with a crossover cannot turn there either.

## Simplest model and its invariant

A switch turn is two moves the node already holds plus a reversal on the track behind: a train arriving on end `a`
runs through the node onto end `h` on the other side, stops clear of the switch, and comes back from `h` onto
end `b`, on `a`'s side. Store it once, in the node table, where every other turn already lives:

**Invariant.** At a node that is neither a station nor a track end, `turns` holds `(a, b)` exactly when `a` and `b`
are on the same side, are not the same track end, and some end `h` on the other side has moves `a -> h` and
`h -> b` and runs both ways (`arrive && leave`). Such a reversal needs no stop. A one-way track behind never gives
one, so one-way track keeps R31 and the stub turn (no overlap with `stubturn.rs`).

Nothing derived is repaired after edits: the table is compiled with the node, like moves. No new state, no flag.

## The one owner

`compile.rs` node compile (the loop that fills `nt.moves` / `nt.turns`), plus one predicate beside `turn_ok`:
`Network::free_turn(p, q)` = a turn at a track end, a stub move, or a turn move at a node that is no station
(all of whose turns are switch turns). Readers ask it; nothing else decides "may reverse without a stop".

## Every reader of what changes (rg on master)

Turn table (`turns_from` / `turn_ok` / `nt.turns`):
- compile.rs:1001 `turns_from`, :1080 `turn_ok`, :1067 `turns_into` -> stations.rs:753 `first_stop_point_as` (stations only: unaffected)
- net/cycle.rs:686 `next`: `out.extend(net.turns_from(st).map(|(q, _)| (q, tc, None, true)))` (offered only when `turn_s` is Some: see below)
- net/validate.rs:348 `steps_on`: `... (self.move_ok(a, b) || self.turn_ok(a, b) || self.stub_move_ok(a, b))` (line check accepts it: wanted)
- net/validate.rs:549 `turnless`: stations only, unaffected
- net/paths.rs:858 hop search: `self.table_from(p, d, true)...filter(|_| turn)` (turns at stops only; a switch node is never a stop: unaffected)
- net/paths.rs:958 hop search: `let back = if self.turn_end(node) { arr } else { None };` (track ends only: the old hop search keeps not seeing switch turns, see "left guessed")
- perdir.rs:872 (permissive `turn_ok` check), perdir.rs:1032 `self.turns_from(last).next().is_some()` (worked-out return; t5671 deletes it)
- wasm/vias.rs:403 `&& !net.turn_ok(w[0], w[1])` (counts same-piece flips that are not turn moves; a switch turn changes pieces: unaffected)
- net/derive.rs:511 `ends_seen` (`to(&nt.turns, a)`, edit before/after compare: both sides compiled alike)

Reversals that must fall on a stop (`stop_reversals`, validate.rs:555-559):
`.filter(|&k| !self.turn_end(self.path_nodes(path[k]).0) && !self.stub_move_ok(path[k - 1], path[k]))` becomes
`.filter(|&k| !self.free_turn(path[k - 1], path[k]))`. Its readers, all unchanged: net/paths.rs:294, :305 (`match_run`),
net/validate.rs:386, :459, stops.rs:100, service/build.rs:118. Without this the line check wants a stop at the switch
and the line breaks.

Router (net/cycle.rs ~:796, `turn_s` off the stops): today `else if net.turn_end(n) && off_stop { Some(bare) }`. Add
`else if !locked && !self.c.lap.no_partway && !net.is_station(n) && <node has turns> { Some(TURN_MIN_S) }`. Always
`TURN_MIN_S`, never the free fresh tail turn (`bare` 0.0): `end_turns` (validate.rs:642) counts a fresh off-stop
reversal as a run end's turn only at a track end or a platform, so pricing a switch turn as free would make the search
and `cycle_cost` (cycle.rs:1072) / `lap_price` (cycle.rs:1102) disagree. With `TURN_MIN_S` all three charge it as a
partway reversal. `free` stays false, so no crossover candidate is laid there (as for any bare partway reversal).

Timing, drawing, capacity need no edit: service/build.rs:150-176 stands the line's turnaround at any reversal off the
stops (`bare`, `Run::ends`, d = half the train + `BARE_END_CLEAR_M`), and capacity.rs:744 holds a pooled turnaround
there from `run.ends` (`turn_places` 1), exactly as at a bare end today.

## Production files

sim/src/track/compile.rs (table + `free_turn`), net/cycle.rs (one `turn_s` branch), net/validate.rs (one line in
`stop_reversals`), her_cases_tests.rs (drop the ignore). Docs: docs/track-rules.md R27 ("... through a crossover, by
a stub move, or right past a switch onto two-way track behind it"; code column adds `compile.rs` node turns);
docs/track-and-service.md ~:1727-1730 ("at a stop or a track end ... nowhere else" gains the switch turn);
DECISIONS.md :180 gains the lies below. No wiki page states the rule (rg).

## Check (row: Trip figures, sim)

`agent_cargo.py test` (Rust suites). Un-ignore `her_r3` (claim: Spur - East under Spur - West + 3000 m; about 4600 m).
Existing stubturn_tests / wrongway_tests already pin that one-way track gets no new turn. Likely fallout: tests that
pin a two-way single line running out to a track end to turn; per DECISIONS 12-06 (T-5490) delete or re-claim them
against the rule, never loosen. No figure diff in the tree; the orchestrator's one NYC run at landing (NYC is mostly
one-way double track, so little should move). No benchmarks, no game run.

## Player text

No in-game string. One changelog item (area lines): "Trains on two-way track reverse right past a switch instead of
running on to the end of the track."

## Estimate

About 50 min of one agent (Trip figures, sim median 45 min, agent_tokens.py stats, n=134); the code is about 30
lines, the rest is test fallout and two doc rows.

## What the landing leaves guessed or patched

- Guessed: the track behind the switch is not checked to hold the train (a short two-way stub before a one-way piece
  still counts). Recorded as a lie in DECISIONS.
- Guessed: the shunt past the switch is not drawn or run; the train stands its turnaround at the switch and is drawn
  jumping there, as at a bare end.
- Not covered: the old hop search (net/paths.rs find_hop: `best_insert` station previews in wasm/lines.rs:803, part
  returns) still turns only at track ends, so a stop-insert preview can show a longer route than the router then
  takes. It ends when that search goes; not patched here because paths.rs is t5671's.
- Nothing patched: no repair after edits, no second copy of the rule.

## Beside the open trees

- t5671 (perdir.rs, world/load.rs, net/paths.rs, net/validate.rs, world/impact.rs, wasm/mend.rs, wasm/saves.rs): shares
  net/validate.rs, one line in `stop_reversals` (:555-559) against t5671's :427; non-overlapping hunks, so it can run
  beside with a plain rebase. perdir.rs:1032 is read, not edited.
- t5800 (track/capacity.rs, throat.rs, params.rs): no shared file (`TURN_MIN_S` is only read).
