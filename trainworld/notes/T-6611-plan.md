# T-6611 plan: widening a single keeps the track that was there

Read-only plan, 12-15, on master 20d71f182. Paths under `trainworld/sim/src/track/` unless they start with
`trainworld/`. Found by T-6519 (notes/T-6519.md, "Sorting the four isolated failures", "Before rerun 9"). Nothing was
run. **One landing, Astra, about 50 min. Local**: no field of Network, Tracks/TrackRec, LineSvc or Cycle; no save
level; no shared test helper. Rules enforced: R3, R6, R90; precedence 2 (placed rails, their joins) over 3 (room).

## What happens on master
`rebuild_pieces(.., tracks 2)` on a single (`edge_ops_strip`, `old_n == 1`): `widen` lays the new track beside the
kept one on the side `plan_edges`' `left` names, which is `roomier_left` of the first picked piece (the same `left`
that picked which track a narrowing kept). The single's end ids are cleared, so `keep_rebuild_conns` pairs both
tracks with the tracks across each joint in slot order, and the piece is laid whole (`Op::lay`), so `end_eases`
re-eases every end. An end that already meets a track it is paired with is left alone (`end_target` returns None
within `MEET_M`); an end whose pairing moved to the other track across is eased onto it. That is the 3.7 m: in the
high-speed and tram fixtures the kept single's stored 58 m ramp to one station track is replaced, because slot order
now pairs it with the other one.
**The fault is the side, not the re-ease.** The new track went on the side that took the kept track's partner. Laying
only the new track (as `old_n >= 2` does) would leave the kept end where it is but paired to a track 4 m away;
`keep_on_track` then drops that pair and the line breaks at the joint. So `Op::lay` stays; what changes is the side.

## Model and invariant
**When a widen keeps a track, every end of it stays joined to the track its rail meets across the joint, so
`end_eases` finds nothing to change: the new tracks go on the side that leaves those partners in slot order. Room
(`roomier_left`) decides only where no kept end constrains the side.** Kept tracks then keep their records byte for
byte; only the added tracks are eased (they copy their neighbour's ramps through `beside`, so they run parallel).
- A kept single's end constrains the side when the piece across has 2+ tracks and the single's drawn end meets one
  of its outer tracks: the new track goes toward that piece's other tracks. Middle track met, or nothing wider across:
  no constraint.
- **The one case no side can keep (needs her word, below):** a single that meets opposite outer tracks of the double
  track at its two ends (a diagonal single, left at one station, right at the other). A double laid beside it runs
  parallel to it, so its new track would have to cross it. There one end must be eased onto its new partner. The side
  then follows the first constraining end of the run, and the other end is eased as today.
**Why nothing simpler works.** Laying only the added tracks breaks the joint (above). Pairing by where rails meet
instead of slot order would join the new track across the kept one (a crossing inside a piece). Remembering the
narrowing's side would not cover singles drawn as singles. One side choice read from the joints is the whole change.

## The fixture is probably the diagonal case
`run_stations(2, kind, [true, true])` makes both stations one-track by arrival end (`set_station_one` with y +10 at
S0 and -10 at S1), so the single between them likely meets S0's track on one side and S1's on the other, and T-6519
found exactly one ramp on it. **Builder step 1 (read, 5 min, temporary print removed before reporting):** before the
widen, print for each kept single its two end partners (piece, key, drawn offset at the joint).
- **Same side at both ends (or one end free):** the side rule clears it; the `moves_placed_rails("T-6611", ..)`
  wrapper goes from both kinds' widen call.
- **Opposite sides (expected):** the move is the joint's need. Build the side rule anyway (the new test below is the
  common case it fixes), keep the mark, and report; the orchestrator asks Anita (Questions below). On her yes the mark
  is renamed to the new exception row and the row lands with this task or a follow-up.

## Changes
1. **net/conns.rs** new `Network::widen_side(e) -> Option<Result<bool, ()>>` for a 1-track piece: per end, the 2+
   piece across whose outer track the single's drawn end meets (within `ends::MEET_M`, signed in `e`'s frame with
   `end_pos_m`'s sign rule), giving the side its other tracks lie on; `Ok(left)` when the ends agree or one is free,
   `Err(())` when they disagree, None when neither constrains.
2. **wasm/rebuild.rs `plan_edges`**: where `tracks` asks for more tracks than a picked single has, `left` takes its
   side from the first piece of `want` (in that piece's frame, mapped through `same_way` as today) whose `widen_side`
   is `Ok`, else from `roomier_left` as today. Narrowing (`tracks == Some(1)`) keeps today's `left`.
3. No change to `edge_ops_strip`, `widen`, `keep_rebuild_conns` or `end_eases`.
4. **Docs.** track-and-service.md, "Single track as double": after "its stored way and joins are cleared" add "the new
   track goes on the side that lets the old one keep the track it meets at each end, else the side with more room,
   so the old track stays where it is". track-rules.md R90's code column adds `wasm/rebuild.rs` `plan_edges` and
   `net/conns.rs` `widen_side`.

## Readers (search of master 20d71f182)
```
left (plan_edges)    wasm/rebuild.rs:1117 (owner) 1118 (passing_cuts) 1119 1173 1179 (Want.left)
Want.left            wasm/rebuild.rs:41 (field) 496 (fewer_gone tie) 794 (single_at: narrowing) 808 (widen: new side)
roomier_left         wasm/crossings.rs:194 (owner) 137 (add_track side 0)  wasm/rebuild.rs:1117
same_way             wasm/crossings.rs:182 (owner) 142  wasm/rebuild.rs:1117
widen                wasm/rebuild.rs:806 (owner) 786 943 (one_track_ops' station relay reads the same side)
edge_ops_strip       wasm/rebuild.rs:772 (owner) 770 1059
keep_rebuild_conns   wasm/rebuild.rs:613 (owner) 1188 1240 1275          (unchanged)
end_pos_m            net/conns.rs:528 (owner, private; widen_side reuses it or its sign rule)
MEET_M               ends.rs:24 (owner)
```
Owner after: a widen's new-track side, `plan_edges` (from the kept ends' partners, then room). Add a track keeps its
own side (the player's, or room): its new track ends loose at segment ends (her 11-21), so no kept end is re-paired;
`drawn_added_track` links to the drawn ends; `loop_edges`' kept track carries on. None of these re-pair a kept end.

## Deletes
Nothing. About 40 lines in.

## What the player will see
Making a single track double again beside double track: the new track goes on the side that lets the old track keep
its connections, so the old track stays exactly where it is. Before, the new track could go on the other side and the
old track's ends jumped about 4 m. Changelog (track, fix): "Making a single track double no longer moves the track
that was there". No new or changed text.

## Not asked for
- **Question for her (if step 1 finds the diagonal case):** a single that joins the left track at one station and the
  right track at the other cannot become a double without moving one of its ends: its new track would have to cross
  it. I'd ease that one end onto the track it then joins (what happens now, about 4 m over its 58 m ramp) and write it
  down as the one exception to "a placed track stays put". The other choices are refusing the widen (breaks "anything
  you draw gets built") or leaving the new track unjoined at one station (lines can't use it).

## Edit time and derived state
`widen_side` reads the ports at the two end nodes of each picked single, once per rebuild plan; no whole-world scan
(`roomier_left`'s existing scan runs only where no end constrains). No cache skipped, no whole-save work per edit or
preview. Derived state: none.

## Tests (wasm/double_tests.rs; fixtures: `run_stations`, `route(2)` from tests/util.rs; rails: `snapshot_rails`,
`assert_rails_kept` from offset_tests)
- **New, failing today (confirm first)**: a double route of three pieces, the middle one made single
  (`rebuild_pieces([mid], [], 99.0, 0, 1)`), then double again: the kept track's rails at every 10 m to 1 mm and its
  stored records equal byte for byte; the new track on the side away from the neighbours' track it meets; I3 clean.
  If it already passes on master, say so and drop it (then only the fixture case remains).
- **high_speed_and_tram_track_go_single_and_back**: per step 1; asserts unchanged.
- **Kept as written**: every other double_tests, rebuild and t6554 test (a side change shows up only where a kept end
  meets an outer track).
- **Stop rule**: any other expectation change, or edit table failures above master's in the same run: stop and report
  the test, expected, got.

## Done commands
```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_table_tests
node trainworld/checks/gates.mjs --change fix
```
Budget: "App logic" row on sim only; no game run needed (no UI change), no benchmarks.

## Production files
```
trainworld/sim/src/track/net/conns.rs#widen_side
trainworld/sim/src/track/wasm/rebuild.rs#plan_edges
trainworld/sim/src/track/wasm/double_tests.rs#high_speed_and_tram_track_go_single_and_back#t6611_narrow_then_widen_keeps_the_old_track
trainworld/docs/track-and-service.md
trainworld/docs/track-rules.md
```

## Goals, order, estimate
- T1, T2: true for widening after this, except the diagonal single if she keeps it as an exception.
- Not the same cause as T-6610 (that is the followed station's spread solve; this is the rebuild's side choice): two
  tasks. No {after:}: touches neither `apply_spread_updates` nor `drawn_added_track`, so it runs beside T-6578,
  T-6580 and T-6610.
- About 50 worker min (step 1 5, `widen_side` 15, `plan_edges` 5, test 10, runs 15). Nearest: T-6443 84 (one rule,
  spread), T-6519 sorting passes. Builder: Astra.

VERDICT: simplest
