# T-6718: widened stubs keep their turn-backs (design, d6718)

Written 12-16, read only, against master 14e124884 and tree t6718 (report r-5ce49574). Paths under
`trainworld/sim/src/track/`. Nothing built or run.

## What happens in the failing test
`double_tests.rs` `built_single_track_rebuilds_as_double_for_its_full_price`: pieces 0 and 3 (stubs to the track ends),
1 and 2 (the stations' loops, one-way tracks by default) and 4 (the single between). Before widening, each end
station turns its trains by an arrival-flavour stub turn: X is single 4's end, which fans onto both loop tracks; the
train runs into the loop, turns at the platform, runs back wrong-way to X. Widening 0, 3 and 4 now keeps the old
track two-way with both its fan joins (T-6718's rule) and lays a new one-way track that is loose at both ends (the
loop tracks' ends are taken, so `store_joins` finds no free rail). The trains could make exactly the same moves on
exactly the same rails. But recognition reads the piece:
- `stub_part` (stubturn.rs:109) skips piece 4 because it has 2 tracks, so the stub turn is gone;
- `on_loop` (loops.rs:83, 94) now sees a double beyond each loop, and `loop_joint` (:210-211) joins loop and widened
  stub into one long run, so the stations stop being loops, `passing_loop_end` fails, and `stub_links` (:100) clears.
The only turn left is the old track's buffer stop, about 0.9 km past each station: 3 entries become 7.

## 1. Invariant
Loop and stub-turn recognition read the tracks a line can use (each track with a pair at one of its ends at least),
never a piece's track count or slot 0; so a track added loose changes nothing until it is joined.

On every network without such a track (every save and master today) the answers are the same: a track loose at both
ends beside a used one is something only T-6718's widening makes. A piece whose tracks are all loose (a lone piece)
counts all its tracks, as now.

## 2. Functions that change, and their readers (grep on 14e124884)
Owner, new: `Network::line_slots(e, built) -> SmallVec<usize>` beside `built_tracks` (compile.rs:358): the slots of
`e` with a pair at either end (`linked_ends`, conns.rs:1281; an `Auto` end with a neighbour counts as paired), built
tracks only when `built`; all slots when none qualify. One owner; nothing stored, so nothing to repair after edits.

Call sites that switch from `edge_tracks` / `built_tracks` / slot 0 to it:
```
stubturn.rs:109  stub_part        edge_tracks != 1        -> line_slots(s).len() != 1; pass that slot down
stubturn.rs:85   stub_links       linked_ends(.., 0)      -> the slot; :90 edge_way(s) -> that slot's way
stubturn.rs:195  stub_at          recs()[0].key           -> the slot's key
stubturn.rs:186, 295, 323  stub_walk/stub_at count reads  -> line-slot counts (the W side, same reading)
stubturn.rs:377, 382  stubs_use_single  edge_tracks == 1  -> entry's track is its piece's lone line slot
pair_walk.rs:11  (reader of stub_links, linked_ends(c, 0)) -> the slot
loops.rs:80, 83, 124  on_loop     tracks / double         -> line-slot counts
loops.rs:133     passing_loop_end tracks != 2             -> line-slot count
loops.rs:210-211 loop_joint       equal counts            -> equal line-slot counts
```
Readers of what these decide (no change; they read the stub table or `on_loop`'s answer):
- stub table: net/cycle.rs:743 (`stub_steps` in `search`), :929 (`stubs_use_single`); net/validate.rs:464, 472;
  compile.rs:432, 968, 1210, 1309; wasm/order_table.rs:86, 185; net/stations.rs:866 (`stub_turns_into`);
  platgoal.rs:64 (`stub_arrivals`); throat.rs:46 (`stub_leg_d`); every `entry_track` reader (derived.rs:413, 441,
  paths.rs:283, 402, propose.rs:113, 167, stations.rs:848-877, runs.rs:78, service/build.rs:146, shunt.rs:274,
  wasm/polylines.rs, platforms.rs, saves.rs:99).
- `on_loop` / `loop_run`: net/stations.rs:802, net/store.rs:758 (a loop station priced and kept as one track), :767,
  passing.rs:40, loops.rs:552, wasm/stations.rs:1603, wasm/kept.rs:239, 244.
Left alone: `is_crossover_single` (crossovers are their own one-track pieces); `turnless` (validate.rs:662), which asks
where a crossover could go, so a piece's real count is right there (and T-6705 rewrites it).

## 3. Where it goes, and order against T-6705
In T-6718, before it lands. T-6718 is what makes the loose track beside a used one; landing it without this changes
routes, which breaks its own rule. Landing this first alone would be dead code on master (no network has the case),
with no test able to show it. Resume t6718 with this note.

T-6705 (design round 3) touches cycle.rs `search`, order_table.rs `search`, validate.rs (`turnless`, `end_turns_on`,
new `turn_near`, `far_reversal`), shunt.rs, compile.rs `shunt_ok`, runs.rs, perdir.rs, service/build.rs. None of
stubturn.rs, loops.rs or pair_walk.rs. Its stub turns pass its gate (they turn at a stop). So no shared function:
T-6718 first (it is building; T-6705 still waits on her probe), T-6705 rebases over it untouched. T-6705 would not
fix this either: the 0.9 km buffer-stop turn falls outside 450 m, so the line would get a crossover or break.

## 4. Track rules
No row added, changed or removed. Precedence rule 2 (existing rails and routes stay put), R13 (joins survive track
additions) and the T-6718 call already say it; this is their only sane reading. Code columns: R27 adds `stubturn.rs`
`stub_part`, `stub_links`, `stubs_use_single` and `compile.rs` `line_slots`.

## 5. What the player sees
With the fix: widening a single track between passing-loop stations leaves every line turning where it did, on the
same track, with the same single-track waits on the old two-way track (until it is set one-way or the new track is
joined, T-6491). Station prices and upkeep stay those of a loop station.
If T-6718 landed with the test pinned to 3: lines at every such station would run on past the platform to the buffer
stop and back (about 1.8 km extra per end per round trip here), so longer round trips, more running cost, fewer
trips per train, two new shared single-track sections on the stubs, and the stations no longer counted as loops
(`store.rs:758`), so their upkeep jumps to a two-track station's. All from adding a track nobody can reach yet.

## 6. Estimate
About 35 min of t6718 (Astra), resumed: about +35/-15 lines, 10 call sites, one helper; then the failing test once,
`agent_cargo.py test --full` and held saves (already due). Similar: T-6583 (+87/-27) 40 min Astra; T-6141's
stubturn change 24 + 9 min. No new test: the failing one is the check, as the 15:00 call wrote it (shared margins
equal before and after, re-lay gives NothingToConstruct).
Stop rule: if the new track turns out joined at a loop end (a pair at X), the piece really is a double there and the
turn-back change is caused by what was added: stop and ask, don't widen the helper.

VERDICT: simplest. One reading (tracks with a pair) replaces the piece count in the two recognisers; nothing stored.
