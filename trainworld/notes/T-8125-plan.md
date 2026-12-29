# T-8125: the route estimate lets a train reverse only where it could

**Replaced on 12-28 by `T-8125-plan-2.md`.** This rule was built, counted and taken out (`T-8125.md`).

**Counted 12-28 (T-8143, big save, tree of T-8115), two more scenes for this plan's measured cases:** a waypoint on a way round of six new pieces, line 227: 573 and 610 G with the pieces blueprint, 400 and 434 G with them built; line 35: 752 and 510 G blueprint, 664 and 661 G built (74 to 131 s each). Built or not, it stays far over what an edit may cost, so the wholly blueprint half of T-8142 is this task's. Script: artifacts/trainworld/scratch/t8142c/wait3.mjs, modes `bypass` and `built`; measure both again after the change.

Written 2026-12-28 by the track lead, read in T-8115's tree (1e79b1ab0); nothing run. The check's fixes (`T-8125-check.md`) are in. One landing, Claude Opus, about 75 min, the measuring included. **Start when T-8115 and T-7805 are on master.** Paths are under `trainworld/sim/src/track/`.

## What is slow

After T-8115, on the big save: pointing a waypoint at track 5.7 km off line 227 (piece 5248) takes 348.9 G, about 80 s; adding a waypoint a row off its place takes 48-114 G (lines 227 and 35).

- For 227 on 5248, 218 places need 236 searches of about 28,000 states each. The trip that wins costs over 600 s more than the least estimate (the first two limits, 60 and 600 s over it, find nothing). So every place's estimate stays under the best trip, and none is skipped.
- For the row clicks, what is left is mostly the crossover search, up to 305,000 states each.

## Cause, read

`SideTable` (`net/aims.rs`) works out the least time left, over nodes and the side a train arrives by. In its `time`, a train may leave **every** node by the side it came in on, for the price of one change of ends (nothing at all on a hop beside a line's end).

The search (`Pass::search`, `Pass::next`) reverses a train only at its hop's own stop, at a track end (`turn_end`), by a shunt past a switch (`shunts_from`), and, on a hop that a run's end lends its turnaround to, at a platform (`turn_point`). A new crossover's turn needs one of the same places.

So a trip that must go past the waypoint and come back is thought to turn right at it, when the next real place can be kilometres on.

**[guess]** that this is most of the 600 s. The other thing the estimate ignores is which track of a piece joins which at a junction. The first check below tells them apart.

## The rule

**The estimate reverses a train only at a node where some train could reverse.** It stays never more than the real time.

## The change

All in `net/aims.rs`, about 45 lines:

1. One function, `may_reverse(net, n, lent, shunt_m)`: `turn_end(n)`, or a node where some entry has a shunt (`shunts_from`) lies within `shunt_m` of `n` along the track, taken either way, `n` itself included; or, where `lent`, some entry into `n` is a `turn_point`.
   Why within `shunt_m`: a shunting train passes waypoints on every leg it runs in on (`Pass::search`, `past_vias` over `shunt_path`), and turns partway along the last. The estimate counts such a waypoint at the nodes of its piece, which can be past the switch. So a plain joint within one shunt's length of a switch counts, and so do the ends of the waypoint's own piece. The walk goes by metres alone, with no limit on legs (a shunt has at most 16), so it only errs towards "may".
   Ask `turn_end` first: listing a node's entries allocates and sorts. `Pass::into_node` lists them; move its body to the network and keep `Pass::into_node` as one line that calls it, so its callers in `cut_off.rs` and `cycle.rs` stay as they are.
2. `SideTable::time`: a step that leaves node `m` by the side it arrives on is pushed only where `may_reverse(m)`. `lent` is `lends[k] != 0` for the hop, not `end_turns`: that is also true on every open line's first hop, where a train may not turn at a platform it passes. So two hops with `turn` 0 can differ in it: put it in `TableKey`, with `shunt_m`.
   `shunt_m` is the search's own (`Network::shunt_m` over the trip's runs). A floor asked with fewer stops (`order_floor`) gets the same or a longer one, which is the safe side.
3. The answer for a node (with its `lent` and `shunt_m`) is kept in `HopBounds` with the tables and dropped with them. It is asked only when a reversal is about to be pushed.

The turn at a hop's own stop stays where it is, in `build_aims`' seeds. `leaving` and `nodes_on` don't change.

**Before coding, list every way `Pass::search` can turn a train round** (`Leaves::Back`, `Leaves::Beyond`, `into_cands`, stub steps, planned junctions) with the node it does it at, and check each against `may_reverse`. One left out makes the estimate too high, and the search then misses trips. A shunt is one step to its way back into the switch, arriving from the other side, so the turn stands at the switch's node, or further in for a waypoint on its legs (point 1). The check made this list with file and line (its point 6, eight ways): start from it. A lent turn is covered: `can_lend` needs the hop's `lends` to be set.

## One answer can move

T-8115's `near_limit` is twice this same estimate. A higher estimate lets a longer existing trip count as near, so for some lines with a waypoint the existing way is taken where T-8115 lays a crossover. That moves toward what the game does today and never past it. The rule itself, twice the least possible time, doesn't change. The report lists every counted line whose answer changes, with both trip times.

## What the player will see

Pointing a waypoint far from the line, and adding one out of order, answers sooner on big networks. Nothing else, apart from the case above.

**Not asked for:** nothing. **Strings, track rules, goals:** none. **Stops and waypoints:** one estimate serves both, so stops get it too. **Derived state:** `may_reverse`'s answers, inside `HopBounds`, dropped with it.
**Edit time:** every route search and floor uses these tables. They get fewer states (most nodes no longer lead back) and one question a node. Which wins is counted, not assumed.

## Production files

- trainworld/sim/src/track/net/aims.rs#*
- trainworld/sim/src/track/net/cycle.rs#into_node
- trainworld/sim/src/track/wasm/vias_tests.rs
- trainworld/changelog/next.json

## Order of work

1. **Count on master first** (T-7805's builder may have it already, at the end of that plan or its note): for 227 on 5248 and for row 48, the states settled in the hop with the waypoint against all others, and for the winning place its estimate against its real time.
2. Make the change, then print the same figures again.
3. **If the winner's estimate rises by less than half of the gap to its real time, stop and report** both figures: then the tracks at the junctions matter more, and this needs another design.

## Done and tests

- The suite already asserts that the estimate never passes a real step (`rest_here` in `Pass::search`) and that floors never pass a trip (`price_vias`), and `Bound::Check` compares with and without limits. All must hold with no expected result changed. `agent_cargo.py test --full`.
- Against master in the same run, with a counter taken out before the landing: 227 on 5248 at most a fifteenth of master's work; the four slow row clicks (227 rows 48 and 49, 35 rows 78 and 79) at most half in total. Same line in all, but for "One answer can move".
- One new scene in the waypoint tests: a waypoint on the second piece of a shunt, with one-way track going away behind it. The line takes it with limits on and off (`Bound::Check`).
- The own-way hovers of lines 35, 227, 89 and 226 (8.0, 2.9, 4.8 and 5.6 G on 12-25, before T-8115): no more than 10% over master's in the same run. Build the tree's WASM first (`agent_cargo.py wasm`).
  Copy `artifacts/trainworld/scratch/t7777/hover2.mjs` into your own scratch folder and change its `T`, which names a tree that is gone, to your tree. It takes the build folder, so it can run master's build and yours.
- `edit-work.mjs <tree> --saves typical`, then `--saves big`: no step does more work than the tool allows.
- Changelog, one item, area performance, only if the limits are met.

**Stop and tell the track lead** if an expected result changes (the scene in `t7727_a_waypoint_takes_a_place_it_can_build` compares a trip with `near_limit`), if a line changes in a way "One answer can move" doesn't explain, or if a stop's hover or click does more work. If the limits are missed but every counted case is faster and nothing changes, land it and report what is left.

VERDICT: simplest
