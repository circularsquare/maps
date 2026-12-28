# T-8125: the route estimate lets a train reverse only where it could

Written 2026-12-28 by the track lead, read in T-8115's tree (1e79b1ab0); nothing run. One landing, Claude Opus, about 75 min, the measuring included. **Start when T-8115 and T-7805 are on master.** Paths are under `trainworld/sim/src/track/`.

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

All in `net/aims.rs`, about 35 lines:

1. One function, `may_reverse(net, n, lent)`: `turn_end(n)`, or some entry into `n` has a shunt (`shunts_from`), or, where `lent`, some entry into `n` is a `turn_point`. `Pass::into_node` lists the entries; make it the network's, so there is one copy.
2. `SideTable::time`: a step that leaves node `m` by the side it arrives on is pushed only where `may_reverse(m)`. `lent` is a hop whose `turn` is 0 (`end_turns`): keep it as a field of its own, since two hops may differ in it alone, and put it in `TableKey`.
3. The answer for a node is kept in `HopBounds` with the tables and dropped with them. It is asked only when a reversal is about to be pushed.

The turn at a hop's own stop stays where it is, in `build_aims`' seeds. `leaving` and `nodes_on` don't change.

**Before coding, list every way `Pass::search` can turn a train round** (`Leaves::Back`, `Leaves::Beyond`, `into_cands`, stub steps, planned junctions) with the node it does it at, and check each against `may_reverse`. One left out makes the estimate too high, and the search then misses trips. A lent turn is covered: `can_lend` needs the hop's `lends` to be set, and `end_turns` is true for every such hop.

## One answer can move

T-8115's `near_limit` is twice this same estimate. A higher estimate lets a longer existing trip count as near, so for some lines with a waypoint the existing way is taken where T-8115 lays a crossover. That moves toward what the game does today and never past it. The rule itself, twice the least possible time, doesn't change. The report lists every counted line whose answer changes, with both trip times.

## What the player will see

Pointing a waypoint far from the line, and adding one out of order, answers sooner on big networks. Nothing else, apart from the case above.

**Not asked for:** nothing. **Strings, track rules, goals:** none. **Stops and waypoints:** one estimate serves both, so stops get it too. **Derived state:** `may_reverse`'s answers, inside `HopBounds`, dropped with it.
**Edit time:** every route search and floor uses these tables. They get fewer states (most nodes no longer lead back) and one question a node. Which wins is counted, not assumed.

## Production files

- trainworld/sim/src/track/net/aims.rs#*
- trainworld/sim/src/track/net/cycle.rs#into_node
- trainworld/changelog/next.json

## Order of work

1. **Count on master first** (T-7805's builder may have it already, at the end of that plan or its note): for 227 on 5248 and for row 48, the states settled in the hop with the waypoint against all others, and for the winning place its estimate against its real time.
2. Make the change, then print the same figures again.
3. **If the winner's estimate rises by less than half of the gap to its real time, stop and report** both figures: then the tracks at the junctions matter more, and this needs another design.

## Done and tests

- The suite already asserts that the estimate never passes a real step (`rest_here` in `Pass::search`) and that floors never pass a trip (`price_vias`), and `Bound::Check` compares with and without limits. All must hold with no expected result changed. `agent_cargo.py test --full`.
- Against master in the same run, with a counter taken out before the landing: 227 on 5248 at most a fifteenth of master's work; the four slow row clicks (227 rows 48 and 49, 35 rows 78 and 79) at most half in total. Same line in all, but for "One answer can move".
- The four own-way hovers of `t7777/hover2.mjs`: no more than 10% over master's.
- `edit-work.mjs <tree> --saves typical`, then `--saves big`: no step does more work than the tool allows.
- Changelog, one item, area performance, only if the limits are met.

**Stop and tell the track lead** if an expected result changes (the scene in `t7727_a_waypoint_takes_a_place_it_can_build` compares a trip with `near_limit`), if a line changes in a way "One answer can move" doesn't explain, or if a stop's hover or click does more work. If the limits are missed but every counted case is faster and nothing changes, land it and report what is left.

VERDICT: simplest
