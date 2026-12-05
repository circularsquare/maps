# t5280 master regression: root cause and fix

Failing: `plats_tests::t5280_long_line_stop_tiers_and_platform_reach_match`, where `platform_reach` said Ok on a row that
`platform_stop` refuses with `NoRoomForCrossovers`.

## Root cause
`HopMemo::for_station_reach(station)` keeps a `PathTree` from the station (`StopSearches::local`), and `platform_reach`
shared it across rows. `PathTree::prev` is indexed by `Network::d_slot` (`track_id_count() + (d - EXTRA_BASE)` for
part edges). Each row's dry run sketches and unsketches (e.g. `validate_line_turnbacks_dry`). The unsketch restores the
network but leaves `track_id_count` higher: 66 -> 86 -> 106 -> 126 over the rows (seen with debug prints). Every
part edge's slot then shifts, so `PathTree::chain` stops early and returns a short, wrong path: a 4-entry 29->3 hop
where `find_hop` gives 26. That answer went into `HopMemo::hops` and changed the row's plan. A fresh `find_hop` never
differed: the network is logically the same and the `Search` pool is not involved.

## Fix
`HopMemo::next_station_row` (route_search.rs), called before each row in `platform_reach`, clears the station's trees
and the hops from the station. Hops from other stops are `PathEntry` lists, which stay valid after the unsketch, so
they are still shared across rows.

## Open
Any other `PathTree` kept across a sketch/unsketch (`for_stop_scan`) would have the same problem; this was not audited.
