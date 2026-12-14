# T-6472 plan: hover, quote and build agree on a station's spread

Written against master 0622a995d, from finding 7 of notes/code-health-2026-12-13-track.md. Read only, nothing was run.
Paths are under `trainworld/sim/src/track/`. One landing.

**Goal:** the station ghost, the Construct quote and what gets built agree on a station's spread. NYC figures stay identical.

## Model and invariants
1. **Every newly worked-out spread comes from `spread_groups(who, ask)`.** `who` is the stop nodes and platforms that
   spread together. `ask` holds only what a caller chooses. The ghost uses the same grouping loop.
2. **A group of stations with held sides is priced once, by `held_group`.** The quote and the hover price both read it.

`SpreadAsk`, with a default: `node` (named in a refusal), `planned` (held sides as Construct will leave them),
`built_only` (ignore blueprint stations), `allowed` (the tracks it may touch, or any), and `room`, one enum in place of
`check_others`, `skip_clear` and `clamp_room`:
- `Others(skip)`: clear of other stations' spreads except `skip`. The default, with none skipped.
- `Own`: clear of other track, ignoring other stations' spreads.
- `Squeeze`: shorten to fit, never refuse.

**Why not store it.** The laid spread is stored already (`Station::spread`), and `station_spread` reads that. Ghosts and
held sides are questions about a spread not laid yet. **Why not simpler.** Two patches, a subtraction in `spread_split`
and a check in the ghost's loop, would leave two grouping loops and two held prices to disagree again.

## What callers choose today
Facts now passed as arguments: `plen` is twice the first platform's half length, `cluster` is the `spread_node`s of
`nodes`, and `seamed` is an output. "Record" is the tracks the stored spread covers.

| Caller | Who | planned | built_only | allowed | room |
|---|---|---|---|---|---|
| `compute_station_spread_full` | station and side-by-side partners | caller's | no | any | others |
| `compute_station_spread_excluding` | same | no | no | any | others but `hit_others` |
| `compute_station_spread_in` | same, within the record | no | no | caller's record | others |
| `init_legacy_spreads` | same | no | no | any | own |
| `refresh_stored_spread_s_with` | the stored group | caller's | no | its record | others |
| `spread_of_with_nodes` (refused ghost) | new platforms and partners | no | no | any | others |
| `spread_of_members` (price) | given members | yes | caller's | any | own |
| `stored_subset_pushes` (price) | given subset | no | yes | its record | squeeze |
| `edge_add_price`, all built / mixed | partners / built ones, one platform widened | yes | no / yes | any | others / own |

## The two bugs (found by reading, not reproduced)
**A. The ghost can count a push twice.** `spread_groups_raw` starts a group only from a platform whose middle lies on its
piece, and marks every piece the group's tracks run on along. `spread_shifts_with_nodes` does neither. When the station
beside has a platform running across a joint, the far piece starts a second group, the hovered tracks come back twice, and
`station_pick_with` adds them.
**Fixed by the entry point:** both loops become one, and the ghost only reads the sideways shifts from it.

**B. The quote can count a neighbour twice.** `spread_split` prices a held station by its whole planned group, partners
included, while the partners still count their own. `edge_add_price` subtracts what built partners already paid.
**Fixed beside the entry point, by one price.** `held_group(n, widen)` starts from the stored group's members, adds the
partners held sides bring in, and gives:
- `laid`: what its built stations' stored spreads cost now.
- `held`: the built stations fitted with their held sides, never below `laid` (taking a spread away refunds nothing, T-4829).
- `full`: the same with its switched-on blueprint stations, never below `held`.

Who carries what, so the rows add up to `full`:
- Each built station keeps its laid price, as now.
- The first built station with held sides also carries `held` minus `laid`.
- The first switched-on blueprint station carries `full` minus `held`, the other blueprint ones nothing.
- A group with no held sides is priced from the store exactly as now. So is a switched-off station.

The second line fixes two held stations side by side, which today each price the whole group. The third fixes a partner
still in the blueprint, which today is counted alone and again in the group.

**Should the quote share a function with the hover price and the charge?** With the hover, yes: `edge_add_price` is
`held_group` with one platform widened, minus what its built stations are quoted now. The charge stays what it is, the
built value after Construct minus before, read from the stored spreads, because it measures what was really laid. All three
price tracks with `pushes_price`, so no third copy subtracts anything, and the test holds them equal. With a blueprint
partner the hover is the price of constructing that edge alone; the quote is for everything.

## Order of work
1. **Two failing tests, about 10 minutes**, in wasm/spread_tests.rs. If one doesn't fail on master in two runs, stop and
   report the shape tried and what it gave.
   - **A:** two doubles 12 m between centres (`t4941_side_by_side_...` part 2), the second drawn in two pieces
     (`island_across_joint`). A Side station there has a platform crossing the joint. Hover a Side station on the first
     double with `preview_station_pick`, 30 m along so it doesn't join. Show that each row's offset equals the track's drawn
     offset once the station is placed.
   - **B:** `quad`, with P a built Side station on one pair and Q a built Single on the other pair's outer track, facing out,
     30 m along. Check first that Q has no spread and isn't in P's stored group. Add Q's inner edge. Show that hover price,
     quote and charge are equal (`picture_rows`, `paid`). Once fixed, add two cases where quote equals charge: P still in
     the blueprint, and P and Q both with held sides.
2. The entry point, which fixes A. 3. `held_group`, which fixes B.

## Changes
- **net/spread.rs**
  - `spread_groups_raw` becomes `spread_groups(who, ask)`, returning pushes and seamed stations. One grouping loop gives each
    group's `lane_shifts`; `spread_groups` and `spread_shifts_with_nodes` read it. `spread_group` takes `who` and `ask`.
  - The "outermost moved track runs into the track outside" test, copied in both, becomes one helper.
  - `_with`, `_excluding` and `_in` become `compute_station_spread(n, ask)`. `compute_station_spread_full` stays as its short form.
  - `refresh_stored_spread_s(n, planned)` replaces the pair; its `skip_clear` is empty at every call.
  - `spread_of_with_nodes` drops `n`, and shares its platform and partner lookup with `spread_shifts_with_nodes`.
  - Add `held_group`. `spread_split`'s three held branches and `edge_add_price` read it.
- **world/ops.rs `apply_spread_updates`**: `process_full` and `process_s_only` become one closure that takes the fit to run.
- **wasm/across.rs `pick_pushes`**: drops the `u32::MAX`.
- **docs**: ui-map.md's ghost line names `pick_shifts`; track-and-service.md "Held until Construct" says a group is priced once.

## Deletes
`spread_of` (no caller), `compute_station_spread_with`, `_excluding`, `_in`, `refresh_stored_spread_s_with`,
`spread_of_members`, the ghost's grouping loop, both fits inside `edge_add_price`, one closure in `apply_spread_updates`.
About 140 lines out, 110 in, before tests. spread.rs is at 1,979 of 2,000 lines, so it must end no longer than it started.

## Readers on master, from a search
```
compute_station_spread_full       net/spread.rs:517  passing.rs:262  wasm/move_plan.rs:626  world/ops.rs:407 417 1222
  tests, unchanged                wasm/mend_tests.rs:852  wasm/platform_cover_tests.rs:62 121 132 133  wasm/spread_tests.rs:1640 1773
compute_station_spread_excluding  world/ops.rs:275
compute_station_spread_in         world/ops.rs:311 350      test wasm/spread_tests.rs:3964
compute_station_spread_with       net/spread.rs:523 529 546 1541
refresh_stored_spread_s           world/ops.rs:295          test wasm/spread_tests.rs:1694
refresh_stored_spread_s_with      net/spread.rs:552  world/ops.rs:459
spread_of_with_nodes              net/spread.rs:885  wasm/across.rs:101
spread_shifts_with_nodes          wasm/across.rs:112
spread_of_members                 net/spread.rs:1691 1699
stored_subset_pushes              net/spread.rs:1677 1686 1695 1702 1709
spread_groups_raw / spread_group  net/spread.rs:563 628 896 948 965 1783 1788 / 998
lane_shifts                       net/spread.rs:852 917 1038
process_full / process_s_only     world/ops.rs:300 318 / 339 354 357 372
spread_split                      net/spread.rs:1758 1777  net/store.rs:759 772  world/history.rs:304 889 983 1013 1063
spread_price                      net/costs.rs:65 156  net/store.rs:717
edge_add_price                    wasm/platpic.rs:573
```
Owners: `spread_groups` for pushes, `held_group` for held prices. history.rs reads only the built half of `spread_split`,
which doesn't change. `station_spread` and `station_spread_as` keep name, result and callers.

## Overlap with running work
- **T-6467 can run beside it:** no shared function or file. Its answer for unusual track may move, so run each figure diff alone.
- **T-6460, T-6454 and T-6463:** none of their open trees changes these three Rust files.

## What the player will see
- The station ghost sits where the platforms will be built, also beside a station whose platform crosses a joint. Today it
  can be 1 m too far aside on doubles with an 8 m gap, 3 m on an old quad. Changelog (track, fix): "fixed the station
  preview showing platforms too far out next to some stations"
- The Construct price no longer counts a neighbouring station's moved tracks twice. Changelog (track, fix): "fixed
  Construct showing too high a price for a new platform side next to another station"
- With two held stations side by side, the first one's row carries the group's price.

**Not asked for:** nothing. No new in-game text.

## Edit time and derived state
- **Edit time:** held stations already run a fit at each pricing. New: one partner search for each blueprint station with
  platform sides. No whole-world scan. `wasm/kept.rs` reprices every such station on any edit, so no price goes stale.
- **Derived state: none new.**

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `node trainworld/checks/gates.mjs --change fix`
- Beyond the two new tests, only the two call lines above change in tests. If an old expected value would change, stop and report.
- At landing the orchestrator runs the NYC figure diff: identical figures.

## Production files
Plus wasm/spread_tests.rs.
```
trainworld/sim/src/track/net/spread.rs#SpreadAsk#Room#held_group#compute_station_spread_full#compute_station_spread_excluding#compute_station_spread_in#compute_station_spread_with#refresh_stored_spread_s#refresh_stored_spread_s_with#spread_of#spread_of_with_nodes#spread_shifts_with_nodes#spread_of_members#stored_subset_pushes#spread_groups_raw#spread_group#init_legacy_spreads#spread_split#edge_add_price
trainworld/sim/src/track/world/ops.rs#apply_spread_updates
trainworld/sim/src/track/wasm/across.rs#pick_pushes
trainworld/docs/ui-map.md
trainworld/docs/track-and-service.md
```

## Estimate
About 80 minutes, Gemini Neon: tests 10, entry point and A 35, B 25, full tests and gates 10. The review's finding 1 (176
lines added, 184 removed) took 46 from launch to landing. If A isn't passing by minute 55, land steps 1 and 2 without B's
test, and make B its own task with this plan.

VERDICT: simplest
