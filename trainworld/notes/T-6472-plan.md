# T-6472 plan: a station's spread is asked for one way

Written against master bac5c0014, from finding 7 of notes/code-health-2026-12-13-track.md. Read only, nothing was run.
Paths are under `trainworld/sim/src/track/`. One landing.

## Is it worth doing
Only as a short tidy-up. The gain is about 50 fewer lines, no change for players and no faster edits.
- For it: `net/spread.rs` is at 1,979 lines and the landing gate stops at 2,000, so the next spread task (T-6234) has no
  room. Two 18-line copies in `world/ops.rs` differ in one call. Several settings have the same value at every call.
- Two likely bugs turned up while comparing callers (below, A and B). They are worth more than the tidy-up. They edit the
  same functions, so run them before or after it, not beside it.

## Model and invariant
**Invariant: every newly worked-out spread comes from `spread_groups(who, ask)`. `ask` holds only what a caller chooses;
anything that follows from the station's platforms is read inside.**

- `who`: the stop nodes and platforms that spread together, the pair `gather_members` and `expand_cluster` already give.
- `SpreadAsk`, with a default:
  - `planned`: read held platform sides as Construct will leave them.
  - `built_only`: ignore stations still in the blueprint.
  - `allowed`: the tracks it may touch (`Covered`), or any.
  - `room`, one enum in place of `check_others`, `skip_clear` and `clamp_room`, which can contradict each other today:
    - `Others(skip)`: clear of other stations' spreads except `skip`. The default, with none skipped.
    - `Own`: clear of other track, ignoring other stations' spreads.
    - `Squeeze`: shorten to fit, never refuse.

**Why not store it.** It is stored already (`Station::spread`, T-5170), and `station_spread` reads that. These functions
are what fills the store, prices a change or draws a ghost before there is anything to store.

**Why not simpler.** Deleting only the unused settings leaves the three bools in a row. One function for all would not
fit: callers ask four different questions (a new fit, a refit of the stored one, a ghost, a price).

## What the finding got wrong
- `station_spread` works nothing out: it reads the store. `station_spread_as` does too unless sides are held.
- `spread_shifts_with_nodes` never reaches `spread_groups_raw`. It has its own copy of the grouping loop (bug A).
- T-6447 already landed half of it: the gathering block is one `gather_members`. The `with_len` build is still copied.
- `spread_of` has no caller at all.

## The 12 arguments of `spread_groups_raw`
Facts, read in one place after this:
- `plen`: always twice the first platform's half length. Every caller works that out, and it is unused when there are no platforms.
- `cluster`: always the `spread_node`s of `nodes`. Only read when other stations are checked.
- `seamed`: an output. Return it, sorted and deduplicated there.

Choices, as callers set them today. "Record" is the list of tracks the stored spread covers.

| Caller | Who | planned | built_only | allowed | room |
|---|---|---|---|---|---|
| `compute_station_spread_full` | station and its side-by-side partners | caller's | no | any | others |
| `compute_station_spread_excluding` | same | no | no | any | others but `hit_others` |
| `compute_station_spread_in` | same, within the record | no | no | caller's record | others |
| `init_legacy_spreads` | same | no | no | any | own |
| `refresh_stored_spread_s_with` | the stored group | caller's | no | its record | others |
| `spread_of_with_nodes` (ghost) | new platforms and partners | no | no | any | others |
| `spread_of_members` (price) | given members | always yes | caller's | any | own |
| `stored_subset_pushes` (price) | given subset | no | always yes | its record | squeeze |
| `edge_add_price`, all built | partners, one platform widened | yes | no | any | others |
| `edge_add_price`, mixed | built members, one widened | yes | yes | any | own |

`n` only names the station in a refusal. Keep it in `ask` as `node`: a new fit names the edited station, a refit names the
group's owner, and the price and ghost callers drop the refusal.

## Where two callers disagree about one station
All found by reading, none reproduced. **This landing keeps every one of them as it is.**

**A. The station ghost can count a push twice. Likely a bug a player could see.**
- Who: `spread_shifts_with_nodes` (hover on an accepted spot) against `spread_groups_raw` (the placed station).
- Why: the second starts a group only from a platform whose middle lies on its piece (its "on-piece" test). The first has
  no such test. If the station beside has a platform running across a joint, the far piece starts a second group, which
  returns the hovered tracks again, and `station_pick_with` adds the two.
- Player sees: hovering beside such a station, the ghost sits about twice as far aside as the platforms land. That is 3 m
  too far on an old quad, 1 m on doubles with an 8 m gap.
- Fix: the same on-piece test, about 2 lines and a test. Separate task, about 15 min.

**B. The Construct price can count a neighbour's spread again. Likely a bug a player could see.**
- Who: `spread_split` (the quote) against `edge_add_price` (the price on hover) and what Construct charges.
- Setup: two doubles side by side. Built station P has Side platforms and its own stored spread. Built station Q beside it
  has one platform facing outward, so it has no spread and is not in P's group. The player adds Q's inner edge.
- Why: the held fit now takes in P as a partner, and `spread_split(Q)` prices the whole group, while P still counts its own.
  `edge_add_price` subtracts what the group's built stations already paid. `spread_split` does not.
- Player sees: the quote in the Build tab is higher than the hover price and than the charge, by P's whole spread price.
- Fix: `spread_split` subtracts it the same way. Separate task, about 25 min, with a test that quote, hover and charge agree.

**C and D, rare, no task unless someone reports them.**
- C: held sides are checked against a neighbour's curve at its present length. Construct skips that neighbour
  (`hit_others`), then shortens its curve, so an added platform edge could be refused where Construct would have fitted it.
- D: the move preview (`planned_spreads`) fits a passed neighbour from scratch, where Construct only refits its curve. It
  could show the neighbour spreading against track drawn beside it since, which Construct won't lay.

## Changes
- **net/spread.rs**
  - Add `SpreadAsk` and `Room`. `spread_groups_raw` becomes `spread_groups(who, ask)`, returning the pushes and the seamed
    stations. `spread_group` takes `who` and `ask` in place of seven arguments. `room_out` keeps its signature.
  - `compute_station_spread_with`, `_excluding` and `_in` become one `compute_station_spread(n, ask)`.
  - `compute_station_spread_full(n, planned)` stays as its short form: 6 callers and 8 test lines use it.
  - `refresh_stored_spread_s(n, planned)` replaces the pair; its `skip_clear` is empty at every call.
  - `spread_of_with_nodes` drops `n` (always `u32::MAX`). It and `spread_shifts_with_nodes` share one helper that gives
    platforms their length and finds partners.
  - `spread_of_members` drops `planned`, `stored_subset_pushes` drops `built_only`. `edge_add_price` builds its two asks.
  - The "outermost moved track runs into the track outside" test, copied in `spread_group` and `spread_shifts_with_nodes`,
    becomes one helper.
- **world/ops.rs `apply_spread_updates`**: `process_full` and `process_s_only` become one closure that takes the fit to run.
  The two record-limited calls use `compute_station_spread`.
- **wasm/across.rs `pick_pushes`**: drops the `u32::MAX`.
- **docs/ui-map.md**: the station ghost line names `pick_pushes` and `spread_of`; name `pick_shifts` alone.

## Deletes
- `spread_of`, `compute_station_spread_with`, `compute_station_spread_excluding`, `compute_station_spread_in`,
  `refresh_stored_spread_s_with`.
- The `plen`, `cluster` and `seamed` lines in six callers, and both `too_many_arguments` allowances on the group functions.
- One of the two closures in `apply_spread_updates`.
- About 100 lines out, 50 in.

## Readers on master, from a search
```
compute_station_spread_full       net/spread.rs:517  passing.rs:262  wasm/move_plan.rs:626  world/ops.rs:407 417 1222
  tests, unchanged                wasm/mend_tests.rs:852  wasm/platform_cover_tests.rs:62 121 132 133  wasm/spread_tests.rs:1640 1773
compute_station_spread_excluding  world/ops.rs:275
compute_station_spread_in         world/ops.rs:311 350      test wasm/spread_tests.rs:3964
compute_station_spread_with       net/spread.rs:523 529 546 1541
refresh_stored_spread_s           world/ops.rs:295          test wasm/spread_tests.rs:1694
refresh_stored_spread_s_with      net/spread.rs:552  world/ops.rs:459
spread_of                         none
spread_of_with_nodes              net/spread.rs:885  wasm/across.rs:101
spread_shifts_with_nodes          wasm/across.rs:112
spread_of_members                 net/spread.rs:1691 1699
stored_subset_pushes              net/spread.rs:1677 1686 1695 1702 1709
spread_groups_raw                 net/spread.rs:563 628 896 948 965 1783 1788
spread_group                      net/spread.rs:998
process_full / process_s_only     world/ops.rs:300 318 / 339 354 357 372
```
Owner after the change: `net/spread.rs` `spread_groups`. `station_spread` and `station_spread_as` keep name, result and
all their callers, so those are not listed. Two test lines change, both in wasm/spread_tests.rs.

## Overlap with running work
- **T-6467: can run beside it.** No shared function and no shared file. Its plan lists `net/spread.rs` and `spread/way.rs`
  only as readers of `is_crossover_single`, whose name and calls stay. Keeping `compute_station_spread_full` keeps this
  task out of mend_tests.rs, which T-6467 edits. T-6467 may change that answer on unusual track, so run each landing's
  figure diff on its own.
- **T-6460** (wasm line edits, and a block added in world/history.rs), **T-6454** (gap_pass, timing, service, and
  world/load.rs away from its `apply_spread_updates` call), **T-6463** (demand, and shared code moved out of track): I checked
  which files each open tree changes. None changes the three Rust files here.

## What the player will see
Nothing. **Not asked for:** nothing. A and B are fixes for the orchestrator to file.

## Edit time and derived state
- **Edit time:** the same scans and the same number of fits. `spread_all` is still read only when other stations are checked.
- **Derived state: none new.** The stored spread and who writes it stay as they are.

## Tests and done command
- No new test: results must not move, and wasm/spread_tests.rs already exercises these paths. I found no test for the
  mixed `edge_add_price` row, so copy that branch's settings from the table exactly.
- The existing tests must pass with only the two call lines changed. If any expected value would need to change, stop and report.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `node trainworld/checks/gates.mjs --change refactor`
- At landing the orchestrator runs the figure diff on the real NYC save: identical figures.

## Production files
Plus wasm/spread_tests.rs (two lines).
```
trainworld/sim/src/track/net/spread.rs#SpreadAsk#Room#compute_station_spread_full#compute_station_spread_excluding#compute_station_spread_in#compute_station_spread_with#refresh_stored_spread_s#refresh_stored_spread_s_with#spread_of#spread_of_with_nodes#spread_shifts_with_nodes#spread_of_members#stored_subset_pushes#spread_groups_raw#spread_group#init_legacy_spreads#spread_split#edge_add_price
trainworld/sim/src/track/world/ops.rs#apply_spread_updates
trainworld/sim/src/track/wasm/across.rs#pick_pushes
trainworld/docs/ui-map.md
```

## Estimate
About 30 minutes, Gemini Neon. From launch to landing, the same review's finding 3 (130 lines added, 191 removed) took 23
minutes and finding 1 (176 added, 184 removed) took 46. This is smaller than both, in three Rust files.

VERDICT: simplest
