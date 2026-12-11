# T-6188 plan: a branch copies the directions of the tracks it joins (R68)

Written 12-11 against master b1f469016 by a read-only planner. Paths are under `trainworld/sim/src/track/` unless they
start with `app/` or `docs/`. Nothing here was run. **Lands as one landing with T-6189** (see "Landing" below and
notes/T-6189-plan.md); this file is the copy half.

## Which is true: 8800 or the code read
- **No separate 8800 build is needed.** `git diff 0fd3d81e master` leaves `carried_partner`, `carried_ways` and
  `wasm/bundle_ways_tests.rs` untouched (conns.rs changed only in T-6146's connector and off-track code), so 8800 and
  master decide a branch's ways the same way.
- **The code read is right: a mid-piece branch never copies.** `carried_partner` (net/conns.rs) returns None when the
  track across also connects to anything else on the drawn side (its last loop), and at a branch the track across
  always carries on to the through half. `t6080_carried_ways_continuations_splits_branches_and_single` case 2 asserts
  exactly that ("mid-piece branch takes default", "fork branch takes default").
- **Why it looks like copying to her:** a double's default is one each way, right-hand running (`default_way(2, ..)`:
  left track `left_w`, right track `right_w`), and a default quad is `left_w left_w right_w right_w`
  (`default_way(4, ..)`), so its middle pair is the same `left_w right_w`. A double off the middle of a default quad
  lays the default and it matches. It differs only on a side pair (A A, the T-6189 case), on a quad or double whose
  ways the player turned, and off an A A double.
- **Also on master, a double off a quad pairs each new track with two quad tracks** (`nearest_pairs`: nearest leaving
  and nearest arriving), so no track has one partner to copy from. T-6150 (in its tree) changes that to the single
  nearest track. **So the quad case needs T-6150 first.**
- **T-6150 opens a hole this closes:** once a side-bending double pairs one to one with an A A side pair (T-6150's
  lean pairing), the default one-each-way double has one track running head-on into its partner. T-6188 should land
  right after T-6150.

## Simplest model and invariant
- **Invariant (R68):** every unset track of a newly drawn stroke of 2+ tracks takes the stored way of the one track it
  is paired with across the stroke's first end (else its last end), whether that track ends there, carries on, or
  branches; all or nothing per piece end, as T-6080.
- **Model:** the partner is the new track's only connection across the node. Whether the track across also connects
  to something else (a through track: a turnout) does not matter. That is a deletion: `carried_partner` loses its
  reverse-uniqueness loop and the "fan-out" exception it needed. Nothing is stored or repaired later: ways are stored
  once at lay time, `!set`, as now.
- **Nothing simpler:** the copy already exists for ends; the only thing standing between it and branches is the loop
  that refuses a partner with a second connection.

## Changes
- **net/conns.rs `carried_partner`:** drop the loop that returns None when the partner connects to another end besides
  this new piece's own end; keep the unique-partner check on the new track, `run.contains(&x.edge)` and the self-loop
  check. Rewrite its doc comment to R68 (one partner across, end or branch). `track_partner_inner` (mutual 1-to-1,
  used by `track_on`, `track_partner`, crossovers) is untouched.
- **net/conns.rs `carried_ways`:** doc comment only (branches copy too).
- **wasm/bundle_ways_tests.rs `t6080_carried_ways_continuations_splits_branches_and_single`, case 2:** the
  expected result changes because her rule changed (R68, 12-11), not to make a test pass: the mid-piece branch and the
  fork off the A A double now lay `WAY_AB, WAY_AB`, unset. Rename the doc line accordingly.
- **New test** (shared with T-6189; see its plan): `t6188_t6189_branch_joins_picked_pair_and_copies_its_ways`.
  T-6188's asserts in it: for each picked window of a default quad, the double's ways equal the two picked tracks'
  ways in the branch's a-to-b sense, unset, and preview `route_slot_ways` equals laid for one window; with the quad's
  middle pair turned (`set_tracks_way` slots 1, 2 to `right_w, left_w`), a branch off the middle copies
  `right_w, left_w`.
- **docs/track-rules.md R68:** code `net/conns.rs` `carried_partner`, `carried_ways`; check the new test; drop
  "(target: T-6188)". **docs/track-and-service.md** "Stored ways and lay-time copying" paragraph: branches copy.

## Readers, from a search
| Thing | Reader (file:line) | Owner |
|---|---|---|
| `carried_partner` | net/conns.rs:1019 (`carried_ways` only) | net/conns.rs |
| `carried_ways` | world/reroute.rs:402 (`end_ops`); wasm/bundle_ways_tests.rs:529 | net/conns.rs |
| `LaidEnds::runs` (who gets copying) | ends.rs:51, :61-62; made only at wasm/draw.rs:527 (`LaidEnds::run`, a drawn stroke) | ends.rs |
| `end_ops` callers (no `runs`, so no copying) | world/load.rs:236, wasm/mend.rs:131, world/history.rs:436, world/reroute.rs:98 | world/reroute.rs |

Load, mend and undo build `LaidEnds::of` (no runs), so old saves never change ways at load.

## Deletes
```
- net/conns.rs carried_partner: the reverse-uniqueness loop (partner's other connections) and the fan-out wording
- wasm/bundle_ways_tests.rs t6080 case 2: the "mid-piece branch takes default" and "fork branch takes default" asserts (replaced)
```

## What the player will see
A double (or wider) branched off a double or quad takes the directions of the tracks it joins: off a quad's side pair
both tracks run that pair's way, off a pair the player turned it follows them, and the placing arrows on the ghost
show it before the click. Off the middle of an untouched quad nothing changes (it already matched). No new text.
Changelog (one item for the landing, T-6189's plan has it).

## Edit time and derived state
- **Edit time ok:** one connector scan per new track end, as now, minus a loop.
- **Derived state: none.** Ways are stored once on the new tracks at lay time.

## Production files
- `trainworld/sim/src/track/net/conns.rs#carried_partner#carried_ways`
- `trainworld/sim/src/track/wasm/bundle_ways_tests.rs#t6080_carried_ways_continuations_splits_branches_and_single`
- `trainworld/docs/track-rules.md`, `trainworld/docs/track-and-service.md`
- (the shared new test lives in `wasm/conns_tests.rs`, listed in T-6189's plan)

## Done command, fixture
- Done commands are T-6189's (one landing).
- Fixture: bundle_ways_tests.rs case 2's A A double (already there); the quad of conns_tests.rs
  `t3969_branch_off_aabb_quad_flies_over` (quad 0 to 6000 m, branch from `[2.0, q, 1000.0, 0, 0]`).
- Stop rule: if the new test's turned-middle-pair assert passes on master before the change, stop and report (the
  read above would be wrong).

## Estimate
About 25-35 min of the shared run (about 40 changed lines plus the test flip); alone it would be about 30 min.
Builder: Gemini Neon. Similar: T-6080's landings (launches/landings 12-11, 326+88 and 359+486 lines over three runs).

## Landing
One landing with T-6189 (same files: net/conns.rs and the same new test; T-6189 alone would lay side-pair branches
whose one track runs head-on into its partner). {after:T-6150}, and after T-6183 (it shares `draw.rs#branch_end`);
the builder rebases first, so the readers' file:line references may have moved. File it as T-6189's run closing both
ids. The Neon check (notes/T-6189-check.md) passed; none of its four fixes touch this half.

VERDICT: simplest
