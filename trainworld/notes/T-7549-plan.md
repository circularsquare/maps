# T-7549 plan: every line runs on the premade real networks

Read at master f0defde05 (T-8101 and T-8103 in, T-8102 in its tree). Paths start at `trainworld/`. Run for this plan: one small script on
master's built WASM, seconds (`artifacts/trainworld/scratch/t7549plan/cut.mjs`). No new text, no new refusal, no track rule row added, removed
or reworded. Goal S1 isn't made less true.

**In short.** Three causes remain. One is a fault in the sim, found and shown below: landing 1, Rust only, about 60 minutes. It accounts for
15 lines that have a refusal of that kind, among them six of the eight Melbourne lines still out after T-8103 (T-8102 brings back the other two). The second (tight curves) was T-8103's and can only be counted by building again. The
third is a handful of lines with no reason recorded, since the rebuild logs are older than T-8103, which now writes one. So: landing 1,
then nine builds, then plan what those name.

## What still doesn't run, by cause

A = shipped files (1,832 of 1,838 run). B = tonight's builds (T-8102's builder, sim without T-8103). C = the older rebuild list
(T-7569, 12-23, before T-8094, T-8101, T-8102 and T-8103). "Seen": read in a log. "Expected": the same refusal, not traced for that line.

| Cause | Lines | What fixes it |
|---|---|---|
| **1. A crossover's second cut lands elsewhere than planned** (`PlatformRoom` with a junction, `NodeHeading`) | B: Melbourne 96 and SHM (5); Berlin 5 and 1 at Frankfurt (Oder). C: Osaka D (4: lines 16, 17, 18, 22), Moscow 46, Madrid ML2, Saint Petersburg 48. NK in Osaka had it too and runs in T-8102's offline count. Osaka A (2) runs, but without its crossovers | **Landing 1**, sim |
| **2. A curve that was already too tight** (`RadiusTooSmall`) | B: Berlin M2 (2) and 60; Melbourne's 96 cut short to Southern Cross; Northern Victoria (2), which run with T-8103 (seen). C: Hong Kong 610, 614, 615, 761P; Toronto 506 (1 of 3), 512 (2); Osaka KH, SB; Saint Petersburg 40 (2), 52, 18 (2), 3 (2); Berlin 68 (runs in B) | T-8103, in. Count by building |
| **3a. Track that already overlaps** (`Crossing`, overlap) | C: Moscow, Leningradskiy vokzal to Zelenograd-Kryukovo, Reshetnikovo, Klin | T-8103 lets an old fault stand, probably this too. Build |
| **3b. A platform against other track** (`TrackPlatformBlock`) | C: Moscow metro 11, Osaka L (Higashi-Maizuru to Ayabe) | Unknown. Build with landing 1 |
| **3c. No way back, no reason in the log** | C: Toronto 506 (2), 510; Saint Petersburg 16, 45; Madrid C-5 (Humanes); Moscow 43 (its first two stops are 84 m apart, so T-8102's rule); Hong Kong tram Western Market to Shau Kei Wan (`PlatformCrossing`) | T-8102 (room at ends) for part; T-8103 now names the reason. Build |
| **3d. The path itself doesn't run** (`LinePath`) | C: Saint Petersburg 29 (4), 49; Osaka Kinosaki (also in A) | Unknown. Build |
| **4. The last stop is a nameless one 160 m past Orio** | A and C: Fukuoka JE. In the shipped file it runs only when cut two stops short, so this is one of two faults there | **Landing 2**, pipeline, then T-8102 |
| **5. Only the shipped file is out of date** | A: Berlin 43, 131, 132 run in tonight's Berlin | Ship the new Berlin once its own lost lines are back |
| Not told | A: Hong Kong 19 (no room at the last station) | Build |

Not lines that stop, but in the goal: Hong Kong 751, 751P and 761P go round Hang Mei Tsuen and Tin Shui Wai. Two of the three have a join facing the
wrong way (notes/T-7558-trace.md section 7): the builder's. Look at it on the new Hong Kong build, not before.

Not causes: T-7751's 75 refused offers (no line stops for them); tram 11 at Regent Street (T-8102 brings both back, seen in B).

## Cause 1, from the code

A crossover needs two cuts in a piece of track. The placer picks both places on the whole piece (`Network::split_plan_at`), checks them against
platforms, and draws the crossover between them. Then `split_at` (`wasm/draw.rs`) asks for the second cut **again, at the wished place, on the
half the first cut left**. The cut function (`cut_line`, `net/paths.rs`) may move a cut inside a curve to the curve's end when a short leg's corner
doesn't fit on the millimetre grid, and that depends on rounding. So on the whole piece and on the half it can decide differently:

- Planned inside the curve, laid at its end: the joint slides back towards the platform. `PlatformRoom`, meets a junction. At Acland Street the curve ends 36.9 m from the
  track's end and the platform needs the joint 42 m out; the log's joint is 37.9 m out. (All joints here sit 1 m further than in the script, whose track lacks the metre past the platform.) At
  Sandringham: curve end 198.05, log 199.04, needed 202.
- Planned at the curve's end, laid inside: the crossover is drawn straight on from a place the joint isn't. `NodeHeading`. This is T-8102's "real cut fell 8 m in".

Shown on master's own code with those two corners, first cut 35 or 40 m further out (every 0.25 m asked):

| Corner | Places asked | Planned inside, laid at the curve's end | Planned at the curve's end, laid inside |
|---|---|---|---|
| Acland Street | 69 | 9 | 7 |
| Sandringham (without its 0.2-degree corner, which moves the curves; the log's joint fits only that shape) | 57 | 1 | 9 |

The two crossovers of the logs themselves were not replayed (that takes the whole Melbourne build): the corners are theirs, the exact places asked are not.

Players can meet it too: every automatic crossover near a curve's end is laid by this path. It is refused, or left out without a word.

## Landing 1 (sim): a cut falls where it was picked

**Invariant: where a cut goes is decided once, on the whole piece, by `split_plan_at`. Whoever carries it out cuts exactly there.**
`cut_line` already has this for planned junctions on built track (its `planned` argument); it becomes the way every cut is carried out.

Why nothing simpler: asking for the snapped place instead of the wished one isn't enough, since the half would decide again. Taking the move to the curve's end
out of `cut_line` brings back a corner that doesn't fit (T-258). Trying the next place after the refusal is what T-8103 does, and those six Melbourne lines are still out after it.

**Places**
1. `sim/src/track/net/paths.rs`: `split_plan_in` gets an exact form for a place already picked. `stretch_plan` cuts both its ends exactly, so
   the crossover's own line and the cuts agree. In `cut_line`'s exact branch, a place within a millimetre rounding of a curve's end is
   that end: on a half the distance is off by up to 0.71 mm, and the fixed-point comparison there today can miss it.
2. `sim/src/track/world/ops.rs`: `Op::Split` is carried out exactly.
3. The makers of `Op::Split` hand over the snapped place: `wasm/draw.rs` `split_at` (from `cut_at` and `wasm/manual_crossover.rs` `cut_end`, which
   both already hold it), `wasm/edits.rs` `add_point`, `wasm/flyover.rs`, `wasm/links.rs`, `loops.rs` `loop_splits`. For the last two, each place is snapped on the
   whole piece first; they cut from the far end, so the places stay valid. `planned_splits` already gives exact places; `wasm/move_draw.rs` passes on a laid one: check it.
4. `net/move_plan.rs` `cut_moving` cuts a *planned* shape, where the place is only carried over: it keeps snapping.

**Readers** (grep `Op::Split {`, `split_plan`, `stretch_plan(`; tests left out)
- The place `s` in `Op::Split`: `world/ops.rs:971`, `net/cycle.rs:391` (`past_splits`, waypoints on the halves: now right where they were off), `wasm/draw.rs:195`
  (`PriorCut`), `wasm/move_draw.rs:241`. All others (`invariants.rs:355`, `net/move_plan.rs:434`, `net/spread.rs:313`, `world/history.rs:1365`, `world/impact.rs:241`, `wasm/route.rs:158`,
  `wasm/world_data.rs:300`) read only ids.
- `stretch_plan`: `wasm/manual_crossover.rs:391`, `wasm/move_plan.rs:209`.
- `split_plan` to look only, unchanged: `addtrack.rs:14,25,326,471`, `net/xo_room.rs:671,806,976`, `wasm/flyover.rs:608`, `wasm/route.rs:815`, `wasm/draw.rs:145,185,245`.
- Owner of the decision: `split_plan_at`.

**Deletes:** in `split_at`, the second look-up of where the first cut fell, if the prior cut carries its snapped place (it then has it). Keep it if the 0.71 mm matters there.

**What the player will see.** Automatic crossovers near a curve are laid where they used to be refused or skipped. Track already laid doesn't move. A new crossover beside a curve may sit a few metres from
where it would have today.

**Edit time:** no more cuts than today. `edit-work.mjs`, typical save, against master in the same run.
**Derived state:** none.
**Old saves:** the load repair lays crossovers by the same path, so a converted line may get one in another place. The builder runs the held-save comparison;
a line that ran and stops is a stop: report it. A line that now runs is fine.

**Test:** extend `t6145_a_crossover_split_on_a_curve_keeps_every_corner` (`sim/src/track/tests.rs`, already on row R7) with Acland Street's corner: straight 58 m, 1.35 degrees at the widest automatic
radius, 130 m, first cut 35 m beyond the second. For each place from 40 to 57 m, the second cut's node lies where `split_plan_at` put it on the whole piece. It fails on master at the places in
the table. No new test, no row changed.

**Done:** `agent_cargo.py test --full`; then the orchestrator's Melbourne build. The test is "no `PlatformRoom` with a junction and no `NodeHeading` left among the refusals", and
no line out that ran before.

**Estimate:** about 60 min (T-7411, moving a drawn cut clear: +96 -67 lines; T-8103: +159 -45). **Cloud builder**, Rust only and proven by tests; Opus if
that one is busy, since a wrong cut is quiet. Waits for nothing. T-7751's last landing is in `turns.rs`, not in these functions.

### Production files
- `trainworld/sim/src/track/net/paths.rs#split_plan_in#stretch_plan#cut_line`
- `trainworld/sim/src/track/world/ops.rs#Op::Split's arm of apply`
- `trainworld/sim/src/track/wasm/draw.rs#split_at#cut_at`
- `trainworld/sim/src/track/wasm/manual_crossover.rs#cut_end`
- `trainworld/sim/src/track/wasm/edits.rs#add_point`
- `trainworld/sim/src/track/wasm/flyover.rs`
- `trainworld/sim/src/track/wasm/links.rs`
- `trainworld/sim/src/track/loops.rs#loop_splits`
- `trainworld/sim/src/track/wasm/move_draw.rs` (check only)

Changelog: one raw item: `fixed crossovers sometimes not building next to a curve`.

## Landing 2 (pipeline): a nameless end stop beside a named one isn't a stop

**Rule:** on a train line, a first or last stop without a name within `PLACE_M` (400 m) of the named stop next to it is that station. `tidy_stops` (`pipeline/realauto.py`) already
lists a station once per line, but only compares names, so a nameless platform point passes. Trains only and ends only: nameless tram stops in the middle are often real.
- Readers: `tidy_stops` is called at `realauto.py:396` and `:414`.
- Player sees: Fukuoka's JE ends at Orio, not at a blank name 160 m on.
- Test: none. Done: the stop lists of the nine cities below before and after, from the saved OSM extracts, only ends that were nameless change; list them.
- Production files: `trainworld/pipeline/realauto.py#tidy_stops`. Estimate 20 min, **Sonnet**. After T-8102 lands (its tree has the pipeline open).
- Small: one line today. Drop it if the lists show only JE and JE runs without it.

## Then build, once, with T-8102's builder and landing 1

Which cities, in this order; each answers a question above:
1. **Melbourne** (cause 1: 96, SHM) and **Berlin** (5, 1; M2 and 60 for T-8103).
2. **Osaka** (D, KH, SB, L, Kinosaki), **Moscow** (46, 43, 11, the three from Leningradskiy vokzal), **Saint Petersburg** (15 lines, the most).
3. **Toronto** (506, 510, 512), **Hong Kong** (19, the tram, 610 to 615, 761P, and the 751 loop), **Madrid** (ML2, C-5), **Fukuoka** (JE; after landing 2).

Building any of them before landing 1 tells only whether T-8103 cured M2 and 60; not worth a run. Loading and laying Melbourne took 5 to 6 minutes in T-8103's logs; the other cities weren't timed.
A city whose build loses no line replaces its shipped file (`ship` already refuses one that does): that is what makes the 1,838 true. What the logs still name after that gets
its own plan, by the reason T-8103 writes. I expect 3b and 3d to be the ones left.

## Not asked for

Nothing.

VERDICT: simplest
