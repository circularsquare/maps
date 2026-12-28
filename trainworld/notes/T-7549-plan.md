# T-7549 plan: every line runs on the premade real networks

Read at master f0defde05 (T-8101 and T-8103 in, T-8102 in its tree). Paths start at `trainworld/`. Run for this plan: one small script on
master's built WASM and one of plane geometry, seconds (`artifacts/trainworld/scratch/t7549plan/`: `cut.mjs`, `rad.mjs`, `hold2.py`). No new text, no new refusal, no track rule row added, removed
or reworded. Goal S1 isn't made less true.

**In short.** Three causes remain. One is a fault in the sim, found and shown below: landing 1, one Rust function, 45-60 minutes. It accounts for
15 lines that have a refusal of that kind, among them six of the eight Melbourne lines still out after T-8103 (T-8102 brings back the other two). The second (tight curves) was T-8103's and can only be counted by building again. The
third is a handful of lines with no reason recorded, since the rebuild logs are older than T-8103, which now writes one. So: landing 1,
then nine builds, then plan what those name.

## What still doesn't run, by cause

A = shipped files (1,832 of 1,838 run). B = tonight's builds (T-8102's builder, sim without T-8103). C = the older rebuild list
(T-7569, 12-23, before T-8094, T-8101, T-8102 and T-8103). "Seen": read in a log. "Expected": the same refusal, not traced for that line.

| Cause | Lines | What fixes it |
|---|---|---|
| **1. A crossover's second cut lands elsewhere than planned** (`PlatformRoom` with a junction, `NodeHeading`) | B: Melbourne 96 and SHM (5); Berlin 5 and 1 at Frankfurt (Oder). C: Osaka D (4: lines 16, 17, 18, 22), Moscow 46, Madrid ML2, Saint Petersburg 48. NK in Osaka had it too and runs in T-8102's offline count. Osaka A (2) runs, but without its crossovers | **Landing 1**, sim |
| **2. A curve too tight, or just at the smallest radius** (`RadiusTooSmall`) | B: Berlin M2 (2) and 60; Melbourne's 96 cut short to Southern Cross; Northern Victoria (2), which run with T-8103 (seen). C: Hong Kong 610, 614, 615, 761P; Toronto 506 (1 of 3), 512 (2); Osaka KH, SB; Saint Petersburg 40 (2), 52, 18 (2), 3 (2); Berlin 68 (runs in B) | T-8103, in, where the curve was too tight before. Where it is *at* the smallest radius, landing 1. Count by building |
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

**The same line of code, a second fault: a curve at the smallest radius can't be cut.** Each half gets the radius that fits its rounded corner, up to 1% under the curve's. At
the smallest radius any shortfall is `RadiusTooSmall`, already at the first cut. On master's WASM: a 25 m curve of 60 degrees, 99 places, 59 refused; of 90 degrees, 62 of 99
(`rad.mjs`, same folder). So exact cuts alone, this plan's first version, would have left some lines refused for the radius.

## Landing 1 (sim): a cut never changes a curve

**Rule: both halves of a cut curve keep its radius, and a cut stays where it was asked, unless that is within 2 m of the curve's end (then it goes to the end, as now).**

One place changes: `cut_line` in `sim/src/track/net/paths.rs`. Today each half's new corner goes to the nearest millimetre point and the radius gives way. Turned round, the radius
stays and the corner gives way: among the millimetre points within a few mm of the true corner, take the one that keeps the rail nearest its place and
still has room for the whole radius. Then nothing is left to decide by rounding, so the rule that sends a cut to the curve's end under 99% goes. The whole piece and the half
then agree by themselves: what is left is a distance of 2 m to the same curve's end.

**Why this replaces "every cut falls exactly where it was picked"** (this plan's first version, the one Neon checked): it fixes both faults in one function. Exact cuts would touch
`Op::Split`, its six makers and the tests that split at a loose place, and leave the radius fault. Tried in a script (`hold2.py`, same folder; plane geometry written after `cut_line`, not the game's code), 1,500 random
cuts for each of 10 curves from 18 m to 5 km, then two cuts in one curve for 5 of them:

| | Master's rule | The new one |
|---|---|---|
| Radius under the curve's | 47 to 71% of cuts, by up to 1% | none |
| Sent to the curve's end by rounding | up to 315 of 1,500 (Acland Street's curve) | none |
| Rail moved, at most | 0.9 mm | 1.1 mm; 1.6 mm after two cuts |
| Angle between the halves at the joint (refused over 3 mrad) | 1.3 mrad | 0.9 mrad |

**What holds for the radius, in detail**
- A half stores the curve's radius at its own middle's map scale (row R7, unchanged), to the *nearest* millimetre. Rounding down, as now, makes 24.99998 m into 24.999, which is refused. The scale changes a 25 m
  curve by under 0.1 mm, so nearest gives 25.000. The corner must have room for the radius as stored.
- No allowance is added in `check_edge` or `tight_track`.
- A place under 2 m from a curve's end comes only from a planned junction on reshaped track. If no corner has room there (up to 30% on wide curves, almost none on tight ones), what fits is taken, as now.
- A curve that is *already* too tight stays too tight in both halves, and T-8103 still refuses a cut inside it and tries the next place. Not changed here.

**One gap, accepted:** the second cut's place is off by up to 0.71 mm, so a place asked within a millimetre of the 2 m line can still go two ways. The placer doesn't aim at that line; if it happens the crossover is
refused and the next place tried, as today.

**The checks' points on the first version**
- `laid_ops`, `cut_end`, `cut_at`, the makers of `Op::Split` and the tests that split at a loose place (`answer_tests.rs`): right for exact cuts, not needed now. `Op::Split` still snaps by itself, so
  `laid_ops` keeps working as it does, and `answer_tests.rs` compares cuts that all go through `cut_line`.
- The radius case: right, and wider than the check says (the first cut too). It is the rule now.

**Readers of `cut_line`:** `net/paths.rs` `split_plan_in` (every `split_plan`, `split_plan_at`, `Op::Split`), `stretch_plan`; `net/move_plan.rs` `cut_moving`. All want the same rule. `cut_spot` and `spot_on_piece` step past
the 2 m snap, which stays. Owner: `cut_line`.

**Deletes:** in `cut_line`, the 99% test with its second call of `cut_line`, and the comment that explains it.

**What the player will see.** Automatic crossovers near a curve, and in a curve of the smallest radius, are laid where they used to be refused or skipped. The same for a branch or a point on such a curve. Track already
laid doesn't move, but where a curve is cut its rail may shift by up to 1.6 mm (0.9 today): GOALS Track 1, "A placed track stays exactly where it is", is as true as now, and the game's own check allows 10 mm (`RAIL_KEPT_M`).

**Edit time:** a few dozen points tried per half of a curve cut, no network scan. **Derived state:** none.
**Old saves:** the load repair cuts by the same function, so a converted line may get its crossover in another place. A line that ran and now stops is a stop: report it.

**Tests, all in Rust, no save and no network build.** Extend `t6145_a_crossover_split_on_a_curve_keeps_every_corner` (`sim/src/track/tests.rs`, on row R7) with three pieces, corners from the script:
1. Acland Street: 58 m straight, 1.35 degrees at the widest automatic radius (1,796 m), 130 m, then straight on. Second cut every 0.25 m from 40 to 57 m from the end, first cut 35 m beyond it. The second joint lies where
   `split_plan_at` puts it on the whole piece (within 2 mm). Master: 16 of 69 don't.
2. Sandringham: corners at 80, 171 (3.9 degrees one way) and 225 m (4.1 the other) from the end, first cut 40 m beyond, every 0.25 m from 200 to 214 m. Same check. Master: 10 of 57 don't. The script leaves out the
   log's 0.2 degree corner at 240 m, without which the log's joint can't be matched.
3. A 25 m curve of 60 degrees between 60 m straights, cut at every 0.25 m that is over 2 m from its ends: both halves have 25.000 m and `check_edge` finds nothing. Master refuses 59 of 99 such cuts.
Then piece 3 once more in the game's Mercator frame at latitude 60, in `t6145_a_clamped_corner_stored_back_keeps_its_arc` (`merc_tests.rs`, also on R7): that is where rounding down bites.

**A changed expected result, yours to decide:** `t6145_a_crossover_split_on_a_curve_keeps_every_corner` asks that no rail moves 1 mm. By the script two cuts can move it 1.6 mm. If its own piece goes over, I propose 1 mm -> 2 mm there
and nowhere else. Any other changed expectation in the full run: the builder stops and reports test, expected and got.

**Done, in the cloud:** `agent_cargo.py test --full`.
**Before landing, here** (the cloud has no saves): `node trainworld/checks/held-saves.mjs --landing` (master passes) and `node trainworld/checks/edit-work.mjs <tree> --saves typical` (against master in the same run). Then the Melbourne build: no
`PlatformRoom` with a junction and no `NodeHeading` among the refusals, and no line out that ran before.

**Estimate:** 45-60 min, less code than T-7411 (+96 -67). **Cloud builder**. Waits for nothing. T-7751's last landing is in `turns.rs`.
**It is a new design, so it wants a short second check before it starts.**

### Production files
- `trainworld/sim/src/track/net/paths.rs#cut_line`

Changelog: one raw item: `fixed crossovers sometimes not building on or next to a curve`.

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
