# T-7549 plan: every line runs on the premade real networks

Read at master f0defde05 (T-8101 and T-8103 in, T-8102 in its tree). Paths start at `trainworld/`. Run for this plan: small scripts on
master's built WASM and of plane geometry, seconds to two minutes each (`artifacts/trainworld/scratch/t7549plan/`). No new text, no new refusal, no track rule row added, removed
or reworded. Goal S1 isn't made less true.

**In short.** Three causes remain. One is a fault in the sim, found and shown below: landing 1, one Rust function, 60-75 minutes. It accounts for
15 lines that have a refusal of that kind (and the short tram 96 that T-8102 loses), among them six of the eight Melbourne lines still out after T-8103 (T-8102 brings back the other two). The second (tight curves) was T-8103's and can only be counted by building again. The
third is a handful of lines with no reason recorded, since the rebuild logs are older than T-8103, which now writes one. So: landing 1,
then nine builds, then plan what those name.

## What still doesn't run, by cause

A = shipped files (1,832 of 1,838 run). B = tonight's builds (T-8102's builder, sim without T-8103). C = the older rebuild list
(T-7569, 12-23, before T-8094, T-8101, T-8102 and T-8103). "Seen": read in a log. "Expected": the same refusal, not traced for that line.

| Cause | Lines | What fixes it |
|---|---|---|
| **1. A crossover's second cut lands elsewhere than planned** (`PlatformRoom` with a junction, `NodeHeading`) | B: Melbourne 96 and SHM (5); Berlin 5 and 1 at Frankfurt (Oder). C: Osaka D (4: lines 16, 17, 18, 22), Moscow 46, Madrid ML2, Saint Petersburg 48. NK in Osaka had it too and runs in T-8102's offline count. Osaka A (2) runs, but without its crossovers | **Landing 1**, sim |
| **2. A curve too tight, or just at the smallest radius** (`RadiusTooSmall`) | B: Berlin M2 (2) and 60; Northern Victoria (2), which run with T-8103 (seen). C: Hong Kong 610, 614, 615, 761P; Toronto 506 (1 of 3), 512 (2); Osaka KH, SB; Saint Petersburg 40 (2), 52, 18 (2), 3 (2); Berlin 68 (runs in B) | T-8103, in, where the curve was too tight before. Where it is *at* the smallest radius, landing 1. Count by building |
| **2b. A corner too slight to need a curve, beside the cut** (`RadiusTooSmall`) | B: Melbourne's short 96, Blyth Street to Southern Cross. Runs on master, lost with T-8102, whose last stop is at its right place | **Landing 1** |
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

**The same function, a second fault: a curve at the smallest radius can't be cut.** Each half gets the radius that fits its rounded corner, up to 1% under the curve's. At
the smallest radius any shortfall is `RadiusTooSmall`, already at the first cut. On master's WASM: a 25 m curve of 60 degrees, 99 places, 59 refused; of 90 degrees, 62 of 99 (`rad.mjs`).

**And a third: a corner so slight that it needs no curve.** The real tracks have corners a millimetre or so off a straight, from rounding. Melbourne's short 96 has three on its last piece, 22.5, 67.5 and 90 m from
the end, turning 0.001 to 0.003 degrees. The fit still gives them a curve, 1,796 m wide and 3 to 9 cm long. A cut within 2 m goes to that curve's end, so the corner stays 1.5 to 4.5 cm from the joint. There half a
millimetre of rounding decides the angle, and only a curve of some 15 m fits: `RadiusTooSmall`, or `NodeHeading`. `cut_line` drops such a corner only within 1 cm of the joint. On master's WASM with that piece, a cut within
2 m of the corner at 90 m is refused at 39 of 39 places (`one.mjs`): its curve is 3 cm long and the script gives 14 m, so that is very likely T-8102's refusal (3 cm, 15 m). At the other two one cut passes with a
42 m curve; two cuts 30 m apart are refused at 8 of 49 places round the one at 22.5 m (`scx3.mjs`).

**A player's own track has them too:** 19 of 22 held saves looked at, 24 corners in 11,632 pieces. Each such piece laid alone on master's WASM and cut 0.5 and 1.5 m to both sides: 12 of 96 cuts refused, all in one save
(`saves.mjs`). Rare, and then a crossover or branch there is refused for a curve the player can't see.

## Landing 1 (sim): a cut never changes a curve

**Rule: every curve keeps its radius on both sides of a cut, and the corner next to the joint gives way: it moves a millimetre or two, or goes, whichever moves the rail least. A cut stays where it was asked, unless
that is within 2 m of a curve's end (then it goes to the end, as now).**

One place changes: `cut_line` in `sim/src/track/net/paths.rs`. Today the corner goes to the nearest millimetre and the radius gives way. Turned round, all three faults go by one step, the same for a cut
inside a curve and a cut at a curve's end. For each half whose nearest curve reaches the joint:
- **The true corner:** inside a curve, where the half's two straights meet; at a curve's end, the corner as it is.
- **What is tried:** the millimetre points within 4 mm of it, and no corner at all, in order of how far the rail moves. The first that passes is taken.
- **What passes:** (1) every curve in the half keeps its radius, as the fit gives it; (2) there is room on **both** legs of the corner: to the joint within 0.1 mm, to the next corner within 1 mm (the fit's own slack of
  10 mm lets a curve overrun the joint, and the piece comes out up to 2 cm longer); (3) the half leaves the joint within half of `HEADING_TOL` (1.5 mrad) of the curve's own heading there.
- **None passes:** as now, for every cut: the corner at the nearest millimetre with the radius that fits. Never a panic, never a cut sent elsewhere.

A slight corner is no case of its own: "no corner" moves the rail least there, so it goes. A corner that really turns fails (3) without its corner, so it stays.

**Tried in a script** (`cutline.py` with `run3.py`, `rand3.py`, `straight.py`, `fin.py`, all in the folder above; plane geometry written after `cut_line` and `fit_shape`, not the game's code). 2,000 random cuts each:

| | Curve with 5-80 m of straight: master / new | Curves that touch, no straight between | Slight corners only |
|---|---|---|---|
| A radius lost | 330 / 0 | 495 / 14 (by 0.7% at most) | 487 / 0 |
| Halves meet at over 3 mrad (refused) | 0 / 0 | 0 / 0 | 158 / 0 |
| Rail moved, at most | 0.7 / 0.8 mm | 1.8 / 2.5 mm | 0.7 / 0.9 mm |
| Second cut over 5 cm from where it was planned | 23 / 0 | 31 / 1 | 18 / 2 |

Southern Cross, Acland Street, Sandringham with and without its 0.2 degree corner, the 25 m curve and t6145's own piece: no radius lost at any place tried. The 14 are the "none passes" cases (59 of about 7,000 halves), so a
curve of the smallest radius touching another can still be refused now and then.

**Ten cuts of one curve** (150 tries for each of four curves): the rail ends up at most 1.9 mm off, 0.7 mm in the middle case; master 1.7 and 0.7. The errors don't add up as Neon feared, since each cut starts from the rail
as it lies and errs either way. Master also loses up to 3.5% of the radius there, the new rule 1.2% (widest curve only; none on the others).

**Also**
- A half stores the radius at its own middle's map scale (row R7, unchanged), to the *nearest* millimetre: rounding down, as now, makes 24.99998 m into 24.999, which is refused.
- No allowance is added in `check_edge` or `tight_track`. A curve that is *already* too tight stays so in both halves, and T-8103 still refuses a cut inside it and tries the next place.
- **One gap, accepted:** after the first cut a place within a millimetre or so of the 2 m line can still go two ways. The crossover is then refused and the next place tried, as today. At the end of a slight curve the
  second joint can lie 1-2 cm from its plan, along the track.

**Readers of `cut_line`:** `net/paths.rs` `split_plan_in` (every `split_plan`, `split_plan_at`, `Op::Split`), `stretch_plan`; `net/move_plan.rs` `cut_moving`. All want the same rule. `cut_spot` and `spot_on_piece` step past
the 2 m snap, which stays. Owner: `cut_line`.

**Deletes:** in `cut_line`, the 99% test with its second call of `cut_line` and its comment, and the 1 cm rule (`at_node`, `drop_prev`, `drop_next`): a corner on the joint goes by the same step.

**What the player will see.** Automatic crossovers near a curve, in a curve of the smallest radius, or beside an invisible kink are laid where they used to be refused or skipped. The same for a branch or a point there. Track already
laid doesn't move, but where a curve is cut its rail may shift by up to 2.5 mm (1.8 today): GOALS Track 1, "A placed track stays exactly where it is", is as true as now, and the game's own check allows 10 mm (`RAIL_KEPT_M`).

**Edit time:** up to 82 candidates per half, usually the first few; only the half's last corners need fitting again. No network scan. **Derived state:** none.
**Old saves:** the load repair cuts by the same function, so a converted line may get its crossover in another place. A line that ran and now stops is a stop: report it.

**Tests, all in Rust, no save and no network build.** Extend `t6145_a_crossover_split_on_a_curve_keeps_every_corner` (`sim/src/track/tests.rs`, on row R7) with four pieces. In each: `check_edge` finds nothing on any part, no radius is
under the whole piece's, and the second joint lies where `split_plan_at` puts it on the whole piece (within 2 mm).
1. Acland Street: 58 m straight, 1.35 degrees at the widest automatic radius (1,796 m), 130 m, then straight on. Second cut every 0.25 m from 40 to 57 m from the end, first cut 35 m beyond it. Master: 16 of 69 joints are off.
2. Sandringham, corners (4161.56, -13586.7), (4154.71, -13682.11), (4099.11, -14052.06), (4097, -14066.4), (4085.32, -14119.22), (4071.773, -14209.226), (4059.867, -14288.335), end last; first cut 40 m beyond, every 0.25 m from 200
   to 214 m. Once as it is and once without the third, the 0.2 degree one. Master: 10 of 57 off without it.
3. Southern Cross, corners (-461.352, 503.358), (-412.652, 433.274), (-403.319, 407.316), (-395.706, 386.143), (-380.482, 343.796), (-372.869, 322.623), end last; first cut 30 m beyond, every 0.25 m from 60 to 75 m. Master refuses 9 of 61
   (the first cut, near the corner at 90 m) and gives the corner at 67.5 m a 42 m curve at 17 more.
4. A 25 m curve of 60 degrees between 60 m straights, cut at every 0.25 m that is over 2 m from its ends: both halves have 25.000 m. Master refuses 59 of 99 such cuts.
Then piece 4 once more in the game's Mercator frame at latitude 60, in `t6145_a_clamped_corner_stored_back_keeps_its_arc` (`merc_tests.rs`, also on R7): that is where rounding down bites.

**Changed expected result, approved by the orchestrator:** `t6145_a_crossover_split_on_a_curve_keeps_every_corner`, rail moved under 1 mm -> under 2 mm, only if its own piece goes over (0.82 mm in the script, master 0.68, so it may not); the builder lists it. Any other changed expectation in the
full run: the builder stops and reports test, expected and got.

**Done, in the cloud:** `agent_cargo.py test --full`.
**Before landing, here** (the cloud has no saves): `node trainworld/checks/held-saves.mjs --landing` (master passes) and `node trainworld/checks/edit-work.mjs <tree> --saves typical` (against master in the same run). Then the Melbourne build
with T-8102: the short 96 runs, no `PlatformRoom` with a junction and no `NodeHeading` among the refusals, and no line out that ran before.

**Estimate:** 60-75 min (was 45-60: the step now serves both kinds of cut, and there is one more test piece). **Cloud builder**. Waits for nothing. T-7751's last landing is in `turns.rs`.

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
