# T-8186: the crossings a junction's exception leaves out

Count, 2026-12-28, read only, on master bdcfb0e46 with a probe. **Measured** unless marked otherwise. A row is a crossing that `find_crossings` skips because `parts_across` calls it the junction's own, and that the drawn rails confirm. Crossings within 25 m of the shared node are never looked at, so they aren't here.

## Answers

1. **How much built track would be marked:** one crossing in 58 saves, hers at Tong Mi. No built track in any other save has one. That is no rate for players: most of this track is older than the exception (next section).
2. **Would an ordinary branch that ramps right from its junction be refused:** some would, **by calculation, not run**. No save holds a real one. A single off the far rail of a double crosses the near one before its ramp is a full level away. See "Must be refused".

## What the saves can show

The exception came with T-7617 (80fbad913, 12-24) at save level 111. Until then such a crossing was refused.

- **40 of the 41 held saves**, levels 39 to 93: all older, so they were bound to read zero. They do show that older track doesn't get the mark. Korea day 1737 was not finished.
- **Level 111 or later:** 235 different save files under `artifacts/trainworld` and in Downloads (Downloads from 12-24 on). 18 of them were taken as real games: hers and the 17 below. The other 217 are real-network pack builds, test scenes and further re-saves of the same games. 50 files could not be read as saves, nearly all `save-size` test files.
- The save level says which build wrote the file, not when its track was laid. Most of these are long games saved again: Poland has 34 more pieces than its held save from day 15922, North America 478 more on day 883 than on day 875.

## Counts

| Save | Game day | Level | Built pieces | Skipped | On one level | Under 4 m | 4 to 8 m |
|---|---|---|---|---|---|---|---|
| Hong Kong, hers | 1 | 124 | 61 | 1 built | 0 | 0 | 1 |
| Boston, shared game 3jez86gn | 439 | 118 | 2,699 | 14 blueprint | 14 | 0 | 0 |
| Player's game from Discord | 9 | 118 | 4,386 | 0 | 0 | 0 | 0 |
| North America | 875 | 118 | 9,497 | 0 | 0 | 0 | 0 |
| North America | 883 | 124 | 9,953 | 0 | 0 | 0 | 0 |
| Asianita | 678 | 115 | 10,226 | 0 | 0 | 0 | 0 |
| Poland, 4 saves | 15923 to 15924 | 115, 117 | 3,442 to 3,469 | 0 | 0 | 0 | 0 |
| Typical save, saved again, 2 saves | 1060 | 123 | 2,838 and 2,793 | 0 | 0 | 0 | 0 |
| Belgrade, saved again | 4 | 123 | 2,149 | 0 | 0 | 0 | 0 |
| World | 66 | 114 | 173 | 0 | 0 | 0 | 0 |
| World | 70 | 114 | 178 | 0 | 0 | 0 | 0 |
| `t7617-played` | 308 | 111 | 1,197 | 0 | 0 | 0 | 0 |
| `t8016/reopened` | 229 | 123 | 459 | 0 | 0 | 0 | 0 |
| Berlin, edited by an agent | 2 | 125 | 60 | 0 | 0 | 0 | 0 |
| 40 held saves, each | 1 to 15922 | 39 to 93 | 11 to 4,717 | 0 | 0 | 0 | 0 |

None of these saves has a too-close crossing (`CrossKind::Bad`) stored already.

**Hers:** node 35, 225 m from Tong Mi (114.16788, 22.32598). Double 25 is on a ramp that starts at the junction, 8 m over 147 m, and has reached 2.28 m. Single 37 is level at 8.00 m. 5.72 m apart. Both built and in use.

**Boston's 14** are all blueprint, all level at height 0: the case the exception was made for. They must stay allowed.

| Node | Nearest station | Skipped | Out from the node |
|---|---|---|---|
| 3457 | Floral Park, 302 m | 1 | 67 m |
| 3496 | 46th Street, 839 to 872 m | 8 | 58 to 172 m |
| 3498 | 51st Av, 540 to 656 m | 4 | 50 to 141 m |
| 3495 | 33rd Street-Rawson Street, 500 m | 1 | 96 m |

## Must stay unmarked

Six real junctions where the rails of two branches cross 1 to 2 m apart in height, so one is on a ramp. `parts_across` skips nothing at any of them. From an earlier probe of the pairs of moves behind each junction's order, stopped before Korea.

| Save | Node | Place (lon, lat) | Apart |
|---|---|---|---|
| Sao Paulo day 925 | 631 | -46.51902, -23.49775 | 1.79 m |
| game day 324 | 2232 | 142.35333, 43.75223 | 1.13 m |
| game day 324 | 795 | 144.45575, 43.48789 | 1.14 m |
| world sandbox day 73 | 209 | -3.68903, 40.37017 | 1.72 m |
| Poland day 15922 | 1788 | 17.02712, 51.10969 | 1.40 m |
| Poland day 15922 | 3162 | 19.05320, 49.83620 | 1.95 m |

Why they aren't skipped crossings was not looked into. That the new rule leaves them alone is **inferred** from the zero.

## Must be refused, or have its ramp slid clear

**Calculated, not run.** A single off the far rail of a double, curving over the near rail, with its ramp starting at the junction. Its center line starts 2 m from the double's, so the two cross about 2 x sqrt(radius) out. The steepest ramp is 160 m a level.

| Radius | Center lines cross | Height gained by then | Level needed |
|---|---|---|---|
| 300 m | 35 m out | 1.7 m | 8 m |
| 1,000 m | 63 m out | 3.2 m | 8 m |

Not touched by the rule: a radius under about 156 m (it crosses within 25 m of the node), and a double off a double (both center lines start at one point).

Probe and logs: `artifacts/trainworld/scratch/t8185/` (`probe3.rs`, `patch_probe3.py`, `own-held.log`, `own-new.log`, `pick.log`).
