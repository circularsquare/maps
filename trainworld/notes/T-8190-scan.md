# T-8190 step 1: scan of real saves for bad track

Measured 2026-12-28 in tree `.tw-trees/t8190` (tw/t8190 from a843390f1). 59 save files: the 41 held saves and the
18 newer real games (`hk.save` is Anita's newest). 131,843 pieces, 1,617 of them blueprint. Originals only copied.

Counts are **rows** (one per save file) and **places** (the same spot in several days of one game counted once).
The probe is test-only code in the tree (`net/spread/t8190.rs`, additions to `net/derive.rs` and
`wasm/mend_tests.rs`); nothing lands. The source is kept in `artifacts/trainworld/scratch/t8190/probe/`. Raw rows: `artifacts/trainworld/scratch/t8190/scan.tsv`.

## Headline

- The biggest holes are not among the 12 exceptions.
  - A: the crossing check starts from the centre lines. 353 of 486 height rows cross only at the rails, with the
    centre lines not crossing, or clear there. T-8186's check starts the same way and finds nothing on all 59 saves.
  - D: the sideways ease on straight track makes real corners (radius 6 to 12 m on 4 m of rail), 912 rows.
- Nothing faulty is waiting in blueprints as `validate` sees it (0 of 1,617 blueprint pieces). Built track carries
  133 faults (47 places).

## Counts

| Letter | Built rows (places) | Blueprint rows (places) | Exceptions found by asking (rows, built + blueprint) |
|---|---|---|---|
| A height | 486 (323) | 7 (7) | none 411+7, 7: 71, 1: 6 |
| B room | 1,823 piece pairs (947) | 38 (33) | 3: 1,029+32, none 752+6, 9: 61, 12: 20+8, 6/9/10 (station push): 14+3 |
| C platform | 199 (72) | 4 (4) | none 167+1, 3: 26+3, 4: 22+3 |
| D curves | 1,294 (499) | 2 (2) | none 1,163+1, 6: 77, 11: 54+1 |
| E validate | 133 (47) | 0 | not asked (see exception 2) |

A row can carry two exceptions. Exception 2: nothing to excuse in blueprints. 5 and 8: asked, 0 rows. 10: not asked
(no test written for it).

### A by class (built rows / places)

| Class | Rows | Places |
|---|---|---|
| only the rails cross | 231 | 143 |
| clear at centre lines, too close at rails | 122 | 97 |
| level with each other, on a ramp | 47 | 37 |
| centre lines cross too close as well | 29 | 9 |
| within 25 m of the joint they share | 25 | 19 |
| game already marks it (Tong Mi) | 2 | 2 |
| within 10 cm of a level apart: not a fault | 30 | 16 |

Blueprint: 6 rails only, 1 level on a ramp (all Boston).

### B by class (built piece pairs / places)

| Class | Pairs | Places |
|---|---|---|
| still parting from a joint, over within 250 m of it | 1,265 | 697 |
| nowhere near a shared joint | 522 | 222 |
| two tracks of one piece | 19 | 16 |
| beside each other from a joint past 250 m | 9 | 8 |
| starts over 250 m from a shared joint | 8 | 4 |

1,574 pairs are under 2 m apart, 440 run over 100 m. Blueprint: 33 parting, 5 away from joints.
The first row is probably mostly ordinary long shallow junctions. The real list is nearer 560 pairs.

### C by class (built rows / places)

| Class | Rows | Places |
|---|---|---|
| under 3.5 m from the platform track, same level | 71 | 26 |
| 3.5 to 5.75 m, plain track | 54 | 28 |
| 3.5 to 5.75 m, another station's platform track | 66 | 12 |
| passes 1 to 8 m above or below (drawn over the platform only) | 8 | 6 |

The ones looked at are mostly tracks branching off inside the platform's length.

### D by cause (built rows / places)

| Cause | Rows | Places | Under half the least radius |
|---|---|---|---|
| sideways ease on straight track | 912 | 369 | 50 |
| inner track within half a pitch (allowed by design) | 200 | 79 | 0 |
| station push S-curve | 77 | 33 | 5 |
| station push on a curve | 54 | 9 | 0 |
| centre line itself tight (old curve, R108) | 36 | 12 | 6 |
| inner track on a curve | 15 | 2 | 0 |

Blueprint: 1 station push on a curve (Cleveland Circle, 11 m for 15), 1 allowed inner track.

### E, built track (rows / places)

| validate says | Rows | Places |
|---|---|---|
| track in a platform (`PlatformCrossing`) | 56 | 14, none with a line |
| overlap | 37 | 20 |
| radius too small | 34 | 8 |
| platform not level | 3 | 2 |
| height crossing | 2 | 2 |
| no room for platform | 1 | 1 |

## Five worst of each

A (nearest in height, built; then blueprint)

| Save | Place | Pieces | Metres apart in height | Line | Exception |
|---|---|---|---|---|---|
| seoul-day-26 | Noryangjin 126.94731,37.51491 | p134+p161 | 0.00 | no | 7 |
| seoul-day-26 | Yongsan 126.95655,37.52357 | p396+p397 | 0.00 | no | 7 |
| sao-paulo-day-925 | Bresser-Mooca -46.61058,-23.54681 | p434+p471 | 0.00 | yes | 7 |
| sao-paulo-day-925 | Engenheiro Manoel Feio -46.36331,-23.47839 | p693+p699 | 0.00 | yes | 7 |
| sao-paulo-day-925 | Carrao -46.55816,-23.53627 | p2203+p2204 | 0.00 | no | 7 |
| boston-3jez86gn (bp) | 21st St Queensbridge -73.94369,40.75226 | p875+p881 | 0.17 | yes | none |
| boston-3jez86gn (bp) | 57th St -73.90977,40.75307 | p1577+p1584 | 0.51 | yes | none |

B (longest, away from any shared joint, all on lines)

| Save | Place | Pieces | Gap / length (m) | Exception |
|---|---|---|---|---|
| na-875 | Ivanhoe St -72.54247,42.12044 | p29+p7528 | 1.99 / 1,068 | station push |
| typical-a | Sasashima-raibu 136.88608,35.16128 | p609+p2185 | 1.59 / 907 | none |
| new-york-boblovespi-day-489 | 11th St -73.94682,40.74805 | p907+p1993 | 1.81 / 643 | none |
| na-875 | Cecil B Moore Av -75.15911,39.97404 | p806+p1329 | 0.04 / 627 (they cross in it) | none |
| typical-a | Otobashi 136.88778,35.15461 | p35+p608 | 2.73 / 556 | none |

C (nearest to the platform track, all built, on lines, `validate` silent)

| Save | Place | Pieces | Gap (m) | Exception |
|---|---|---|---|---|
| na-875 | Upshur St NW -77.02036,38.94161 | p1217+p1239 | 0.50 | 3 |
| na-875 | Maverick St -71.03950,42.37025 | p1099+p1055 | 0.52 | 3, 4 |
| na-875 | Grove St -87.68273,42.04483 | p2280+p2281 | 0.56 | 3 |
| new-york-boblovespi-day-489 (2) | Thomas St -74.00855,40.71627 | p239+p270 | 0.61 | none |
| na-875 | Tottenville -74.27301,40.51339 | p1586+p9066 | 0.67 | 3, 4 |

D (smallest share of the least radius; all sideways ease, no exception)

| Save | Place | Piece | Radius / least (m) | Line |
|---|---|---|---|---|
| a-realistic-united-korea day 1737 | Asan 127.10561,36.79245 | p10225 | 8 / 50 | yes |
| polska-day-15922 | Milowka 19.08722,49.56145 | p3582 | 6 / 25 | no |
| sao-paulo-day-925 | Palmeiras-Barra Funda -46.66417,-23.52633 | p425 | 6 / 25 | yes |
| na-875 | Quartier latin 2.34642,48.85047 | p7840 | 12 / 50 | yes |
| polska-day-15922 | Jana Pawla II 19.95322,49.61493 | p3610 | 6 / 25 | no |

E (one of each main kind)

| Save | Place | Fault | Line |
|---|---|---|---|
| hk | Tong Mi 114.16795,22.32570 | height crossing e25/e37 | yes |
| helsinki-day-95 | Veskiposti 24.75968,59.42221 | overlap e598/e610 | yes |
| niigata-day-5 | Niigata 139.06197,37.91206 | track in platform, node 81 | no |
| helsinki-day-112 | Renniotsa tunnel 24.75671,59.41334 | radius, piece 880 | no |
| asianita-678 | Jincheon-dong 128.52161,35.81332 | no room for platform | no |

## Pictures (`artifacts/trainworld/review/`)

| File | Shows |
|---|---|
| t8190-A-height.png | Boston 57th St blueprint, 0.51 m apart in height (Level view) |
| t8190-B-room.png | na-875 Ivanhoe St, unused tracks about 2 m apart |
| t8190-C-platform.png | na-875 Upshur St, two tracks almost on top of each other in the platform |
| t8190-D-curve.png | Sao Paulo Palmeiras-Barra Funda, corners in the red line (third worst) |
| t8190-E-fault.png | Sao Paulo, radius fault the game itself flags |

## Shapes

| Exception | Drawn | Result |
|---|---|---|
| 3, branch curving back beside its own piece's platform | station first, then the branch (x = 7 and 6 m) | **Let through.** Accepted and built, `validate` silent, a rail 3 m and 2 m from the platform track, beside it for 252 and 288 m. Which rule skips it: not found |
| 3 | branch first, then station | station refused, `NoRoomToSpread` |
| 4, siding past a platform at an angle | straight, ending 3 m off at 10 degrees (station in the middle of the stem) | **Let through.** Accepted and built, `validate` silent, rail 3.2 to 3.3 m from the platform track inside the platform. Exception 4 (tracks not parallel) |
| 4 | curving past, about 8 m off | accepted, nothing wrong with it |
| 7, loop back over its own stem, a level down | crossing 15 m from the joint | refused, `Crossing` |
| 7 | 60 m from the joint | accepted, scan finds nothing; I did not confirm it crosses |

## How it was checked

- Looked at in the game (build 2dd92a136, which lacks T-8186, on copies of saves): A 5 places (Boston) and the
  blueprint worst; B 5 (Boston), 1 in typical-a, 1 in na-875; C 4 in na-875, Thomas St, and 3 that turned out to be
  other levels (now their own class); D 5 (Boston) and 2 in Sao Paulo; E 2 in Sao Paulo, plus Tong Mi's known fault
  in the probe.
- The first full run had faults that these looks and a read of the rows showed (joint touches counted as centre
  crossings, other levels counted as in a platform). Fixed and rerun.

## Unsure

- "none" means my question functions found no exception, not that there is none.
- A, "centre lines cross too close as well" (9 places): T-8186's check calls nothing unlisted, so the game probably
  lists them or they sit by a joint; only 2 height crossings show in `validate`. My "game marks it" flag may undercount.
- B: the 250 m line between parting and fault is my choice, not a rule. Exception 3 on B mostly just means "they
  share a node".
- C: branches inside a platform may be ones the game means to allow.
- D: radius is taken from three rail samples about 4 m apart, so the metre figure is rough. The corners are visible.
- E: only 2 rows checked by eye; the rest are the game's own report.

Shape 4 was first drawn with the station at the far end of the stem (a script mistake); the rows above are the one rerun.
