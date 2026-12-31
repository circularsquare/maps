# T-8518 trial, 2026-12-31

Tree t8518 at bcba16709 against master's program (sim of e4ed6dcca, unchanged up to 5ff5ca0c4). Same stored plan in, one build each, nine cities. Changsha's stored plan
does not build any more (monorail Y1 lies below ground), so it had a fresh plan, used for both programs.

**It can land. Two things to know: Shanghai's line 4 gets four Terminals it can't use, and four Moscow trains lose half a train an hour without being in the plan's table.**

## Figures
Trains an hour are at the high level, added over a city's lines. 0 turnbacks refused, 0 capacity rows, every line runs, no line gone and no stops changed, in both builds of all nine.

| City | Lines | Trains/h before -> after | Lines under 75% of what they ask | Terminals before -> after | Network cost, US$M |
|---|---|---|---|---|---|
| Bengaluru | 8 | 96.6 -> 100.1 | 1 -> 0 | 12 -> 15 | 27,632 -> 27,974 |
| Suzhou | 18 | 237.3 -> 238.1 | 1 -> 0 | 33 -> 35 | 117,828 -> 118,105 |
| Delhi | 17 | 230.1 -> 231.8 | 1 -> 0 | 30 -> 34 | 88,948 -> 89,293 |
| Changsha | 9 | 136.0 -> 137.6 | 1 -> 0 | 16 -> 17 | 59,850 -> 60,002 |
| Shenzhen | 25 | 326.7 -> 328.5 | 1 -> 0 | 39 -> 44 | 164,194 -> 164,924 |
| Barcelona | 43 | 257.1 -> 257.1 | 10 -> 10 | 58 -> 73 | 122,639 -> 123,540 |
| Shanghai | 30 | 359.0 -> 359.5 | 1 -> 0 | 50 -> 55 | 184,785 -> 185,546 |
| Berlin | 122 | 826.1 -> 837.8 | 10 -> 6 | 138 -> 184 | 216,920 -> 219,038 |
| Moscow | 103 | 851.5 -> 857.7 | 23 -> 20 | 114 -> 145 | 209,003 -> 210,193 |

Cost: 112 more Terminals, US$6.8 billion over the nine networks, 0.2 to 1.2% of each. At 0.2% of the price a day that is about US$14 million a day for all nine together
(worked out from the cost, not read from a game). Moscow gains 32 and loses one, at Manikhino I, where trains only pass.

## Lines that gain (before -> after, what they ask)
- Bengaluru Green from Peenya Industry 13.2 -> 17.2 (21.2). Suzhou 3 12.1 -> 12.9 (16.2). Delhi RMGL 13.2 -> 14.6 (18.8). Changsha 3 12.5 -> 14.3 (18.5).
  Shenzhen 2 11.8 -> 13.9 (17.2). Shanghai 1 from Shanghai Railway Station 13.1 -> 14.4 (18.2).
- Berlin 21 2.2 -> 4.1 (4.1), 37 5.1 -> 9.5 (9.5), 67 5.2 -> 9.0 (9.2), M2 12.2 -> 17.0 (16.5), M4 to Zingster Strasse 10.8 -> 11.6 (11.8).
- Moscow trams 4 to Bulvar Rokossovskogo 6.6 -> 8.6 (9.2), 7 6.5 -> 9.2 (9.1), 47 2.4 -> 3.5 (3.2), 49 8.9 -> 9.8 (9.5); trains Kaluga - Kresty and Bekasovo I - Kresty
  6.3 -> 8.2 each (7.5).
- Barcelona: no line changes, L8 included.

## Lines that lose 0.5 or more
- Sharing track with a line above: Bengaluru Green from Madavara 9.1 -> 8.6; Shanghai 1 from Fujin Road 14.1 -> 13.3; Berlin M4 to Falkenberg 7.7 -> 7.1, 12 8.1 -> 7.5,
  M17 5.4 -> 4.8 and 4.9 -> 4.4, 60 10.2 -> 9.2 (it asks 9.2); Moscow trams 32 10.2 -> 9.1 and 4 to 3-ya Vladimirskaya 10.2 -> 8.7. Each of the Shanghai, Berlin
  and Moscow ones shares track with a line that gains (`share.py`); Bengaluru's two run on the same line.
- **Moscow's four long trains from Savyolovskiy station** (Iksha, Dmitrov, Savyolovo, one Dubna): 2.9 to 3.0 -> 2.4 each, of 6.8 to 7.1 asked. They share track with the three
  short ones that end at Lobnya, which gained Terminals there; those gain 0.1 to 0.2 each, so the group runs about 1.5 trains an hour fewer. Not in the plan's table.

## Rings
- **Moscow's two 14s are stored as turning back on master and as rings in the tree.** They run: Likhobory 3.6 -> 3.7, Nizhegorodskaya 2.7 -> 2.8 trains an hour. No Terminal at either's first stop.
- No line stored as a ring has a Terminal at its first stop. Shanghai's T2 really turns back at Songjiangdaxuecheng: stored as turning back in both, keeps its Terminal and its 9.3 trains.
- **Six real rings are not stored as closed lines, in either build:** Shanghai 4 (two patterns), Berlin S41 and S42, Moscow metro 5 and 11. Their first and last stops are two
  stations of the same name 9 to 64 m apart, so they count as lines with two ends and get Terminals there. S41, S42, 5 and 11 had them before.
  **Shanghai 4's are new: four Terminals, two at Yishan Road and two at Shanghai Indoor Stadium, and its trains stay at 7.4 and 6.4.** The cause is in the network step before
  realsave, not in this change.

## Not checked
- Each end's two platforms were not read from the build; they follow from the trains gained.
- The other cities among the 63. No game was opened.
- The Rust tests were not run here.

Scripts and logs: `artifacts/trainworld/scratch/trial-1231/t8518/` (`run_ab.py`, `cmp.py`, `term.py`, `ab.txt`, `ab_chs.txt`), `trial-1231/rd.py`, `rq3.py`, `sav.py`, `share.py`; outputs in `artifacts/trainworld/scratch/t8518/ab/`.
