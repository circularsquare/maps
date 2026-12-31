# T-8533 trial, 2026-12-31

Tree t8533 at 1a5514e63 against the T-8518 tree at bcba16709: each its own pipeline and program, from the same fresh extracts of Rome, Stockholm and Madrid.

**It can land. The lines meant to change side do, no other line does, and nothing else moves: every line has the same stops and the same trains an hour as on the T-8518 tree.**

| City | Lines running | Trains/h | On the left now | On the right now |
|---|---|---|---|---|
| Rome | 40 of 40 | 226.1, same | 5 metro, 25 train lines, Roma Viterbo (Urbana) | 9 trams |
| Stockholm | 26 of 26 | 202.0, same | 8 metro, 11 train lines, 21 | 2 light rail, 4 trams |
| Madrid | 33 of 33 | 391.9, same | 14 metro | 14 train lines, 3 light rail, 2 trams |

- Turned right to left: Roma Viterbo (Urbana), 10.4 trains an hour before and after; Stockholm 21, 5.6 before and after.
- Turned left to right: Madrid's 19 lines that aren't metro.
- No line has track of both sides. 0 turnbacks refused, 0 capacity rows, no line gone, none stopped, no stops lost.
- Rome against my good build of T-8405's trial: the same 40 lines and stops. Beside the side of Roma Viterbo (Urbana), only tram 19 differs by 0.1 or more: 5.4 -> 5.0 and 4.4 -> 4.5.
  The T-8518 tree has the same figures, so that is not from this change (T-8547's mend and T-8518 both came between).
- The report's lines are printed as the plan has them:
  `own side: Roma Viterbo (Urbana) left (243 of 243). Drawn otherwise: C runs left, drawn right (409 of 409)` and `own side: 21 left (88 of 88)`. Madrid has none.
  Rome's C stays on the left, as the plan decides for metros.

## Against the shipped builds (T-8515's compare, run after the above)
- Rome: nothing moved. Madrid: only R moves, 7.1 -> 21.9 trains an hour (asks 19.8).
- **Stockholm stops:** tram 7 (Norrmalmstorg - Skansen) runs 1,225 m from Skansen to Djurgårdsskolan, where the shipped one runs 213 m, partly on track the map doesn't have.
  Its trains go 3.5 -> 3.2 an hour and its round trip 34 -> 38 min. The T-8518 tree has the same detour, so neither T-8533 nor its sides cause it. The cause was not traced.

## Not checked
- The other cities the rule or the entries touch: Buenos Aires, Hangzhou, Sao Paulo, Budapest, Chicago, Kolkata.
- No map or game was looked at; sides were read from the saves.
- No tests were run here.

Scripts and logs: `artifacts/trainworld/scratch/trial-1231/t8533/` (`drive3.py`, `lines3.py`, `rep.py`, `run.log`, `old/`, `new/`).
