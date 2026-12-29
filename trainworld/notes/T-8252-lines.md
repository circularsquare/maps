# T-8252: lines whose way-back stop is already off the list on 8800

Source: the 8800 (master) side of the t8065 stop-list comparison, `artifacts/trainworld/scratch/t8232/joint/stops-all.json`
(12-29, 43 saves, 2466 line entries). Counted: lines the game calls two separate one-way lines
(`line_exact_asymmetric`) where a way-back stop is not in the list. All are running. No new run.

16 entries, which are 5 different lines. Copies of one game count once per save.

| Line (save id) | Stop off the list (stop id) | Saves |
|---|---|---|
| Helsinki Line 36 (L39) | Southwest Väike-Õismäe (805), Kadaka (806) | 4: helsinki day 113, 118, 121, 121 (1) |
| Helsinki Line 49 (L55) | Toompuiestee (987; 988 in days 106 and 107) | 9: helsinki day 106, 107, 108, 112, 113, 114, 118, 121, 121 (1) |
| São Paulo R2 - Itapevi-Ribeirao Pires Line (L5) | Rua Paulo Afonso (504) | 1: sao-paulo day 925 |
| São Paulo R3 - Suzano-Varginha Line (L11) | Rua Paulo Afonso (504) | 1: sao-paulo day 925 |
| Seoul 1호선-경인(급행) (L2) | 용산역 (91) | 1: seoul day 26 |

Save files are `trainsworld-<name>.save` in the held saves.

- Helsinki Line 50 (L56), the one the t8065 mend keeps, is not in this count: its list on 8800 still has Toompuiestee.
- A print run on the day 121 save only: 805 is marked one-way and 806 is not; Line 49 is an Exact line, Line 36 is not.
  Whether the São Paulo and Seoul stops are marked one-way was not checked.
