# T-8185 part 1, build notes

Plan: `T-8185-plan.md`. Step 0's scan: top of `T-8185.md`.

## What differs from the plan
- I8 also runs from `world/history.rs` `apply_checked`, over `Derived::rails`: a piece whose push alone changed isn't in the pieces `EditProbe::after` is given.
- `Push`, its functions and `push_at` moved to `net/spread/push.rs`. The fix took `net/spread.rs` from 1,993 to 2,012 lines, over the gate's 2,000; it is 1,947 now.

## Held saves, base 8025e7fa5 against this tree
The scan loads each save with both builds. On the base, I8 is worked out from the stored pushes with the base's own end test (0.000001 m); on this tree it is `check_invariants_pushes`.

| Place | Saves | Pieces | Jump on the base |
|---|---|---|---|
| Tong Mi (node 35) | Anita's Hong Kong | 1 | 6 m |
| Chai Wan (node 26) | Anita's Hong Kong | 1 | 3 m |
| Luige (node 550) | Helsinki days 75 to 121 | 1 | 3 m |
| Kosmos (node 628) | Helsinki days 75 to 106 | 1 | 3 m |
| Luha (node 542) | Helsinki day 95 | 1 | 3 m |
| S+U Alexanderplatz/Gontardstraße (node 28) | Berlin day 2 | 1 | 3 m |

Two tracks on each piece. On this tree I8 finds none.

## How far track moves
Only the rails at those six places move, plus the two rails of the piece that carries on at Luha. In each, only the end point moves (at Chai Wan two points, 1 cm apart). A drawn rail is straight between its points, so the whole last segment swings with it: 89 m at Tong Mi, 23 m at Chai Wan and Alexanderplatz, 10 m at Luha, 3 m at the others. The plan's stop says the last 5 cm and links up to 40 m; the point that moves is inside that, the drawn segment is longer. Tong Mi's two 40.5 m links are gone.

## Pictures
`artifacts/trainworld/t8185-{before,after}-{north,south,luha,luha-near}.png`. "Before" is the base's track WASM in the same game. The south mouth of Tong Mi had no fault and looks the same.
