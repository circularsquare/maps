I read the diff and ran nothing. The `t8183` tree on disk matches the diff in the parts I compared, so line numbers are that tree's.

## Partway review, first look (T-8179)

| Point | State | Where |
|---|---|---|
| 1. Planned branch as a real joint | Mended. The walk ends there, and the pushes now carry on past it. | `way.rs:149-169`, `spread.rs:1412-1417` |
| 2. Deleted station leaves its branch behind | Mended. The new row also checks that the branch returns to its own line. | `ends.rs:175-188` |
| 3. Fork exemption covers the whole piece | Not. It was on the edge and didn't block. | `way.rs:315-363` |
| 4. Joints looked up before the distance test | Mended | `way.rs:159-167` |

## Partway review, second look

| Point | State | Where |
|---|---|---|
| 1. Push cut off dead at a planned joint on a held-wide track | Mended. The host's own arm is always walked before the branch's, so a loop that rejoins the same track can't cut the push short either. | `spread.rs:1412-1417` |
| 2. Second track beside sees the joint only after Construct | Mended. The list now takes the main way and the branches. | `spread.rs`, `own_way` (from 1225) |
| 3. Moving a station refused for a tight planned branch | Mended. It now asks whether both pieces are built. | `ends.rs:354-355` |

The short planned link onto a second piece is still open, as that review said. A push that reaches another piece partway is dropped until Construct cuts it. The mends didn't cause this or make it worse.

## T-8183 review

| Point | State | Where |
|---|---|---|
| 1. Planned tracks missing from the list | Mended. Every track is sent, and the overlay skips the planned ones. | `polylines.rs:146`, `movePlan.ts` `buildMovePlanDraw` |
| 2. Stale rails after an edit | Mended for placing, undo, delete and switching off. A later patch overrides an earlier one, and a dropped station clears its rails. | `clockPatch.ts:85,106`, `clickMap.ts:64` |
| 3. Single track with a direction loses the cut | Mended. Splits are collected at any depth. | `draw.rs`, `cuts_of` |
| 4. Every hover pays | Mended for the costly part: no layout is built away from pushed track. A small copy is left (see below). | `held.rs:170` |
| 5. Show blueprints off | Mended. A pending move's track still shows at its planned place, as the doc now says. | `clickMap.ts`, `plannedMap` |
| 6. Changelog lines | Mended, both reworded as suggested. | `next.json:7,19` |
| Suspicion: ends laid again on a cut piece | Mended. They move to the far part, and a row covers it. | `held.rs:154-165` |
| The old curve-count test | Replaced as proposed. It is still a changed expected result, so it needs your approval. | `spread_tests.rs`, `t6395` |

## Faults the mends brought

**1. Every ordinary edit now does an extra search for pushed track, even with no station waiting anywhere (small).**
- **Cause:** `clockPatch.ts:85` calls `held_rails_rows` for each edit that touches track or a station. `held_reads` (`held.rs:430-432`) then runs `edit_reach`, which looks up everything beside the edited pieces before checking whether any group exists. The edit itself and the state read already do this search, so this is a third time.
- **What a player meets:** a slightly later answer to an edit, most on a big one. I have no timing for it.
- **Fix:** in `held_reads`, when the call isn't a full one and `held.groups` is empty, return just the empty entries for `nodes`, before `edit_reach`. The answer is the same, so the last station's rails still clear.

I found no wrong rail or side, no preview that newly differs from Construct, and no held rail left after undo or cancel.

**Two things to know, neither a fix**
- **Hovering partway along planned track:** while any station waits, this copies the whole list of waiting pushes, even far from them (`held.rs:157`, `to_mut` before the filter). It is a small copy.
- **Wider rule in `ends.rs:354`:** it now also covers planned track running straight on from a piece's end. If that track is too tight to follow, constructing the station alone goes through and leaves it apart, where it used to be refused. This fits T-8235's rule.

**FIX 1**
1. `held.rs:430`: skip the search when no station waits. It is one line and needs no further review.

VERDICT: FAIL - FIX 1 (small: an extra search on every ordinary edit)
