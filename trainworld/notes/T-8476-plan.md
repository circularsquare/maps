# T-8476: a station on other tracks doesn't stop trains turning back

Track lead, 2026-12-30, from Anita's Mumbai save. Small: one helper and its two callers. Read and replayed on her save; the fix itself is not built or tried.

**Added 12-30, while it is being built: the rule and the change stay, two more test cases.** The other pair's station need not be at the same spot. On a fresh quad (`scratch/track-lead/mumbai/scratch_quad.mjs`, `WY=<m>`: where the west station is clicked; the line's last stop is on the east pair at 153 m, 300 m platforms, automatic crossovers on):

| West station at | Built after the line's | Built before it |
|---|---|---|
| 153 m, same spot (click at 2 m) | can't turn back | works |
| 203 m and 303 m | can't turn back | can't turn back |
| 700 m | works | works |

So step 5 also tests 203 m and 303 m, both orders: each must turn, with 2 crossovers planned as without the west station. If 303 m needs more than `THROAT_MAX_M` past the station, stop and report the metres.
With the west station at 700 m, 3, 10 and 18 km the line's figures (`lines_info`, `line_delays`) are the same as without it, so nothing else is known to be wrong.
It is in the live game (0.5.2.1 has this code word for word; run on a build of 12-26) and dates from T-5415 (12-03).

## Her words and what happens

"this fairly simple situation where i have a quad track and want to run on a line on the eastern two tracks, it's unable to turn the trains at the last station. i tried building a manual crossover and after that it also didnt work."

Quad laid ABAB, 300 m platforms, the track ends 3 m past them. Kalbadevi (24) is on slots 2 and 3, Khadak (25) on slots 0 and 1, both at 153 m on piece 0. Line 2 ends at Kalbadevi.

Replayed on her saves (`artifacts/trainworld/scratch/track-lead/mumbai_before.save`, no crossovers yet; `mumbai_after.save`, her own and the game's built; scripts in `mumbai/` beside them, run from the maps root):

| | Kalbadevi as the last stop |
|---|---|
| as saved, automatic crossovers on or off | "can't turn back", none planned |
| Khadak removed, `before` | works, 2 crossovers planned (one at each end of the line) |
| Khadak removed, `after`, automatic off | works on the built crossover |
| both removed, one station over all four tracks | works, nothing planned |
| Khadak as the last stop, Kalbadevi kept | works |

Every other station of the line works as the last stop. Not from T-8370: builds 7671208a and c62edfe8 (12-29 and 12-30, before it) fail the same way.

## Cause

`stubturn.rs` `at_station` says a station ends the walk whether or not it has a platform on the walk's track. From the crossover the walk meets Khadak first (same spot, the nearer cut), which has no platform on it, so `stub_end` answers (no turn, stop) and never reaches Kalbadevi. No turn is stored, so neither a built nor a planned crossover helps.

## The rule

A station counts on a track only if it has a platform on that track (R14: each platform serves the tracks it touches). R121 keeps its words.

## The change

1. `at_station(p)`: also asks that `stop_point` finds a platform for `p`'s side and track, the question `stub_end` already asks as `stops`. One helper for both. `starts_anew` and `wasm/reach.rs` read `at_station`, so the run rule follows: without that the way out of Kalbadevi would be refused at Khadak (`Owes`).
2. `stub_end`: a station without a platform on the track, built or not, is passed: (no turn, go on).
3. The walk's caller: such a station is not pushed as `Passed::Station` (that marks what waits for Construct), but from there on the walk ends `THROAT_MAX_M` from the crossover, as past a crossover (`forked`). This also bounds the table on long express tracks.
4. The file's header says "the first station (R where the track has a platform)": make it the first station with a platform on the track.

Not changed: `propose.rs` `build_cands` and its walk also stop at any station. They only place crossovers. If step 5's second case plans none, stop and report.

## Tests

5. `wasm/stubturn_tests.rs`: a quad laid the game's way, two stations at one spot on slots 0-1 and 2-3, 3 m from the track's end. (a) with a built crossover on each pair, a line ending at either station has a round trip, in both building orders; (b) with automatic crossovers on and none built, the same; (c) a crossover 600 m from the stop with the other pair's station between: no turn stored from it.
6. On her two saves, `mumbai/khadak.mjs`: "removed nothing" gives no issue in all four rows.

## What could go wrong

- A train that ran against a track's way through a station without a platform there started anew at it; now it doesn't, so a stored way could break. Run the save check that comes with `stubturn.rs`: no line may lose its way or get longer. One does: stop, with the line and the station.
- Edit work: `edit-work.mjs --saves typical` once. Over 1% more: stop.

Changelog: one item (trains turn back at a station on two of four tracks when another station is beside it). No string, wiki or rule row.

Astra or Opus. Untouched by T-8417's and T-8418's trees (12-30); before T-8371 L1.
