# Terminal "X" drawn on the wrong pair: diagnosis, 12-11

Read-only. Her report (12-11, 8800 built at 8e8898d46): a non-exact teal line ending at a multi-track station; with the
station a Terminal, the line is drawn on both station tracks, both legs of an X outside it, and a stub ending mid-track.
Her clarification: "if i switch it to a terminal, it just draws a double crossover on the top 2 tracks and the line as
running on the top track into the station, when really it should draw it between the middle two tracks (which are what
the line actually runs on) and into the middle 2 platforms of the station."

Save and diagnostics: `artifacts/trainworld/scratch/terminalx/fetched/` (newest in Downloads, 18:47: day-113 and
diagnostics (22)). The line she showed is **not in that save**: it has no non-exact line ending on the middle pair of a
quad at a Terminal (lines ending at Terminals: 27, 49, 50, 59, 61; 59 and 61 are exact). Diagnostics (22) has no
Terminal toggle either. So this is from the code, plus one probe on the 1127/1128 quads (`probe-1128.png` beside it).

## Answer: the sim lays the X on the wrong pair; the drawing follows it

1. **Which pair the Terminal's scissors join** is picked in `sim/src/track/wasm/turns.rs` `line_turns` (and copied in
   `cycle_has_terminal_scissors`): `s_out` = the nearest *other* track with a platform, by slot distance from the arrival
   track `s_in`, `min_by_key`, which keeps the **first** of a tie. Only when no other track has a platform does it fall
   back to `s_in`'s partner.
2. On a quad whose middle pair is the line's (ways A A B B, partners 1-2 and 0-3, `tracks.rs` `Tracks::new` / `pairs`):
   - arriving on slot 2: slots 1 and 3 tie at distance 1, slot 1 wins: the middle pair, right;
   - arriving on slot 1: slots 0 and 2 tie, **slot 0 wins: an outer pair**. Every line on a quad's middle pair arrives on
     slot 1 at one of its two ends, so one end of each such line gets it wrong.
3. `ensure_terminal_scissors` (D2) lays both scissors legs on that pair [1, 0]: real track, on the outer two.
4. The trains keep their own path: arrive on 1, turn there (a non-Terminal through end already turns on one track and
   leaves over the crossover behind), cross to 2 on the line's own crossover. Nothing routes them over the new X.
5. **Drawing**: `wasm/crossovers.rs` `terminal_alt_ends` (T-5350), drawn by `wasm/polylines.rs` `line_polylines_in`
   step (c) as `LINE_ALT` rows and as badges by `wasm/platpic.rs`. It prefers the arrival track's partner (slot 2, the
   right one) but only among tracks that have *both* scissors legs on the arrival side; 1-2 has only the line's single
   turnback crossover, 0-1 has the new scissors, so it picks slot 0. It then draws:
   - step A: slot 0 from the platform out along the arrival side past both legs (the "line on the top track"),
   - step B: a half-platform stub on slot 0 past the far end of a through station (the stub ending mid-track),
   - step C: both X legs on 0-1 (the X),
   none of it joined to the line's real rows except through the X legs: the breaks.
6. **Trains drawn**: `app/src/map/terminalBays.ts` `terminalEnds` gives a Terminal end `kind: 1` (two places), so
   `assignBays` alternates trains between their own track and "the other" one, and capacity (`capacity.rs` `turn_places`,
   E7) pools every platform track. So trains are counted and drawn as spreading, while the line's stored path uses only
   1 and 2. Not checked on screen which track the shader puts a `BAY_OTHER` train on.

Where they disagree: the scissors and the drawn alternate platform are on 0-1; the line's trains run 1 and 2.

## T-6200

Does not cover it. T-6200 only changes ends whose platform is set (exact or clicked); a non-exact end keeps spreading,
`terminal_alt_ends` keeps picking slot 0, and `line_turns` is not in its file list. On an exact line it removes the alt
rows, so the drawing stops showing it there, but the X is still laid on the outer pair (D2 unchanged).

## Invariant and simplest fix

- **Invariant**: a Terminal's scissors join the line's arrival track and the track its trains run back on (the arrival
  track's partner); the drawn second platform is that same pair. The drawn line is only track the line's trains use.
- **Fix**: one helper for "the other platform track at a Terminal end": the arrival slot's partner when it has a platform
  there, else the nearest other platform track. Used by `turns.rs` `line_turns` and `cycle_has_terminal_scissors` (today
  two copies of the nearest-first rule) and by `crossovers.rs` `terminal_alt_ends` (its own partner-first pick). With
  the scissors on 1-2, `terminal_alt_ends` already prefers the partner, so the drawing lands on the middle pair.
- Saves already holding an X on the outer pair keep it (built track is the player's); turning the Terminal off and on
  lays the right one. A blueprint X nobody uses is cleaned up as today.
- docs/track-rules.md D2 does not say which pair; add "on the arrival track and its partner".
- Test: one in `wasm/turns_tests.rs` on the 1127/1128 quad shape (ways [3,1,2,3]): a line arriving on slot 1 at a
  Terminal gets scissors on [1, 2] and `terminal_alt_ends` gives slot 2.

## Existing tasks

None. TASKS.md: T-6200 (set ends only), T-5456 (P3, multi-platform redesign), T-6197 (extending a terminal quad, other
issue). notes/repeats.md: nothing. ARCHIVE.md: T-5350 made `terminal_alt_ends`, no later fix of the pair choice.
