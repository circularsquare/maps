# Warsaw save: lines pulled off their tracks zoomed out (2026-12-19)

Anita 12-19 on `artifacts/trainworld/scratch/warsaw1219/warsaw-day-357.save`, screenshots in
`artifacts/trainworld/scratch/warsaw1219/draw/` (her-9..her-14). Read from docs and code only: no game probe was run
(scope cut to "try T-7156 first"). Treat the mechanism as a strong lead for T-7156's worker to confirm, not a measurement.

## Her three cases
1. her-9/10: yellow (and green) run each way on its own track, the two tracks up to ~100 m apart zoomed in. Zoomed
   out both draw on the upper track, then jog almost straight down to the lower track.
2. her-11/12: yellow leaves its track, jumps up toward the other yellow track, then drops back into the station.
3. her-13/14: red, one line whose two ways use two separate tracks tens of metres apart, gets short near-perpendicular
   connectors where the tracks meet and part (and one in the middle).

## Mechanism (app side, the ribbon pack; not the sim's pair strokes)
- On 8800 and dev builds packing is on (`localExtras()`); published builds fold onto the piece's centre line instead.
- Corridors (`map/corridors.ts`) treat separate tracks as "beside" out to 20-30 m (`CORRIDOR_M`, `HOLD`), and hold
  that through gaps where tracks are up to 50 m apart for up to 2 km (`HOLD_M`, `HOLD_RUN_M`), and with the pack on
  out to 70 m (`steadyBeside` reach, `SPAN_M`). The tracks are separate pieces, so this is not E19.
- `fitGroups` (`map/lineBands.ts`) then makes one ribbon centred on the mean of its lines' tracks. Each occupied rail
  counts once in a line's mean "even when the two directions use separate pieces" (ui-map.md), so a line whose two
  ways are 40 m apart is centred 20 m off both of them. Lines move toward that middle by as much as a band pitch at
  the zoom in view needs; zoomed out a pitch is tens of metres, so the pull reaches tens of metres.
- Where the ribbon starts or ends (hold runs out, a 70 m split, a track joins) the line eases back to its track over
  `SMOOTH_M` (250 m), but the ease is cut short where the track turns 15 degrees within 20 m, down to
  `BAND_RAMP_M` = 30 m. Throats and station approaches turn, so a 20-60 m sideways move is done in 30 m: the jogs,
  jumps and kinks in all three screenshots. Zoomed in the pitch is small, the pull is near zero, the line sits on
  its track, which is why every case "looks right zoomed in".
- Root fault: the size of the sideways move (metres, grows as you zoom out) and the length of the ease that carries it
  (fixed 30-250 m on the ground) are set independently, so nothing keeps the drawn line's slope near the track's.

## Does T-7156 fix them? (its rule: pair strokes only up to 7 m apart, `PAIR_COVER_M`; spread never narrower than its rails; one end-fade rule)
- Case 1: no. Separate pieces 30-100 m apart; T-7156 only changes pairing inside one built piece and the spread floor.
- Case 2: mostly no. Possible small part: if yellow runs through an island-platform station on one piece (10-13 m
  double), T-7156 stops pairing it there. The jump itself is the ribbon ease. Test: does the up-and-back jump remain?
- Case 3: no. Red's two ways are separate pieces; the mean-of-rails pull and the 30 m cut ease are untouched.
- What T-7156's worker can check on this save after landing, every 0.5 zoom from 13 to 16: (1) her-9 spot, no near-
  vertical jog between the two yellow tracks; (2) her-11 spot, yellow enters the station without a hump; (3) her-13
  spot, red has no connector steeper than its tracks. Expect all three to stay: then file the task below.

## Proposed task (if T-7156 leaves them, as expected)
- Line: map-look. Priority: P2.
- Title: Lines ease off their tracks no steeper than the tracks themselves (9 words)
- Context: On Warsaw, zoomed out, ribbons pull lines tens of metres toward lines on separate tracks, then snap back over
  30 m where the track turns, so lines jog, hump and kink. Zoomed in they sit right. Not pair strokes; T-7156 doesn't touch it. (45 words)
- Goal: Zoomed out, a line never leaves or rejoins its track at a sharp angle; any sideways move eases gently. (19 words)
- Simplest model (one rule): a line's sideways shift from its own track changes along the track by at most a fixed
  slope (say 1 m per 6 m); an ease that cannot fit that slope before the track parts or turns shrinks the shift
  instead (the line stays nearer its own track), never the ease. This replaces the 15-degree cut and `BAND_RAMP_M`
  floor with one invariant on the drawn line. A second candidate, smaller but narrower: don't count a line's two ways
  on separate pieces in one mean when they are further apart than a band pitch at z15 (fixes case 3 only).
