# T-8759: the red I8 banner on ttcm's New York save

**Close it, harmless. No code changes, and the rails stay as they are.** Close it after T-8757's browser run, which needs an open task for
this banner (below).

By the straight-lines agent, 2027-01-01. Nothing was run but the sim, on copies in memory: `artifacts/trainworld/scratch/stray-lines/`
`i8.mjs`, `i8b.mjs`, `i8c.mjs`, with 0.6's sim from `.tw-trees/rel06`.

## What it is

I8 (`sim/src/track/invariants.rs` `push_end_breaks`) asks whether a rail a station pushes sideways shifts all at once where the push stops.
On this save it is right: the rails do jump. It is no false alarm of T-8365's kind, where the push stops at the platform's own end.

| Place | Station | What is stored |
|---|---|---|
| piece 938, track 0, at 131 m of 136 m | Queens Plaza (1112), platform on piece 892 | two 3 m pushes, the first stopping with no curve: 3.00 m sideways in the last 5 m |
| piece 1614, both tracks, at 500 m | 83rd St (1927) and White Oak Court (1989) | 83rd St's push is held open to 500 m, White Oak Court's closes before it: 3.00 m |

## An older version laid it

- The same game was shared in 0.5.2's time: `artifacts/trainworld/scratch/t8190/saves/boston-3jez86gn.save`, save level 118 (ttcm's is 139).
  It opens in 0.6 with the same places, pieces, lengths and jumps. T-8179's builder found both there on 12-29 (`notes/T-8179.md`,
  "Rails that jump inside a piece"). Which edit left them isn't known.
- 0.6 has the changes of T-8179, T-8235 and T-8365 (`c7e4d5d49` and `57ad2a810` are in `4728fa1f8`). None moves anything on load, on purpose.

## 0.6 doesn't make it, as far as these trials show

| Edit in 0.6, with cash, same result on both saves | Result |
|---|---|
| 83rd St or White Oak Court 20 m shorter or longer | goes through, piece 1614's jump is gone and stays gone back at 200 m |
| Queens Plaza to 140, 160 or 180 m | refused, `Crossing`. Nothing changes |
| Queens Plaza to 220 m | refused, `NoRoomToSpread`. Nothing changes |

T-8179 worked Queens Plaza out again with its own code: one push that closes before piece 938, no jump. I8 also runs after every edit in dev
builds and in the track tests, without the exemption for opening, so a new one would show where it is made.

## Why leave it

- **Straightening on load moves built track.** At Queens Plaza the curve worked out today puts rails across others less than a level apart:
  that is why 0.6 refuses 180 m (`notes/T-8235.md`, R11). Built track staying put comes before looks.
- **Little to see.** Piece 938 is in tunnel there, 24 m down, and the jump is 3 m. Piece 1614 mends itself at the next edit of either station.
- **One game.** T-8365's scan of 54 other players' saves names only this game, and nobody has reported the kink.

## Why the check stays too

Letting these through on opening needs a rule that tells an old jump from a new one. The save level can't: this game has been saved again at 139.
Dropping the look inside a piece on opening would also hide a jump that 0.6 made in a player's game, where the check is off. The banner is in
dev builds only.

## What to do

1. T-8757's run on this save takes `--banner-task T-8759` (`notes/T-8757-plan.md`), and `openTask` in `checks/twpaths.mjs` accepts an open task
   only. Close T-8759 after that run.
2. Open it again if I8 names a jump inside a piece on a second player's game, or after an edit in 0.6 or later.

**Known cost:** in this game 0.6 refuses all four other lengths tried at Queens Plaza. Before T-8235 it could be made shorter, but not longer again.
