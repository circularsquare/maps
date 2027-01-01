# T-8285: one old line still stops after converting

January 1. **Already fixed. Recommendation: close it, no code.** C06 L415 runs after loading on today's master.

**Checked once**, with the track model of 8800's folder (`app/src/wasm/track`, built January 1 00:34, sim tree ea968375c), opening the save the way `tools/old-save-survey.mjs` does
(`artifacts/trainworld/scratch/t8633p/probe.mjs C06`, log `C06.log`):

| | 12-23 survey | today |
|---|---|---|
| L415 (Hamakaze, at 34.70261, 135.49574) | stopped, `LinePath` | runs: 264 km, 4 trains, a round trip of 26,472 s, no issue |
| broken lines in the save | | 0 of 433 (432 run; the other one is not broken) |
| load | 182 to 235 s (different builds and days) | 132 s, one core of a busy computer |

Save: `artifacts/trainworld/scratch/t7363/community/y335gxqu-r1.save`, level 41 (0.4).

**Why.** The route search gave up at 200,000 steps (`CYCLE_SETTLE_MAX`, `params.rs`), and T-7506 had found that 8 times that was enough. On December 24, T-7618 (8409dc2c1)
reworked the search and set the limit to 3,600,000, for every search. So the plan's landing 2 part C (a higher limit only while loading) has nothing left to do.
[The limit and the commit: read. That this commit is the one that mended it: likely, not traced.]

**What a player sees.** The one player with this save gets the line running, and the update card has no stopped line to name. Nothing changes for anyone else.

**The rule:** goal Saves 1, old saves keep their lines running. It holds here. No rule row or doc changes.

**Does it cost other saves?** The task's goal allows it only if other saves pay nothing. There is no extra cost to weigh: the higher limit has been on master since December 24 for its own
reasons, and this task adds nothing.

**What the check leaves out.** The survey's way of opening a save has no water, terrain or street speeds, and no riders. In the game the times differ a little.
Whether a route exists was judged the same way on December 23, when it stopped, so the comparison is fair. I did not open it in the game.
Its way back was expected to be about twice its way out. I did not measure the two ways apart.

**To tidy when closing** (orchestrator's files, not edited here):
- `notes/old-saves-0.5.md`, cause 13: "left: a higher step limit..." becomes "runs since T-7618 (8409dc2c1), checked January 1".
- `TASKS.md` T-8285: close as done by T-7618.
- No changelog line: the December 24 change was not made for this, and it is one line in one save.

**January 1:** nothing to land.

## Production files

None: no change is needed.
