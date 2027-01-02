# T-7628: graphics lost "right after opening the leaderboard" (0.6)
By reading only, 2027-01-01, on `.tw-trees/rel06` (4728fa1f8) and master. No game run. *Memory* marks what I recall of Chrome, not looked up.
Report: Discord, 20:01 (clock running, "no issues before then") and 21:43 ("tried while it was paused; still doesnt work").

**In short:** the leaderboard is a list of text with small flags. It makes no WebGL context and changes nothing the map draws. So it is
probably not the cause by itself. What is left is chance on a computer that loses graphics anyway, or this graphics card failing when a window lies over the map.

## 1. What opening it does
Trophy in the Cities tab (`LeaderboardButton`) -> `boardsOpen` -> `Modal` -> `showModal()` -> two small requests -> up to 51 rows.

| | Leaderboard | Community (its head button) |
|---|---|---|
| WebGL contexts made | 0 | 0 |
| Canvases | 0 | 12 small 2D ones a page, 1 large when a network is opened |
| Pictures | a flag per row that has one: SVG at 16x12 px; 7 of the files are over 50 KB, the largest 182 KB (rs.svg) | the same flags |
| Readbacks, large textures, map redraw or resize | none: only the achievement toasts and the tool notes read `boardsOpen` | none |

- **Live contexts in a game: 3** (base map, network, trips). The start menu's logo is a fourth and is let go, as are the test contexts. About 16 are allowed (*memory*).
- **New to the graphics card when it opens:** the browser lays a see-through dark sheet (28%) and the window over the three map canvases. Every window
  made with `Modal` does this (Saved games, Account, Schedule, Settings' sheets), so it isn't the leaderboard's own.
- **Master:** the leaderboard, Community, `Modal`, the flags and the trips canvas are the same files. Nothing there would change this.
## 2. The crash counts (read 20:26)
- They can't separate it. A line has the place, the step and "big", never the window.
- 0.6, lost while in a game: 11 on computers in 3,604 plays (all devices), 3.1 per 1,000; 1 on phones. If opening the leaderboard did this on most computers, there
  would be far more (a judgement: how often it is opened isn't counted). The first loss may be one of the 11; the 21:43 one is after the file was read.
- **One field:** the open window's name from a fixed list (`window leaderboard`, `window none`), beside `tool none` in the line kept at a loss
  (`runningLine`, game/diagnostics.ts). It goes only with a feedback report, and the privacy page covers that ("what the game was doing then", "which tool and settings you had on").
  In the daily counts it would need a few more words on the privacy page, and it splits rows (the server keeps 300 a day). I would leave it out there.
## 3. After the box
- **It comes at least 6 s after the loss** (`GRAPHICS_BACK_MS`, visible time only). So the loss can be from before the click on the trophy.
- **Back without a reload:** the code can do it. If the browser returns both watched canvases, the box goes and the clock resumes. But the box means a new context was
  just refused, so the browser has blocked the page or switched graphics off. Our Chromium notes say a block ends after about 2 minutes; whether the map then returns by itself is untested.
- **The advice** (reload from the browser's menu) is right for getting the map back; the game is saved first and opens one step lighter. It doesn't stop a repeat.
  On 0.6 computers 56 page starts were refused too, so a reload doesn't always do it.
- **A fault, certain from the code:** the box is an ordinary element and an open window is a native modal above everything. With the leaderboard open, the box sits behind it,
  Submit feedback can't be clicked, and Esc is blocked (`blockKeysOutside`), so only the window's close button or a click outside works. The picture has no dark sheet: the window was closed by then.
## 4. Causes, ranked (the shares are guesses)

| Cause | For | Against | Tell apart |
|---|---|---|---|
| A. The same losses as everyone's, near the click by chance (60%) | nothing in the leaderboard touches the map; 6 s delay; about 10 others on 0.6 | two tries, "no issues before" | the loss line: seconds after opening, card, network changed when |
| B. This card or driver fails when a window covers the map (25%) | would repeat, paused or not | every window does it, since October; no other such report known to me | open Saved games: lost too = B |
| C. Drawing the flags (10%) | the one thing special to it | flags since November, tiny | Saved games fine, leaderboard loses it = C |
| D. Too many contexts | - | 3 live; *memory*: dropping the oldest wouldn't make new ones refused | ruled out |

"Still doesnt work" can also mean the map never came back, which fits A. Cheapest step: look for a 0.6 feedback report from that evening with "graphics lost" in it, or ask
the player three things: does it happen each time after a reload, does Saved games do it too, and please press Submit feedback in the box.
## 5. Tasks
1. **Say which window was open when graphics are lost.** Context: section 2. Goal: the kept loss line names the open window or none, so the next report settles A against B and C. No player text.
2. **Show the lost graphics box above open windows.** Context: section 3's fault, in every window. Goal: when the box comes, open windows close, and its button and keys work. Small, worth doing.
