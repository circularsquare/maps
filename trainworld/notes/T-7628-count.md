# T-7628: lost map graphics counted on 0.5.1.1

By reading and counting, 2026-12-25. No game run, no code changed. Code read at the live build's commit (d85d89fc7), 0.5.1's (f6be01da7) and master.
Counts: `artifacts/trainworld/scratch/orchestrator/crash7628/2026-12-25/`, scripts in `artifacts/trainworld/scratch/t7628-count/`
(`count.py`, `browsers.py`, `reports.py`). "Plays" are games opened on any device; the server doesn't split them by phone and computer.

## In short

- **The goal is not met on any fair count.** 0.5.1.1 has 98 losses in a running page on computers in 13,432 plays, 7.3 per 1,000. 4 per 1,000 would be 54.
- That is about a third below 0.5.1 (11.3). Why it fell isn't known.
- 64 of the 98 are a browser's first loss. Lighter settings after a loss can only remove the other 34, so by themselves they stop at about 4.8.
- Master already has the next step (T-7759, T-7765: a lighter map and half the cores after one loss, per save). I would add no other fix for 0.5.2, only one counting fix.

## 1. What makes a row

| Row | When | Per page load |
|---|---|---|
| graphics context refused (game or menu, ...) | The map's or the network's canvas lost its graphics, they were still gone after 6 s with the page in view, and a new test context was refused | one |
| graphics context lost (...) | The same, but the test context worked | one, shared with "refused" |
| graphics context refused (start, ...) | Refused before the game started, or lost while the page was starting | one |
| WebGL2 context refused (reason) | The same start refusal again, as a failed load | one more |

- "first": this browser has no stored refusal on this build. "again": an earlier page here was refused on this build. "lost" stores nothing.
- "game" includes the first trips calculation in 0.5.1.1. Master splits it.
- **A start refusal makes two rows.** `rate.py` counts both. On computers there are 11 "start" rows and 11 "WebGL2" rows, on phones 2 and 2.
- **Start refusals are mostly not counted.** The counter starts with the start menu or the dock, and a refused page has neither. It then starts only if the player opens
  the feedback form. Master is the same. So the real number is above 11, and a player stuck there can't be seen.

| Computers | 0.5.1 | 0.5.1.1 |
|---|---|---|
| Plays | 10,260 | 13,432 |
| Rows, as `rate.py` counts | 156 (15.2) | 120 (8.9) |
| Pages that lost or were refused | 136 (13.3) | 109 (8.1) |
| Of those, at the start | 20 | 11 |
| **In a running page** | **116 (11.3)** | **98 (7.3)** |
| First / again, running page | not recorded | 64 / 34 |

- 0.5.1 sent "lost" and "refused" separately, so up to 6 of its 136 could be the same page twice.
- **The 120 rows are 109 page loads and at most about 68 browsers** (64 + 4 "first"). A browser that keeps no storage, or a private window, is "first" every time, so there may be fewer.
  On 12-25 this build was played in 4,306 browsers.
- The drop in pages is 39%, with chance alone giving 21 to 53%. Repeats by the same browsers make the true range wider.

## 2. What "refused" means

- **Game and menu (98 of 109):** the map was up. The page had graphics, lost them, and was then refused.
- **Start (11):** the map never drew. The browser's reasons: blocked after a loss 3, graphics process switched off ("Disabled") 3, lost while starting 4, other 1.
- **In 8 of the 9 reports of a loss in a running game that give a reason, it is Chrome's block** ("Web page caused context loss and was blocked"). The ninth says "Failed to create a
  WebGL2 context". These are from our local copies of the reports, 0.5.0.5 and 0.5.1. The counts don't send the reason for losses in a running page.
- Our page can cause the block. "Disabled" or no hardware acceleration would hit any WebGL page, though repeated crashes can also end there.

**Why it goes straight to "refused".** Chromium's source (main, read today through a page summary):
- It blocks a site at two recorded losses, each kept for 2 minutes.
- A lost context is recorded one by one (`CommandBufferStub::OnParseError`, `GpuHostImpl::DidLoseContext`). A crash of the whole graphics process is recorded once.
- Once blocked, the canvas stops asking for its graphics back.

The game has three canvases. So one fault that takes all three may count as three losses and block the site at once, where a page with one canvas would get its graphics back.
That is an inference, not tested. It fits the reports: 5 of the 8 blocked ones had 3 lost and 0 restored, so they were blocked after a single round.

## 3. "Game, first": likely causes, in order

Between opening a game and this row our code makes no new WebGL context. It loads the network into the three canvases, draws, and calculates trips. Then a loss event, 6 s, one refused test.

1. **Graphics memory runs short on a device with little memory.** For: 10 of 12 reports have 4 or 8 GB, none of 13 players with 32 GB lost it (player-bugs-2026-12-24.md); the graphics process grew from
   429 to 530 MB from 0.4.7.4 to 0.5.1 (T-7628.md); the kept line layers can take 332 MB on a sharp screen (T-7628-platforms.md, worked out). Against: two had 16 GB, one had 4 lines. No report measures graphics memory.
2. **A burst of drawing work after an edit that the driver gives up on.** For: 4 of 9 came after a track, stop or platform change, one within seconds. Against: the two phones
   were in their first calculation. No frame times were recorded.
3. **The trip calculation takes the memory.** For: 5 of 9 were calculating. Against: so were 13 of 27 others with big networks, and 4 of 9 were not.
4. **Something else on the computer** (driver, another tab). It must happen to some, but doesn't explain the rise since 0.4.7.4.

Not known: which of 1 to 3 is the main one, and whether it is the same for all.

## 4. Older builds

- **0.4.7.4 (mxk13p4r) shows 0 because it never reported.** `crashCount.ts` isn't in tag v0.4.7.4, and the file has no row of any kind from a 0.4 build.
- **The rise is probably real all the same.** Feedback reports carry the loss count in both versions: 0 of 78 from 0.4.7.4 against 10 of 36 from 0.5.1. By how much can't be said.
- Within 0.5, pages per 1,000 plays on computers: 0.5 betas 0.7 to 3.3, 0.5.0.1 2.6, 0.5.0.5 13.0, 0.5.0.6 3.6, 0.5.1 13.3, 0.5.1.1 8.1. Reporting of lost graphics didn't change
  before 0.5.1.1. The betas had few players, so a few devices can move them a lot. 0.5.0.5 was as bad without 0.5.1's new line drawing.

## 5. The other rows

Per 1,000 plays, 0.5.1 to 0.5.1.1:

| Kind | Computers | Phones | Known? |
|---|---|---|---|
| Page died last time, out of memory | 65 to 63 rows, 6.3 to 4.7 | 693 to 850 rows, 67.5 to 63.3 | T-7717, T-7765: master opens the game lighter instead |
| Figures stopped, the clock worker didn't answer for 3 min | 78 to 89, 7.6 to 6.6 | 9 to 19, 0.9 to 1.4 | Counted since T-7172. No open task names it |
| Figures stopped, demand workers idle | 25 to 28, 2.4 to 2.1 | 0 to 3 | As above |
| **Clock worker start timed out (the game's files)** | **7 to 25, 0.7 to 1.9** | 12 to 14, 1.2 to 1.0 | Seen on 12-24, when it had not risen. No task |

- **Phones: 850 of 918 rows are the out of memory screen.** It is by far the biggest failure. A row is a page that found its last one dead and had nothing lighter to try. It means
  the tab vanished, not proven memory.
- **Worse than 0.5.1:** only the start timeouts on computers (chance about 1 in 100, and I compared several kinds). 22 of the 25 are from 12-25; 10 say "Fetch is aborted", which 0.5.1 never showed.
- `platformReach` unanswered went from 6 to 15 on computers. That can be chance (about 1 in 8).
- Phones have 24 pages with lost graphics on both builds. More are now "lost" (9 against 1) and fewer "refused".
- The server's limit of 300 different rows a day wasn't reached (105 on 12-25), so no rows are missing for that reason.

## 6. What to do

1. **Ship what master has, and count again.** It should cut the 34 repeats. If all went, 4.8 per 1,000 would be left, so the goal also needs fewer first losses. No change with evidence behind it
   does that today. Fewer canvases might, but that is a big rebuild on an untested guess.
2. **One small change for 0.5.2, the cheapest thing to record:** start the failure counter when the graphics screen comes up at page start, without waiting for the feedback form. Without it, "no player
   stuck in a loop" can't be judged. The "start" rows will rise with it, so judge the goal on "game", "calculating", "recalculating" and "menu" only.
3. **How to count:** only rows that begin "graphics context", without "start". Fix `rate.py` to do that. On master "step 0" is not the same as "first": the step belongs to a save.
4. Master's "calculating" and "recalculating" will show how much of "game" belongs to the trip calculation (cause 3). They won't separate causes 1 and 2.
