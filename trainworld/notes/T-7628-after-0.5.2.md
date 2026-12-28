**In short:** The jump at start is almost all better counting. The lighter settings didn't help while running because they act only after a loss, and they don't touch what I now think is a main cause: after every load and most edits, the game briefly draws the whole network, not just the part in view. That began on 12-18, and undoing it costs no picture quality.

## 1. The jump at start
**Not shown to be real; the old figure was far too low.**
- **Read in code:** 0.5.1.1 counted a refused start only if the player opened the feedback form. 0.5.2 counts every one (`ui/LoadingScreen.tsx:30`, `game/account.ts:684`). The graphics test at start is unchanged (`map/webgl2.ts`).
- **Measured, computers:** 26 rows in 0.5.1.1, 234 in 0.5.2, 137 in 0.5.2.1. Each reload counts again, and a refused page adds no play, so "per 1,000 plays" isn't a share of players.
- **Measured, phones:** 7, 26, 16. The same counting change applies.
- **Browser's reasons, 0.5.2 and 0.5.2.1 (382 rows):** 171 "blocked after a loss", 169 "graphics disabled", 42 other.
- Many starts are the aftermath of a loss while running: 4 of the 10 feedback reports that carry a loss line came from a page then refused at start.

**What the player sees (read in code)**
- **At start:** a full-screen message says to reload, then close the browser, then turn on hardware acceleration. The only button is feedback. Nothing recovers by itself.
- **While running:** if the graphics return, play goes on. If not, after 6 s the game pauses with a notice, or saves and shows the full-screen message.

**Locked out: yes, some.**
- "Disabled" lasts until the browser or its settings change. The 12-27 note says the page has no part in it, but report 1798394989 lost graphics in play and was then "Disabled" at the next start.
- "Blocked" should clear when the player reloads (from our notes on Chromium, untested). 171 such rows suggest it often doesn't go smoothly.
- The counts can't say how many people this is.

## 2. Why the change for running losses didn't help
**It assumed** a loss comes from too much memory or picture quality, and repeats on the same save. So it waits for one loss, then lowers map quality and cores, then drops intercity trips, then all trips.

| Computers, running | 0.5.1.1 | 0.5.2 | 0.5.2.1 |
|---|---|---|---|
| All losses | 194 | 98 | 103 |
| Step 0 (nothing lowered yet) | - | 78 | 69 |
| Step 1 / 2 / 3 | - | 12 / 6 / 2 | 19 / 10 / 5 |

- **Step 0 alone is 5.2 per 1,000**, so the goal of 4 was out of reach even if every later step worked.
- **7 losses came at step 3**, with no trips calculated and the lowest map quality.
- 6.3 against 8.1 is within chance. Together they are 7.1, the same as 0.5.1.1.
- 107 of the 201 came while trips were being calculated, 83 in other play, 11 on the menu.

**What it missed**
- **Read in code:** until 12-18 the game worked out which track is in view before drawing. Commit 4e4f9de9e (T-6946, against stutter) moved that to after the first draw, "drawn unculled meanwhile" (`map/rendererStrokes.ts:515`, `:533`, `:575`). It happens after a load, after most edits (`:888`) and when lost graphics return (`renderer.ts:1318`). No lighter step changes it.
- **Measured:** three reports came from a page that had itself lost graphics. Their last redraw had 1.2, 5.1 and 8.0 million pieces. The other 21 reports with that figure have at most 116,000.
- In two of the three, graphics came back and were lost again, and that big draw was the last before the final loss. In the third, it may be a result of the loss.
- **Measured:** beta releases before the change had 0.7 to 2.2 losses per 1,000; every release since has 3.0 to 12.8. The betas had few plays, and much else changed.
- **Guessed:** weak graphics chips take too long on that draw and get reset. About 65% that this is a main cause.

**What the counts can't tell:** how many players, which graphics card, whether the browser had lost graphics before (step 0 is not "first loss"), or what was drawn just before.

## 3. The one thing to do next
**Work out what is in view before the first draw again, as 0.4.7.4 and 0.5.0.2 did.**
- **Change:** in `pickStrokes`, build the view boxes at once when a set has none. Keep the rest of T-6946 as it is.
- **With it:** add one word to the counted loss line when the last redraw was over a million pieces. If the rate doesn't fall, that word says whether this idea is wrong.
- **Picture quality:** no cost.
- **Speed:** about 6 to 16 ms on a big save after a load or edit (an older note's figure, not re-measured). That returns a little of the stutter T-6946 removed.
- **Not covered:** zoomed out with the whole network in view, the full set is still drawn until its simplified copy is ready. 0.4.7.4 did that too.
- **Judge it** two days after release: running losses on computers, goal 4 per 1,000.

**Worth doing: yes, because it is small.** It touches about 100 losses a day among roughly 4,800 browsers, so at most 2% of a day's players. Those players lose the map mid-game, and some then can't get back in. I would not add more lighter steps or lower everyone's quality.

I ran nothing in the game. Besides reading files, I used read-only git and one read of `playtime.json`.

VERDICT: FAIL - redo simpler: work out what is in view before drawing, instead of drawing everything and lowering settings after a loss.
