# The percent is back on the loading card over the map

**Call made mid-build, 12-29 12:55 (orchestrator, answering t8323's question 1):** One run is fine: log the original stage beside the new title at every percent, with the seconds each stage lasts and what the page is doing in it. If that run shows the first stage taking most of the wait, say so in the report with those seconds. If it does not explain her picture (17%, about 3 min left, still Loading...), you may do one second run; that is allowed over the budget. Question: "Draft step 6 asks for a big save trace before editing and step 5 for both cards after edits, but budget is one game run. I recommend tracing every shown percent on the one post-edit big save run, since history shows the same stage selector since Dec 20 and I can log the original stages alongside new titles. Or do you want a separate pre-edit trace?"

**Call made mid-build, 12-29 13:07 (orchestrator, answering t8323's question 2):** The computer is full (ten jobs wait), so keep your place instead of starting over: a new reload goes to the back of the queue. Leave the reload that is waiting now alone; past its timeout the game keeps loading, and the next play.mjs command waits for it (top of checks/play.mjs). Repeat a waiting command until it answers; an hour of waiting is fine and doesn't count against you. If your reload has really ended, start one with --cores 2, once. Use the wait for everything that needs no game: typecheck, gates, docs, the changelog line, your report's draft. Question: "Three play.mjs reload attempts before the probe timed out waiting for 3 free cores (60, 170, 170s). Need fresh Vite modules for the big save browser probe. Can you advise when room is available or refresh the hosted game for this tree? I would retry reload when the queue clears."

**Call made mid-build, 12-29 13:15 (orchestrator, to t8323):** The cause of her Loading... picture is found (from her recording, notes/T-8327-plan.md): the title stood 95 s (8.5 to 103.7 s) because it waits for the clock worker to hand over the network, while city data was already downloading and opening from 15 s on. So the first stage hides the later ones: name what is running (Loading city data) as soon as it runs, also before the network is handed over; Loading... alone only while nothing more specific runs. You need only a run that shows the titles, no separate trace.

**Call made mid-build, 12-29 13:31 (orchestrator, answering t8323's question 3):** The hosted game cannot be restarted inside a run. Leave the game check out: our game checker looks at it in a fresh build. Delete your probe, finish typecheck, unit tests and gates, and report, with a line on what the checker should see: at which moments the card over the map shows the percent and which step names, and that the card before the main menu still has only the bar. Question: "Hosted game on 6152 now reports failed after its initial core wait. Probe setup timed out waiting for fonts, then the retry reached stale Vite modules (new LoadingScreen imports loadPercent, Vite served old LoadBar without it). Please restart the hosted Vite or refresh modules and allow a probe rerun. No save opened yet. I recommend a fresh hosted game."

Anita, 12-29, about the card over the map (tram drawing, "Loading...", bar, "About 3 min left"): "wait why did we get rid of the % from this loading card..? i only wanted it removed for the one that shows while opening the page and waiting to enter the main menu."

1. 338535498 (T-8226) took the percent off every loading card. Put back exactly what it removed for the card over the map (`git show 338535498`: LoadingScreen.tsx, loading-card.css, ui-panels.md): same place, size and wording as before that commit.
2. The card that shows while the page opens, before the main menu, keeps the bar alone. "Loading..." with its dots stays on both.
3. One rule in the code for which card it is: the state the card already knows (a game is being opened, or the page itself), no second flag.
4. The hover "{pct}% loaded" goes from the card over the map only if it was not there before that commit; otherwise as it was.
5. Changelog: if T-8226 has a line in changelog/next.json about the percent, make it say the opening page only. Typecheck, gates, one screenshot of each card (light).

## Second part, hers, 12-29 12:58: "also wanna undo the change to just say "Loading..." rather than showing a more specific step"

What the code says today: the title is the stage in hand (`game/loadBar.ts` STAGE_TEXT): "Loading..." (the game itself, until its network reaches demand), "Loading city data", "Calculating trips", or "Converting save from v0.4". T-8226 only added the dots to the first. But in her picture (a big save, 17%, "About 3 min left") the title and the hover's step both say "Loading...".

6. First find out why: open the big player save (`checks/player-saves.json`), note the title at each percent, and read the history of loadBar.ts, loadBarCore.ts and loading.ts since 12-20 (T-7916, T-7945, T-7914, T-8206 are candidates). Does the first stage last much longer than it did, or do the later stages no longer show?
7. Then put back what was there: the title names the specific step wherever it did before. If the first stage really takes that long by itself, name what the page is doing from states the code already has, two or three names at most, reusing strings where one fits, in plain words ("Loading track"). New strings go in en.json and context.json; list each in the report. No bare "Loading..." while something more specific is known.
8. The card before the main menu keeps "Loading..." and the bar.
9. If the cause isn't the card (a stage that takes minutes for no reason), say so and stop there: that is its own task.

## Production files

- `trainworld/app/src/ui/LoadingScreen.tsx`
- `trainworld/app/src/ui/loading-card.css`
- `trainworld/app/index.html`
- `trainworld/app/src/game/loadBar.ts`
- `trainworld/app/src/game/loadBarCore.ts`
- `trainworld/app/src/game/loading.ts`
