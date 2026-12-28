# T-7182 plan: the walk after an 8800 build also counts drawing banners

**Call made mid-build, 12-28 14:50 (orchestrator, answering t7182's question 1):** Do the two runs yourself: they are the only proof this change has, and they are this task's own check. Tallinn once, then the three held saves once, 2 cores, claimed as the walk does, with the walk's output and state (changed.json included) going to artifacts/trainworld/scratch/t7182/, so the shared state stays as it is. If the walk has no way to send its output elsewhere, add one small option for it instead of writing to the shared folder. Report the banner counts and minutes per save. If the sandbox refuses a run, don't work around it: report it with Fate: left and I have it run. Yes on INDEX.md: update the walk's header and leave the generated file to master. Question: "T-7182 plan Done asks for Tallinn and three held walk runs but brief says no game runs, shared artifacts read-only, and walk writes shared changed.json even without record. Should I leave walks and timings to landing (recommended), or authorize those two runs with a scratch output directory and 2 cores? INDEX.md says generated only, so I propose updating the walk header and leaving index regeneration to master."

**Call made mid-build, 12-28 15:00 (orchestrator, answering t7182's question 2):** Yes: use serveRelease, as the smoke does. One way of serving is better than a list of ignored errors. Let the held run you started finish and use its counts, then rerun Tallinn once to show it exits 0; the held saves again only if the change can alter their counts. 2 cores. Question: "Tallinn reads zero drawing banners and five shots but exits 1 on two /noritetsu/regions.json 404s, matching the two 404s in master walk changed.json. Held run started. The file exists under maps/noritetsu/dist. May I use existing serveRelease instead of serveStatic to mount that directory as smoke does and rerun the two checks once on two cores? I recommend this to meet plan Done without ignoring errors. Alternative leave these failures for master."

**Call made mid-build, 12-28 15:31 (orchestrator, to t7182):** Your two proof runs passed (run from outside while the computer was full), so nothing is left. Tallinn, 5 shots, 0 errors, no drawing banners, 37 s (artifacts/trainworld/scratch/t7182/tallinn2.log). Three held saves, 0 errors, 59 s: helsinki-day-121 none, boblovespi-489 none, sao-paulo-925 parted rails 5 and drawn gap 3, which is the known notch of T-8170 (held.log beside it). Gates ok at 15:16. Change no code: read those two logs, then file a short new report with these three results, your earlier list of changes, and Fate: done. The landing reads your newest report, and the old one still says these are left.

The first plan (a new runner of about 190 lines) failed its check; this is the simpler form that check describes. Read notes/T-7182-check.md first: it has the line numbers, the numbers and the reasons.

**Rule:** after an 8800 build that changed drawing, a held save with more drawing banners than the last run is reported to the orchestrator's inbox. The first run only records, and prints its counts.

## Step 0: why the walk has not run since 12-15
`checks/walk.mjs` keeps `checked` in artifacts/trainworld/walk/state.json at 12-15, with hundreds of watched files changed since. The check reads the cause as the "newer commit" guard (walk.mjs:53): 8800 builds pass a short hash, which never equals master's full hash, and master is nearly always ahead. Confirm it by reading and with `git rev-parse`, and say how the 12-15 run got past it if the code shows it. Then delete the guard; the one hour cooldown stays. If the cause is another one, fix that and say so.

## Steps, all in checks/walk.mjs
1. `invariants: 1` in the page's query, so the sweep runs on its port.
2. Two or three held saves without cameras: helsinki-day-121, boblovespi-489, sao-paulo-925.
3. After a save's shots, wait for the sweep (no signal says it is done: bound the wait by the line count, 5 lines a second, plus a margin for the layout), then read `window.tw.invariants()`.
4. Keep the count per save and cause in walk's state.json. One inbox message when a count rises, naming save, cause, old and new count and one place; one when a save fails to load.
5. `app/src/workers` joins `WATCH`.
6. Docs: checks/INDEX.md, docs/code-map.md and docs/orchestrator/publish.md where they describe the walk.

No app code, no new file, no player text, no changelog. The check for a line off its rails between two joins belongs to T-8185, not here.

## Production files
- `trainworld/checks/walk.mjs#*`

## Done
`node trainworld/checks/walk.mjs run --saves tallinn` passes in the tree, then one run on the three held saves with their counts and minutes in the report. Report how long the whole walk takes now against before: if the new part adds more than 3 minutes, keep the two smallest saves. Estimate 40 minutes.

**Stop rule:** if the page's sweep can't be read on those saves without app changes, stop and report.
