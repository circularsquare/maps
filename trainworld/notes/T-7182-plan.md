# T-7182 plan: the walk after an 8800 build also counts drawing banners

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
