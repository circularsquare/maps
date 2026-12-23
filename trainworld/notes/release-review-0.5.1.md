# Release review for 0.5.1 (2026-12-23)

Range: 85cf079ec (0.5.0.6) to 409f9a5a8. Up to 13:46 only notes, docs and changelog/next.json have landed since, so it covers
all code on master then. Code landing after 13:46 is not reviewed.

Nine Neon audits (medium), each finding then read against the code. Nothing was run: no build, test or browser.
Areas: old saves, drawing, track rules (60 commits), menus and accounts, money, release tools, then a second pass over
panels, edits and construction, and saves crossing versions.

The audits reported 11 findings: 1 to mend, 5 can wait, 5 thrown out. One more that can wait came from my own reading.

## Mend before the release

### 1. The main game's start menu will advertise the 0.5 beta
- Where: `app/src/ui/StartMenu.tsx`, `<BetaOptInRow />` (used near line 335); `checkBetaActive` in `app/src/ui/updates.ts`.
- What happens: 0.5.1 still has the row "0.5 beta is out, saves stay separate from 0.4" with the button "Try the 0.5 beta".
  It shows whenever `beta/beta.json` on the website says active, and the website copy says `{"active": true}`.
- Steps: push 0.5.1, open the main game before `deploy.py --retire-beta` has been pushed too (publish skill step 6, a
  separate later push), in a browser where the row was never closed. The button opens the older 0.5.0.6, which refuses any
  game already saved in 0.5.1.
- It would come back, still saying 0.5, when a later beta sets active to true.
- Sure: yes, from the code and the website copy's beta.json. No task holds it.
- Smallest fix: take `<BetaOptInRow />` out of the start menu. Without a code change: put the retired beta in the same
  website push as 0.5.1, but step 6 has the check on the live site come first.

## Can wait

### 2. deploy.py goes on when its data check fails
- Where: `tools/deploy.py`, the `verify(data_v, False, a.channel)` call after "verifying the data".
- The result is ignored: a failed check prints FAIL, then the push commands, and exits 0. Already so in 0.5.0.6.
- For tonight: read that part of the output for FAIL before pushing.
- Fix: exit when it returns false. Sure: yes.

### 3. A game already converted in the 0.5 beta misses this release's repairs for 0.4 lines
- Where: `sim/src/track/wasm/saves.rs` load; `one_way_old_loops`, `keep_leg_stops` and `mend_old_cycles` run only for
  saves from before the beta (levels up to 41, up to 73, under 94).
- Steps: open a 0.4 game in the beta, where a line stops; save; open that save in 0.5.1. The line stays stopped, and the update
  card doesn't show. Opening the 0.4 original in 0.5.1 does get the repairs, and the beta copied it, so it is still there.
- Exception: the split single track fix (5a175f954) does reach these saves.
- Sure: of the level limits, yes. How many players have such a line: unknown. Not in TASKS.md or the old-saves notes.
- Fix: none for this release. Letting the repairs run on beta saves risks changing loops a player set on purpose.

### 4. A quick second click can keep a copied line's lowered headway
- Where: `put_back_run`, `sim/src/track/world/history.rs`. It skips a line that is new since the run before it looks
  for the rate the player set in `set_rates`.
- Steps: copy a line onto full track, then make another edit while its trains are still being worked out.
- Sure: of the code, yes. The result is close to what slow clicks give, so few would notice.
- Fix: look in `set_rates` before skipping the line.

### 5. The lines of the last game stay in memory after opening an empty one
- Where: `askPlaces`, `app/src/workers/linePlaces.ts`: the early return for no lines doesn't clear `settled`.
- Only memory, until the first line is built. Sure: yes. Fix: `settled = undefined` before that return.

### 6. Headways lowered while opening a save may not be written back
- Where: `rebuild_service` in `sim/src/track/world/load.rs` clears `counts_lowered`; load can call it a second time through
  `resettle()` (`wasm/saves.rs`) after dropping an unused kept bus stop.
- Steps: a beta save with a line set above what full track fits and such a bus stop; open it and close without an edit.
  The next open lowers it again, to the same figure. Nothing is lost.
- Sure: yes from the code. Fix: keep the flag across `resettle()` in load.

### 7. A bus line on a full busway could be lowered before its street speeds arrive
- Where: `app/src/workers/clockGround.ts`, `masksForLoaded` runs after `load`, which has already lowered counts for good.
- Steps: a busway line on full track that passes through a zone holding none of its saved points, or whose street speeds failed
  to download the first time.
- Sure: of the order, yes. Whether the speeds differ enough to lower anything: not shown. Rare.
- Fix: leave bus lines out of the lowering until the street speeds are in.

## Lines in release-findings.md
All three can wait. T-7345: `paste` in `wasm/copy.rs` never calls `mark_laid_crossovers`, so it still holds, only for
track copied before 0.5.0.4. T-7316 (four small ones) and T-7360 (a test) are not visible to players; I did not recheck them.

## Thrown out
- **"A running line refuses a crossover drawn and constructed on its track" (rated serious).** It needs a two-way line that
  is running with no stored return. `check_route_with` (`net/validate.rs`) marks such a line broken, and load fills in or
  breaks every one, so only one-way loops lack a return. The `cycle_s` table it is about looks to have no use left: a cleanup.
- **Old side joins dropped for saves in the oldest map frame.** Those saves are older than side joins, so none has any.
- **A 0.4 clip pasted in 0.5.1 loses its two-way lines.** `paste` does not fill in returns, but it was the same in 0.5.0.6
  and needs a clip kept since 0.4. Read, not run.
- **The update card can show twice for a 0.4 account game.** Same in 0.5.0.6; no data lost.
- **The update card leaves out some lines that got free crossovers** (`relay_load_lines`, `wasm/mend.rs`). True, same in
  0.5.0.6, only the card's count.

## After 13:46
Six code commits, 7dbb43112 to d5894afcc, read together. Nothing was run. **Nothing to mend.**

- **Finding 1 is gone** (e5c63cb30). The row, its fetch of `beta.json` and its texts are out. The links left to the other
  channel show only in the beta and go to the main game.
- **Opening a save** (7f94bf25b, c8a82cfe5) goes as before. `restart` differs only for a side switch (Traffic's widths stay)
  and for a 0.4 game viewed from Community (its changes are listed). Neither changes what is read or written. A side switch
  still reports "rebuilt", so everything that tests for that behaves as it did.
- **The 0.4 to 0.5 card**: the same for a player's own games. A Community view gets the list without the station question.
  Save and Calculate trips write the current level, so it doesn't come back.
- **Traffic widths**: a load or a repair drops the old ones before the new game's stamp is set; widths posted under an old
  stamp are dropped by the worker and sent again. No stop list I followed gives a bad array length. Worst case: plain lines
  until trips are calculated.
- **Station circles** (d5894afcc): a click before the exact kind is in goes to the worker as any click; if refused, the circle
  goes back. Ports and BRT stations are refused at once, by the simulation's own rule.
- **The wait for a right click** can't spin: every round waits for a worker answer or a timer, and it ends when the line
  changes, editing stops or there is no worker. If stop clicks go unanswered for 10 s it asks anyway.
- 7dbb43112 and ca05d6c56 are text and layout only.

Can wait: a pointer resting 0.6 s on one of the line's stops starts the loop question, and a click made while it is worked out
waits for it (3-4 s measured on Asahikawa, notes/T-7575.md). Before, the question was asked after every change.
Not judged by reading: how the circles and widths look, real waits on big saves, and touch.
