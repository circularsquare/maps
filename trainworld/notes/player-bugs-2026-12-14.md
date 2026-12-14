# Four player bugs, 12-14
Read only: code, the six inbox threads and their pictures. Nothing built or run, so no cause here is reproduced. [G] marks a guess.
Beta 0.5.0.1 = 11098d8e5 (no tag; as in notes/sikora-2026-12-14.md). Live = tag v0.4.7.4. Master = cf29c2456.
Worker paths are under `app/src/workers/`, sim paths under `sim/src/track/`.

## A. The train simulation stops (beta, 1797163198-ee8ecdff and 1797236764-1e07a476)
**A real fault, new. The Rust error behind it is not known, because our own report overwrites it.**
- Both threads say "track model down after a panic; last error ... recursive use of an object". So the simulation's code crashed, the
  automatic repair gave up, and only a page reload helps. Japanese: 105 lines, 8 GB Mac. Chinese: 282 lines, 32 GB PC.
- The last trips came about 3 minutes after the page opened in both (page open 20 min, trips 1020 s ago; 5 min, 147 s).
- The Japanese player was editing track round a merge whose directions disagree; the edit failed too. Picture: a new single ending
  at the junction west of Otsuki, three Iida lines stopped. Anita's 12-13 reply blamed big saves; nothing in the report shows that.
- 2 of the 23 reports sent from 0.5.0.1 have it. None of the other 21 shows a crash.
**Why the cause is missing.** After the stop, every queued message still runs `pumpBlocks` (clock.worker.ts:219 in the beta;
clockGround.ts:288), which calls the dead model and throws "recursive use". That goes out as a plain error, and clockClient.ts:1078 puts
it over the real text set at :1083. Download diagnostics keeps 10 errors (diagnosticsExport.ts:7), so it fills with the same line.
Same on master. The wording fits this path exactly; that it was this path and no other late call is [G].
**Every way it can stop** (clockPanic.ts, the same code in the beta and on master):
1. A 4th crash within a minute, or a 9th since the page opened (:37-38, :295). The count of 9 never resets.
   - The player repeats a click that crashes: each is undone, the 4th stops the game.
   - Track ghosts: each queued preview that crashes counts, so hovering one bad spot can use up all four with no click.
   - A crash in something the page asks for again after each repair (an open panel, the hour's trips, the money tick) repeats by itself.
2. The repair itself fails (:299), which stops the game on the first crash: the kept copy crashes or won't load (:238), the second
   open after a failed replay does (:246), the replayed edits' train work does (`settleOwedNow`, :281), or building the first
   state does (`restart`, :282).
3. Memory runs out. The repair leaves the old model's memory in place (:169-172) and builds a second one beside it, so a big save
   can fail there. No sign of it here, and 32 GB doesn't rule it out: the limit is the 4 GB a WASM module can have.
4. A crash while a game opens (clock.worker.ts:409). Not these two: both games were running.
- Not a stop, but the same root: a crash in an edit's follow-up runs a second time before it is caught (clockFollowUp.ts `pump`).
**Where the crash may be** [G]. I listed the 186 places in the beta's track code that can stop on a bad value and read about 40 near
edits and stopped lines. None is provably reachable. The likeliest family is the one behind T-4519 and T-5466: something reads a line
whose track was just removed, before its trains are worked out again. `Run::along` (`service.rs:259`, master :287) still looks a length up with no check there
(T-5466 guarded its two neighbors). Master widens that window: since c8743c214 (12-14) stop and route edits answer first too.
The last recorded fuzz run on real saves is 11-29 (T-4519), before most of 0.5's track work.
**"Interrupted" while trains run.** A line's status comes with the state, its trains with the trips after it. If the crash lands between
them, the map keeps the old trains on a line already marked stopped. The line may really have stopped (the edit broke it). [G], but
it fits: a line that stops normally loses its trains at once (`service/eras.rs:252`).
**Fix**: first keep the real error (about 25 min), then fuzz master (about 60), then stop ghosts using up the repairs (about 40).
Not covered by TASKS.md or repeats.md. Reach: every beta player who edits; how often is unknown.

## B. Fares change by themselves (live, 1797217735-48eb6fe1; group g273 with 1796958654-b5b9df74)
- **Real fault, live only, fixed on master. A repeat**: T-5634, T-6286 (notes/T-6286-diag.md has the full reading).
- Live saves each line's own fare multiple under its old number, but a save renumbers lines with no gaps (clock.worker.ts:69 at
  v0.4.7.4, `fares: { ...fares }`). After any line is deleted, each later line opens with another line's multiple.
- Live also deletes hidden helper lines when track near a four-track line is edited, so players who deleted nothing get it too.
- "When routes meet at a station" [G]: I found no rule that mixes two lines' fares at a station. The player edits where lines meet.
- Master: `savedLineRecords` (clockEdits.ts:102), from 99bb00949, 11-29. Shifted fares in a save can't be repaired.
- Reach: every live player with own line fares who deletes a line or edits four-track. No new work, unless live gets a 0.4.7.5 (about 45 min).

## C. Three or four trains at a two-platform terminal (live, 1797156036-86532750)
- **A known limit of the drawing, not the player's guess.** Lines arriving on the same track share one list of platforms, and each train
  takes the one that frees first (`map/terminalBays.ts` `assignBays`, key at `terminalEnds`). Same on master.
- When both are taken, the train is still given one, and the map holds it outside (`map/trainGuard.ts` `holdForPlaces`). Past 20 minutes
  late (`LAG_MAX` 1200 s) it is let through, over the train standing there. Two lines that together bring more than the terminal
  turns (30 trains/h) get there [G: their trains per hour aren't in the report].
- The picture is paused: the third train's nose is at the platform's edge, so it may be a held train drawn too close. [G]
- Riders and money are unaffected: the timetable charges the wait as an average. Reach: busy shared terminals, live and beta.
- Nearest task: T-5456 (P3, terminals redesigned after 0.5). Add this report to it; no small fix is sound, since holding longer only
  grows the queue.

## D. Two beta reports
**"Space trains evenly with other lines" (1797098113-4c83f605, v0.5).** Probably a rule the player didn't see. The box moves only the
ticked line's trains, at most 6 minutes each, never ones moved manually (`gap_pass/auto.rs:15`). In the picture the E1 trains do sit
between East trains at Sheung Shui (13:48, 13:51, 13:53), but East's own gaps stay 3 to 5 minutes. Ticking it on both lines moves both.
Whether it was ticked can't be seen. Unchanged on master, not in TASKS.md. Reach: anyone who ticks one line. No task on one report.
**"No room for a turnback crossover" at Chongqing North (1797187738-b528bf0c, 0.5.0.1).** Real fault, most likely fixed on master. The station
has 4 tracks that close to 2, and the player's crossover is past that point. The beta's search stopped where the track count
changes; master looks past it (c88eeaf64, T-6313; fc9a6a935, T-6323; both 12-13, after the beta). Not tried on this shape. [G] on distance:
it is far out. Reach: any beta line ending at a station wider than its track. Check it once on 8800.
