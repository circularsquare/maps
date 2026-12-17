**Edit speed architecture review (read-only; nothing edited or run, so no plan file was written)**

**Short answer**
1. Half the work is converging and is the right approach: making each step cost what the edit touched. Keep it; 5 landings are left on its list.
2. The other half (later clicks, T-4442) hit its number by reordering and slicing work: Asia later clicks 352 to 73 ms, all under 100. Each step uncovered the next thing in the queue. Stop it here.
3. The method has a blind spot: it only sees waits the bench clicks through and the timer names. On 12-16 it was taking 14 ms off Asia clicks while her North America save had an unnamed 5-6 s block.
4. The complexity she senses is real, but most of it is three weeks old and on the page, which keeps three partial copies of "edits not drawn yet". T-6766 is a bug of exactly that. Redo that part simpler, in about 3-4 landings.
5. Queue: T-6767 first as planned, T-6764 as planned but last, T-6766 reshaped. No pause for a big redesign.

**1. Is it converging?**
- From notes/landings.jsonl, 12-12 to 12-16 (no edit-speed landing on 12-10 or 12-11): 36 archive entries, 26 with code, 8 closed without code by their own stop rules, 2 bench fixes.
- Lines: 4,074 added, 1,871 removed, net about +2,200. No landing removed more than it added. I could not confirm whether test lines are counted.
- The "goal P1 still untrue" list went from 12 holding tasks (T-6556, 12-15) to 9 (T-6763, 12-16), while 16 new edit-speed tasks were filed. That is about one new task per landing.
- Scoping landings take big single steps:
  - T-6657: a click's retry of broken lines, 83 to 1 ms.
  - T-6557: money refresh, 91.5 to 1.5 ms.
  - T-6562: hover, 20-46 to 0.6-5 ms.
  - T-6342: Belgrade stop click, 16-22 s to 0.7-1.5 s.
- The later-click chain takes shrinking steps: 352 to 207 (T-6717), 314 to 256 (T-6713), 145 to 87 (T-6760), 87 to 73 (T-6763).
- Each chain landing is small (20-111 lines) but adds a rule to the worker's queue:
  - T-6713 needed a deadlock exception found mid-build.
  - T-6763 depends on the browser running input before a zero-delay timer.
  - T-6760 adds a store of line fingerprints that is valid only while two other values are unchanged.

**2. The simplest model, and how far master is**
- **One numbered change per edit.** The model already lists what each edit changed. That list, stamped with the edit's number, becomes the one answer. The page keeps one table of pieces that the map, the tools and the panels all read.
- **Numbers, not arrival order.** Every worker message says "holds edits up to n". A stand-in is dropped when a state numbered at or past its edit arrives.
- **Slow work is background, keyed by that number.** Trains, rows, trips, the demand snapshot and the autosave run after an edit in short slices. They are thrown away if a newer edit landed, and never run ahead of a click.

Distance from master:
- **Sim: close.** Five landings are left (T-6558, T-6560, T-6565, T-6566, T-6567), 70-120 minutes each by the tasks' own estimates.
- **Worker queue: on the edge.** One thread does edits and all derived work, so slicing is needed under any model. Numbers would remove the "finish the whole follow-up before answering" class (34 of 58 message kinds) and the hold, carry and stand-aside cases. I would not start here.
- **Page: farthest.** One edit reaches the page as up to five things: a guess, the worker's word, a patch on the tools' map, patched rows, then full rows and network.
  - They sit in three stores cleared by arrival order, with five time-outs as backstops (15 s, 120 s, 30 s, 30 s, 5 s).
  - One step matches pieces to drawn track by distance (within 1.5 m at 9 points).
  - Fix in about 3-4 landings of roughly 110 minutes each: (a) edit numbers on every message, (b) stand-ins keep their own points until a numbered state holds them, (c) tools pick on the table the map draws, (d) delete the rest.

**3. What the model would let us delete**
- The tools' second map and its distance matching (clickMap.ts, 244 lines).
- The patch log and patched world in clockClient.ts.
- In pending.ts: the "edits out" list, arming by arrival order, and four time-outs. Also the 5 s click wait in toolWait.ts.
- Candidates once the answer carries the change: the page's guess (editGuess.ts) and the worker's word (clockWord*.ts). Both date from 11-23 to 11-25 (T-4145, T-4170, T-4214).
- This week's seven scheduling landings add only about 390 lines together, and the model deletes little of them.
- On the edge: the fingerprint caches (T-6701, T-6750, T-6760). They go only if the sim says which lines' rows changed. Today it fingerprints about 45 readings plus every drawn row per line. T-6760's plan rejected marking it at each writer, and I can't say that was wrong.

**4. The queued tasks**
- **T-6767: go ahead now, as planned (measure first).** About 4.5 of the station click's 5.1 s wait (90%) has no name.
  - From the code, three whole-save jobs start at a pause on the clicks' own thread: the autosave (1.5 s after the last edit once something was paid for), the whole crash copy, and the demand snapshot (0.5 s quiet).
  - The autosave is started untimed, which is why nothing names it. Measure all three.
- **T-6764: go ahead as planned, last.** It is the simple model in small: use the stored answer instead of working it out 12 times. It needs no design round.
  - Its note says the cost grows with the lines on the hovered piece, not with the save.
  - T-6763 already took it out from in front of clicks. The gain left is the ghost's colour about 22 ms sooner on the Asia trunk.
- **T-6766: reshape.** Keeping the track's own points from the click is right.
  - The rest of the planned fix adds a content check beside the arrival-order rule in two stores, without knowing which store dropped the track.
  - Instead: T-6767 first (most of the 15 s is that block), then one logging run on her save to name the trigger, then build it as landings (a) and (b) above.
- **T-4442 and T-6750: close on T-6763's numbers** (median 73, max 91 ms).
- **T-6558 (one edit timed at three save sizes): move up.** Add "a click 2 s after a pause" to it and to edit_bench, so pause-time work shows.

**Where in the code (reference only)**
- Arrival order as the rule: app/src/game/pending.ts:3-6 and :424-449, app/src/map/clickMap.ts:66-74, app/src/workers/clockClient.ts:1019-1022.
- Backstop time-outs: pending.ts:102, :105, :109, :477 and app/src/map/toolWait.ts:27.
- Distance matching: clickMap.ts:147-214.
- Queue classes: app/src/workers/clockFollowUpOrder.ts:36-106.
- T-6713's exception and extra hop: clockFollowUp.ts:61, clockState.ts:425-436, clock.worker.ts:212-214.
- Pause-time jobs: clock.worker.ts:505-518 (untimed autosave at :515), clockPanic.ts:129-135, clockSaveOpen.ts:39-46, slots.ts:556-579.
- Fingerprints: sim/src/track/wasm/touched.rs:93-126.
- Stored line check: sim/src/track/net/derive.rs:347, already saved and restored at wasm/edits.rs:1258-1266.

VERDICT: PASS (scoping work to what the edit touched: finish the remaining 5 landings)
VERDICT: PASS (later-click chain as landed; no further landings of this kind)
VERDICT: PASS (T-6767 as planned; T-6764 as planned, low priority)
VERDICT: FAIL - redo simpler: (T-6766 as planned, and the page's three stores) one table of pieces on the page, updated by numbered changes from the worker, with stand-ins dropped by edit number instead of arrival order

**For you**

Questions (for Anita)
- Stop the later-click work and close T-4442 and T-6750? Asia later clicks are all under 100 ms (median 73, max 91). I'd close both.
- Reshape T-6766 into the first of 3-4 landings (about 110 minutes each) that give the page one numbered table, in place of the patch in its diagnosis? I'd say yes, after T-6767.
- Move T-6558 (the save-size guard) up and add a click-after-a-pause case? I'd do it right after T-6767.

Check
- The landing counts (26 with code, +4,074 / -1,871 lines) are read from notes/landings.jsonl; whether they include test lines is unconfirmed.
