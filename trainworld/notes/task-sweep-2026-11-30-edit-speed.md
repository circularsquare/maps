# Task sweep: edit speed (agent edit-sweep, 2026-11-30)

Her question (11-30): "how can there possibly be this many tasks related to edit speed? is this right?" Read the code each
task names, notes/edit-ledger.jsonl, notes/perf-ledger.jsonl and the task notes; no benchmarks or game runs. Applied the rule
agreed 11-30: an open task's Goal says what the rest gives a player, or it closes.

## For Anita

- Why so many: 101 edit-speed tasks are archived since 11-16, 32 of them closed without code (folded or measured away).
  The open ones were mostly stages of one plan (T-4267, 11-27: 31 one-hour stages so no step of an edit grows with the
  save), each filed as its own task, plus review findings and stage leftovers filed separately. Many were 5-10% of one wait.
- Now 8 are open (13 closed today: 6 folded into the tasks that keep their work, 7 too small to notice or already done).
- What you wait for now: every edit shows at the click (10-50 ms) on both saves. The built look follows: New York station
  0.1-0.3 s, track piece 0.3 s, Delete line 0.2-0.45 s; your Asia save station 0.36 s (0.77-1.27 s on 11-23), track piece
  0.5 s, Delete line 0.3-0.7 s, undo 0.55 s.
- The slowest left: a stop click redraws its line after 0.7-0.8 s on New York and 1.1-1.2 s on Asia, and 0.5 s of that is
  a fixed wait for more stop clicks (T-4463); a later click on Asia's running trunk up to 0.45 s, mostly one rule going in
  a circle (T-4442); a delete that breaks a line 2.2-2.6 s on 11-25 (T-4451); a new city's rail 78 s (T-4640).

## The 21 tasks

Seconds saved: of the wait it belongs to, from the ledgers and notes named. "Node" figures are the worker's code run in Node.

| id | title | verdict | why | seconds saved |
|---|---|---|---|---|
| T-4153 | Redraw only the cut stretch of a line | kept, rewritten as "The built look after an edit, what's left"; T-4291, T-4284, T-4460 folded in | stages 1-12 landed (a station's built look on your Asia save 0.36 s); left: network passes 20-30 ms, rows and post 44-56 ms Node, page 18-39 ms, Traffic view layers. **Unsure the rest is noticeable**: second opinion | about 20%, 0.05-0.09 of 0.36 s |
| T-4284 | The page redoes only what an edit changed, stage 7 | folded into T-4153 | same wait (the built look); page's own work 18-39 ms against a 20 ms goal | up to 0.02 of 0.36 s (5%) |
| T-4315 | Upkeep shares worked out by what an edit changed | closed, too small | runs in idle time after an edit, 3.5-6.3 ms; paused at P4 since your 11-27 50 ms call | none felt |
| T-4431 | A station's owed settle under 40 ms on the trunk | folded into T-4442 | stages 1-2 landed; its left list was other tasks, and T-4445 waited on it while it waited on T-4445 | counted in T-4442 |
| T-4591 | Rebuilt lines' profiles keep the hops a new stop leaves | closed, too small | T-4431 stage 2: holds move along the whole shared stretch, so only bare hops could be kept, a few ms | under 0.01 s |
| T-4291 | The worker's state after an edit, what's left | folded into T-4153 | same wait; rows 27-29 ms and post 17-27 ms in Node against goals of 15 and 3 | about 0.03 of 0.36 s (8-10%) |
| T-4358 | Trips dropped when an edit settles a click's services | kept, goal rewritten; **unsure** | still in code (edits.rs settle clears settled_running); trains stay at old places until the hour turns, after a narrow sequence the reviewer thought players unlikely to meet | a visible fix, rarely seen |
| T-4352 | Trains vanish during fast clicking at top speed | kept, goal rewritten | still in code (clockFollowUp.ts waitsFollowUp holds the epoch); 3 s of nonstop clicking at the fastest clock | a visible fix (up to 5 s of missing trains) |
| T-4353 | Click-bought trains booked to the right mode's lines | closed, too small | the total is right; only which region a mixed bus and rail purchase is booked to | none felt |
| T-4442 | Later clicks on running track under 100 ms | kept, rewritten; T-4431, T-4445, T-4785 folded in | stage 4: about 80% of the timing piece is lines 33 and 69 flipping their end stand every edit, each flip settling every line; fix named (timing.rs own_ends) | up to 0.35 s off a later click (0.45 s now, median 0.14) |
| T-4785 | The end-stand settle covers only the lines it moved | folded into T-4442 | same rule; once the stand rests, its settle runs only on a real headway change | about 0.1 s natively, on those edits only |
| T-4445 | The weekend work costs only the edited lines | folded into T-4442 as a fallback | T-4431 stages 1-2 took the weekend copy and placing from 49 ms Node (11-27) to about 12-15 ms natively (T-4442 stage 4); a later click waits at most one piece | about 0.01 s |
| T-4447 | A click's own confirm without whole-save walks | closed, too small | a click's confirm is about 45 ms on Asia, under your 50 ms line | 0.02-0.03 of 0.045 s |
| T-4451 | Delete line, New line, Construct and passageways answered at once | kept, goal rewritten | breaking delete still answered with the whole state (clockPatch.ts movedPaths refuses it while services are owed); figures from 11-25, re-measure first | 2.1-2.5 s off a breaking delete (over 90%); 0.1-0.6 s off the others |
| T-4456 | Keep accounts when a line's riders are unchanged | closed, too small | D1-D1c landed; an edit's own trips send is 7-31 ms; the 34-45 ms sends follow new riders, not an edit | under 0.03 s, not in an edit's wait |
| T-4460 | Demand layers by line | folded into T-4153 | part 1 landed 11-29; with the Traffic view on, layers rebuild whole (about 9 ms a call on New York, Asia not timed) | in T-4153's figure |
| T-4461 | Demand snapshot patched by record | closed, too small | once after a burst of edits, 46-69 ms Node; under 1% of the 8-250 s trip calculation it starts | under 0.07 s, rarely felt |
| T-4463 | Edit speed checked whole on Asia and New York | kept, rewritten as "Stop-click and track-run waits taken out, checked whole" | the holds are still in code: STOP_REST_MS 500 and REST_MS 220 (clockFollowUp.ts) | 0.5 s off each stop click's line redraw (about 65% on New York, 45% on Asia); about 0.2 s off a track piece's built look (70% New York, 40% Asia) |
| T-4640 | A newly reached city's rail in under a minute | kept | real: 78 s on your Asia save on one core (T-4614); left as filed | about 25%, 18 of 78 s |
| T-3550 | Windrush train-count edits still near 1 s | kept, goal rewritten | London: the sim's apply (86-650 ms) and boarding for 99-126 lines left after stage 2 | about half, 0.1-0.7 of 0.59-1.23 s |
| T-3804 | Other worker work that holds edits up | closed, done by later work | the today answer went 107 to 3-6 ms in Node (T-4281 stage 3); the hour-end money send (15-100 ms) and boarding steps (60-120 ms calm, edits between them) meet its 0.2 s goal | done |

## Edit waits now, in seconds

New York: master fd6700d84 (11-28) and tree line-strokes-2 (aa306ac1, 11-30), one sample each. Your Asia save
(asianita-day568): main tree d9d093f1 (11-28, label hold-asia-steps), median of 3; later clicks also from T-4442 stages
2-3 (11-29). 11-23 figures: notes/T-4139.md first table (Asia there is t3600-asianita-1852).

| edit | New York | Asia | Asia 11-23 |
|---|---|---|---|
| any edit shows | 0.01-0.05 | 0.01-0.03 | stations had none |
| station built | 0.1-0.29 | 0.36 | 0.77-1.27 |
| track piece built (0.22 of it the pointer-rest hold) | 0.31-0.33 | 0.51 | 0.92-1.1 |
| Construct a line | 0.3-0.41 | 0.33 | 0.91-1.02 |
| Delete line gone | 0.2-0.45 | 0.3-0.67 | 0.81-1.18 |
| undo | 0.1-0.13 | 0.55 | 0.55-0.73 |
| stop click, line redrawn (0.5 of it the stop-click hold) | 0.67-0.83 | 1.06-1.19 | 1.59-1.95 |
| later clicks on running track | 0.03-0.13 | 0.14 median, up to 0.45 | |
| a new city's rail trips | | 78 | 271 (11-28) |

## Would move, for her or the orchestrator

- T-4463: drop its {after:the other T-4267 stages}, or split the holds back out as a task of their own and do them first.
  They are the biggest felt wait left on New York and need no other stage: the holds were kept so quick clicks share one
  follow-up, and follow-ups now run in pieces a new edit goes ahead of (T-3803, T-4442).
- T-4153 (the folded built-look task): P2 to P3, or close, if a second opinion finds 0.05-0.09 of 0.36 s not worth it.
- T-4358: could close if the narrow case is judged unseen.
- T-4442 stays P2 (her 11-29 call); its next stage is a small, named fix.

## Budget

No benchmarks, no game runs. Code read: clockFollowUp.ts, clockClient.ts, clockPatch.ts, clock.worker.ts, world.rs,
wasm/edits.rs, boarding.rs. Advisor not called (project rule: not for bookkeeping).
