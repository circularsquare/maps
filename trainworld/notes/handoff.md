# Orchestrator handoff, trainworld

Orchestrator: session 28f9b56b-67ef-48f9-aae2-b6b560f2524f, name maps-56, account 2 (claude2), since 2026-11-28 18:51 UTC
Updated: 2026-11-28 22:24 UTC. Live state: `venv\Scripts\python.exe trainworld/tools/handoff.py status`;
diary notes/handoff-log.md. Her time UTC-5 (write dates to her in her time). Core cap 10 since 11-28 16:32 her time, "for a few hours" (was 14); ask her before raising it back.

Her messenger: maps-a2 (remote control, no Code Mode, 11-28 16:05 UTC). Answer its "From Anita:" messages by SendMessage to it (docs/orchestrator.md "Her messenger").

## Next
0. Before the next publish: redo shift8's shonei-server save check for save level 44 (notes/T-4550-savecheck.patch), deploy with the publish. perf_bench NYC cpu.load +16% vs v0.4.7 (notes/T-4603.md): a trade-off for her at release if it holds.
1. Track rework first (her 11-28), two chains side by side, 2-3 track agents. Running on tw/track: pick4608b (T-4608), merge3961 (T-3961, saves review before landing), probe3966 (times master vs track for T-3966's goal; closes it if track is no slower). Then T-4043, T-3965, T-4644, T-4030 closes with T-4037 after T-4608; T-4026 left at the merge (server deploy on her yes). tw/track needs a sync-track (120+ master commits, conflicts): an agent, once pick4608b and merge3961 land. Edit-speed tasks on track or drawing wait for T-4521. Launch agents with `tasks.py launch <name> --task <id>` (T-4661) so the board stays right.
2. Rebuild queue (T-4655): runner in this session's background (`rebuildq.py run`; restart it in a new session). One job at a time, 4 cores, day ok (her 11-28). Holds: the airport refresh, T-3501/T-4020 airports, Istanbul/China/Spain staff (T-4659), census rebuilds UZ, IQ, KW, QA, MA (T-4647, T-4656); t1933-us waits for the next US rebuild. Check each finished city and close T-3501, T-4020, T-4647 after.
3. Country batch 3 (TJ, KG, TM, MN, notes/country-plan-2026-11-28.md) may start now that T-4656 is done; Kyrgyzstan gets a census check first. Night only.
4. Code health (docs/code-health.md, next run about 12-12): follow-ups T-4651 (after batch 3), T-4652 (after T-4521), T-4649, T-4653. T-4650 done.
5. Airports: T-4658 flip landed. Train shifting: T-4553 timing goal left, then T-4554. Bus stops: T-4083 panels next.
6. AWS: recheck `bench.py status` (spot request sir-rcii2ftk); remind her to re-ask the raise about 12-05.

## Her words
- 11-28 15:00-15:30 her time: airport proposal (T-4657) pre-approved, rebuilds into the queue; airport workforces mostly P3, ride along with any country's next rebuild, no rebuilds just for them. GHSL check (T-4656) before new countries. Code health review every two weeks. Lines side by side keep their ribbons (DECISIONS).
- 11-28 10:30-12:30 her time: reply within a minute (nudge at 1 min, no blocks); Up next always 5-10, waiting track steps included; start by free cores and memory, 4-10 agents; the board counts every agent (T-4633); server deploys only for a test or a publish; her messenger tab maps-a2 (no Code Mode); orchestrators keep Code Mode on claude2; no duplicated messages, only what's new; borders calls taken as recommended, full recalculation per change fine, restart on the newest setting; 1-vCPU AWS run yes.
- 11-28 10:20 her time: reload/quit prompts save first ("Save and reload"; CLAUDE.md Player text, T-4622); T-4617 shows long trips' factor only, and she asks how hard one ratio for every trip kind would be (borders agent answering); Gemini review of the T-4501 bubbles fix, she is skeptical it covers every case (geminibubbles); text acknowledged.
- 11-28 10:15 her time: country adds overnight only ("lets focus on more short term work for daytime"); batch 3 (TJ, KG, TM, MN) starts tonight from the plan notes.
- 11-28 08:45 her time: edit-speed priorities as the sweep proposed, yes; AWS plan yes: 1-vCPU jobs now and then to build a usage history, re-ask the raise about 12-05 (hers), timing runs here meanwhile with cores held for the run (benchhold agent queued until an agent slot frees; >10 asks first). Sizing: 200-500k tokens, note at 400k (T-4600). T-4586 yes. Timetables are a feature priority too.
- 11-28 08:00-08:35 her time: delegate, don't work ("please spawn subagents rather than just working"; "please respond rather than starting work!"); keep 3-10 agents busy; track rework is "the main new feature priority, lets please keep working on that"; timing runs on AWS (DECISIONS; AWS refused 4 vCPU today, her call on 1-vCPU runs pending); reminders not blocks (DECISIONS); "why are there 42 open edit speed tasks?" (sweep running); T-3938 warm start dropped; redrawn zones fine; board auto-refresh (T-4595, board.js).
- 11-28 07:50 her time: an hourly watchdog that restarts a stalled orchestrator, yes ("maybe hourly", T-4582); T-4230 packs after the first state, yes (T-4583); PR 23 reply "ok to send yes" after the next open-source sync; show her the text itself, never a notes file to search. Asked what T-3938 is (warm start was never on 8800; her fast loads were the T-328 cache).
- 11-27 23:00-23:37 her time: chores' last run is stamped on their lines in docs/orchestrator.md (her idea); smooth fade for T-4250 yes (DECISIONS); hold PR 42 and 41 (one-way pairing was "not a priority", never a rule: DECISIONS reworded); PR 45 "can do it eventually".
- 11-27 21:16-21:33 her time: track rework before new modes (DECISIONS); catch up tw/track, Gemini on it and the plan; crash testing all at once near release, not before; easy tasks to cut the count (notes/task-sweep-2026-11-28.md).
- 11-27 20:55 her time, nudges: players shift trains to space interlined lines evenly ("not one train A then a train B 2 minutes later, then like 20 minutes until the next train A"); "it would be cool if [ridership responded] ... but if it introduces lots of cost we dont have to do it in full weight way". T-4511: weekday/weekend switch yes, build now yes.
- 11-27 20:14: pause edit-speed work under 50 ms an action (DECISIONS); server deploy (07f5a75, 3a8e65c) once more is in.
- 11-27 18:30 her time: a hidden mode that was never built "dont show up anywhere, like in build menus" (T-4334 Goal); nothing to do for Resend or R2; track rework not started while there is enough other work ("shouldnt spread ourselves too thin").
- 11-27 18:25 her time, priorities: demand solve speed (if improvements are possible), memory (if actually possible), schedule nudging, monorail and cable cars, track rework. Real bug fixes and regular chores come before these.
- 11-27 18:10 her time: Windows 11 done, "can resume work as normal"; 3-10 agents at once; "stay lean as an orchestrator... try to not do that [work yourself]"; a code guard for it, yes (T-4428).
- 11-27 17:08 her time: "lets just ideally remove all references to other games. i think that'd be best"; "its harmless to make this change and probably better to state the game in its own terms". Current docs done (743e8a373); the rest is T-4427.
- 11-27 ~13:50 her time (to maps-2c, account 2): pushed master on her yes; Windows 11 upgrade coming (machine restarts; agents diskclean and win11guide running for it). Gemini for adversarial review only now that there are two Claude subs (DECISIONS). AWS raise to ~5 vCPU refused, wants usage history: use it now and then, e.g. country adds (docs/aws.md).
- 11-27 11:26 her time: Gemini quota out; "oki we can move bus fix to sonnet. but mostly just pause starting new work". Core cap 10 "for a while".
  to perform worse cuz u feel limited"; after the release, mostly quiet-machine work. T-4346 is P3.
  work if there's room; keep the up-next items.
  weekend solve after loads are faster; plays with Use more cores off; account cap 128 MB; PRs 21, 24 closed.
- 11-24 evening: edit speed's root cause is the main focus ("we should *only be targeting the root cause*"). Use more
  cores: she plays off; test off, both after big loading changes. Bars: past half only on a bounded time left. Don't
  ask her to test edit speed until it feels right on 8800. Edit-speed memory budget 30 MB. Game stays at anita.garden.
- 11-25 00:51: "the game reworking the whole network after each edit is really the target here and everything else is
  kinda just flavor." (DECISIONS T-4097.) Asia: station adds 1-3 s, removal about 4 s.

## Only a person knows
- trainworld/app/src/game/market-rows.json is the rebuild queue's t1988-air output, uncommitted: commit it once t1988-after passes (rebuildq.py status).
- The rebuild queue runner runs in maps-56's background; if `rebuildq.py status` says the runner isn't running, start `rebuildq.py run` (detached, short timeout).
- Undoing a redrawn country, if she finds one wrong: notes/T-4364.md "The job" (restore.py T4364<cc> pre).
- Uncommitted, not ours (an 11-23 checks reorganisation): SPEC.md "What is covered", docs/code-tour.md,
  docs/interface.md, checks/old moves, checks/INDEX.md, tools/checks_index.py. Landings touching them: patch dance
  (`git diff --output=<f> -- <files>`, checkout, land, `git apply --3way <f>`, `git reset -- <files>`).
- maps .claude/settings.json: T-4428's guard entry sits beside the uncommitted autoMemoryDirectory (keep_hunks.py to commit only the hook).
- Uncommitted on purpose: TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, changelog/roadmap.json,
  maps .claude/settings.json, notes/T-3397.md, tools/ops/archive_bad_saves.py.
- Trees kept: _track (tw/track), tracksnap (snaptrack.py), _seed (Rust cache seed). hotfix461 removed 11-25 (branch on
  origin).
- notes/T-4214.md: stage A's section (stationclick, 11-25) sits uncommitted, not ours; keep it.
- `land` (not `finish`) conflicts on changelog/next.json when the tree has items: use `finish` (it moves them).
  `finish` drops a tree's edits to existing changelog items: redo them in the main tree.
