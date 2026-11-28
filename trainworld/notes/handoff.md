# Orchestrator handoff, trainworld

Orchestrator: session 28f9b56b-67ef-48f9-aae2-b6b560f2524f, name maps-56, account 2 (claude2), since 2026-11-28 18:51 UTC
Updated: 2026-11-28 18:58 UTC. Live state: `venv\Scripts\python.exe trainworld/tools/handoff.py status`;
diary notes/handoff-log.md. Her time UTC-5 (write dates to her in her time). Core cap 14 (her word 11-28 00:05 her time: "we can raise core cap back to 14, and use a few more for country run if helpful").

Her messenger: maps-a2 (remote control, no Code Mode, 11-28 16:05 UTC). Answer its "From Anita:" messages by SendMessage to it (docs/orchestrator.md "Her messenger").

## Next
0. Before the next publish: redo shift8's shonei-server save check for save level 44 (notes/T-4550-savecheck.patch no longer applies at trainworld_savecheck.go:50), deploy with the publish. Server deploys only for a test that needs one or right before a publish (her 11-28). perf_bench NYC cpu.load +16% vs v0.4.7 (notes/T-4603.md): a trade-off for her at release if it holds.
1. Daytime short-term work; country adds overnight only. Main features: track rework, then train shifting. Start rule and Up next (5-10, waiting chains included): docs/orchestrator.md "Running agents". Register each agent on the board at launch (tasks.py launch <name>); brief.py's "--agent" line is wrong for done (it takes none) and its --tree none says .tw-trees/none: fix brief.py when there's a slot.
2. Track rework (tw/track): anchors on (T-4628), g4 drawing and T-4627 sim landed. Running: pick4608b (T-4608 build from pick4608's design + delete parts in the app), merge3961 (T-3961, old station nodes to anchors: saves review before landing). Then T-4030, T-4644 (stops found only at piece ends), T-4037 closes after T-4608. Next Gemini review of plan and branch when merge 1's station stages land or by 12-01.
3. Train shifting (off until T-4559): space4553 on T-4553; then T-4554. Strings for T-4560's review in notes/T-4556.md, T-4612.md.
3b. Bus stops (T-4080 design, her yes 11-24): busstop1 builds the sim and WASM stages of T-4083; panels and map labels go to a later agent. T-4442 stage 2 waits on space4553 (both edit track/world.rs).
4. Borders: T-4617 done; T-4640 (quick stage for edits opening new cities) asked (a-9). bub4625 on T-4625.
5. Tonight: Uzbekistan's 36 rows rebuilt on its new census hook (T-4647 Context has the steps). Country batch 3 waits for T-4656 (GHSL-only countries checked first, her 11-28: "this comes before adding new countries") (TJ, KG, TM, MN) from notes/country-plan-2026-11-28.md, and T-1981 (thread scaling) if cores allow. AWS: recheck `bench.py status` that spot request sir-rcii2ftk cleared; remind her to re-ask the raise about 12-05. T-4501 and T-4585 close on her word / her next diagnostics.
5b. Rebuild queue (T-4655): runner started 20:13 UTC in this session's background (`rebuildq.py run`; `status` shows why each job waits). Add rebuilds as jobs in notes/rebuildq.json; T-4657's go here too.
6. Master edit_bench: no regression (regress1, notes/T-4139.md); time master with --runs 3 under the core hold.

## Her words
- 11-28 15:30 her time: airport workforces are mostly P3: "if we ever rebuild a coutnry we should probably get the correct airport job counts in there too"; no rebuilds just for them.
- 11-28 15:00 her time: airport proposal (T-4657) pre-approved: "lets do the air proposal and if it requires rebuilds, we can put that in rebuild queue as well". GHSL check (T-4656) before new countries. Code health review every two weeks.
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
