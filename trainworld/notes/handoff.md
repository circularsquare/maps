# Orchestrator handoff, trainworld

Orchestrator: session 11847830-8631-469a-89b0-ed8463472a67, name maps-af, account 2 (claude2), since 2026-11-29 09:17 UTC
Updated: 2026-11-29 09:44 UTC.
diary notes/handoff-log.md. Her time UTC-5. Core cap 14 (her word 11-28 19:45 her time); ask before raising.

Her messenger: maps-a2 (remote control, no Code Mode). Answer its "From Anita:" messages by SendMessage to it.

## Next
0. maps-af since 09:17 UTC 11-29. Landed: every tree maps-b3 left (t3661, replan4686, eta4211b, stilt2099, denue2558) plus t1981tail, t4378; pushed. Running follow-up: centres3661 (town_centres --apply + market_zones, realms, start_difficulty --fresh on main; stops if a run owns the files). snap4679 told to run snaptrack once. T-4686: NZ jobs ready to queue (rebuildq), AU/PH held on her ask a-2026-11-29-10.
1. After those land, queue: t2112-uz-seams (notes/T-2112.md), T-1193's three jobs (notes/T-1193/rebuildq-jobs.json), t2558-mx-everyday after t2578-mx, t2099-islands held (ask open), its t2106-ph-plan hold then only waits for her yes. Held jobs waiting her yes are named by their hold text (rebuildq.py status).
2. Track rework, release 1: every build stage is on tw/track (last: T-3965 starts, T-4691). crash4519 (T-4519 crash round) runs; then T-4026 server save check (deploy on her yes), T-3958 ship starts, T-4521 merge with her play on 8800. Rebuild the track build after landings (snaptrack.py --log).
3. 8800 rebuild waits for t3501-air (trips,gate,freeze resume; runner detached, notes/T-3501.md). Then smoke on master. 8800 is far behind master.
4. T-4562 Ankara job (notes/T-4562.md, ankara.cmd -All via start_hidden.ps1, ~4 h, needs a sim copy) can run now the batch is done; fold T-2296's Turkey replan into it or right after. T-4686 (replan4686) writes NZ/AU/PH replan jobs.
5. AWS (T-4166): run tools/aws/daily_task.ps1 once; her yes for a few hours most days through December.
6. Edit speed paused under 50 ms (DECISIONS); T-3550 rest and T-4151 calc pass are open.

## Her words
- 11-29 night her time: track rework continues overnight beside data runs ("we dont have to just do builds / runs"); fill slots as they open, no need to jump to 12; quiet-agent check stays 45 min; Mexico-US border 0.08, "no direction. wanna keep it simple"; T-3033 narrow outline rule fine; station template strings "look good"; join logic fine, Make a separate station as an icon button (done).
- 11-29 ~03:39 UTC: T-3033 outline rule yes, the three shrinks yes (held jobs released); the free-cores start rule loosened to more than 6 free (tasks.py SPARE_CORES). Asked how close track rework is to merging / being on 8800.
- 11-28 evening her time: agents 6-8 (4-10 by cores); start one when under 5 agents or over 4 cores free, free cores never stop a start (Stop hook T-4667); Up next 5+ startable, add 5 at a time; tasks that stay open say what's left (T-4666, "its kinda ridiculous"); dead agents pre-empted (T-4665, T-4670); no text before tool calls, one message at the end ("missing text is bad", docs/orchestrator.md rule 8); "please try to be faster"; start obvious plan work (the master catch-up) without asking.
- 11-28 evening: single-track margin halved to 120 s (T-4662); hide city bubbles on view-only saves (T-4664); T-2757 option C with limits; T-3738 share path yes; disk: compact, don't delete what's used; hiberfil reduced (done); 2984 "no thoughts" (0.2 kept).
- 11-28 15:00-15:30 her time: airport proposal (T-4657) pre-approved, rebuilds into the queue; airport workforces mostly P3, ride along with any country's next rebuild, no rebuilds just for them. GHSL check (T-4656) before new countries. Code health review every two weeks. Lines side by side keep their ribbons (DECISIONS).
- 11-28 10:30-12:30 her time: reply within a minute (nudge at 1 min, no blocks); Up next always 5-10, waiting track steps included; start by free cores and memory, 4-10 agents; the board counts every agent (T-4633); server deploys only for a test or a publish; her messenger tab maps-a2 (no Code Mode); orchestrators keep Code Mode on claude2; no duplicated messages, only what's new; borders calls taken as recommended, full recalculation per change fine, restart on the newest setting; 1-vCPU AWS run yes.
- 11-28 10:20 her time: reload/quit prompts save first ("Save and reload"; CLAUDE.md Player text, T-4622); T-4617 shows long trips' factor only, and she asks how hard one ratio for every trip kind would be (borders agent answering); Gemini review of the T-4501 bubbles fix, she is skeptical it covers every case (geminibubbles); text acknowledged.
- 11-28 10:15 her time: country adds overnight only ("lets focus on more short term work for daytime"); batch 3 (TJ, KG, TM, MN) starts tonight from the plan notes.
- 11-28 08:45 her time: edit-speed priorities as the sweep proposed, yes; AWS plan yes: 1-vCPU jobs now and then to build a usage history, re-ask the raise about 12-05 (hers), timing runs here meanwhile with cores held for the run (benchhold agent queued until an agent slot frees; >10 asks first). Sizing: 200-500k tokens, note at 400k (T-4600). T-4586 yes. Timetables are a feature priority too.
- 11-28 08:00-08:35 her time: delegate, don't work ("please spawn subagents rather than just working"; "please respond rather than starting work!"); keep 3-10 agents busy; track rework is "the main new feature priority, lets please keep working on that"; timing runs on AWS (DECISIONS; AWS refused 4 vCPU today, her call on 1-vCPU runs pending); reminders not blocks (DECISIONS); "why are there 42 open edit speed tasks?" (sweep running); T-3938 warm start dropped; redrawn zones fine; board auto-refresh (T-4595, board.js).
- 11-28 07:50 her time: an hourly watchdog that restarts a stalled orchestrator, yes ("maybe hourly", T-4582); T-4230 packs after the first state, yes (T-4583); PR 23 reply "ok to send yes" after the next open-source sync; show her the text itself, never a notes file to search. Asked what T-3938 is (warm start was never on 8800; her fast loads were the T-328 cache).
- 11-27 21:16-21:33 her time: track rework before new modes (DECISIONS); catch up tw/track, Gemini on it and the plan; crash testing all at once near release, not before; easy tasks to cut the count (notes/task-sweep-2026-11-28.md).
- 11-27 20:55 her time, nudges: players shift trains to space interlined lines evenly ("not one train A then a train B 2 minutes later, then like 20 minutes until the next train A"); "it would be cool if [ridership responded] ... but if it introduces lots of cost we dont have to do it in full weight way". T-4511: weekday/weekend switch yes, build now yes.
- 11-27 20:14: pause edit-speed work under 50 ms an action (DECISIONS); server deploy (07f5a75, 3a8e65c) once more is in.
- 11-27 18:25 her time, priorities: demand solve speed (if improvements are possible), memory (if actually possible), schedule nudging, monorail and cable cars, track rework. Real bug fixes and regular chores come before these.
- 11-25 00:51: "the game reworking the whole network after each edit is really the target here and everything else is

## Only a person knows
- Undoing a redrawn country: notes/T-4364.md "The job" (restore.py T4364<cc> pre).
- Uncommitted, not ours (11-23 checks reorganisation): SPEC.md "What is covered", docs/code-tour.md, docs/interface.md, checks/old moves, checks/INDEX.md, tools/checks_index.py: patch dance when landing over them.
- Uncommitted on purpose: TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, changelog/roadmap.json, maps .claude/settings.json, notes/T-3397.md, tools/ops/archive_bad_saves.py, notes/T-4214.md stage A section.
- Trees kept: _track (tw/track), tracksnap, _seed. Stale: pick4608 (old stage, no own work; remove --force), probe3966m/t (maps-56's probe, T-3966 closed; remove --force), city4533 (landed; folder held by a process).
- A tree's typecheck fails on a stale WASM after a rebase: `python trainworld/tools/agent_cargo.py wasm` in the tree, then land (--skip-checks is refused by the permission check). Hook file edits (.claude/hooks) land by hand: copy, commit, revert in the tree.
