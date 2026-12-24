# Review of the instruction files, 2026-12-24

A proposal. Nothing in the files below has been changed. For Anita, in short: artifacts/trainworld/review/rules-review-for-anita.md.
Line numbers are those of the files on 2026-12-24 (master ae994df8b): work from the bottom of a file up, or by the text.

**How to carry it out**
1. Wait for Anita's answers to the questions at the end; rows that depend on one say so. The rest needs her OK as a set (a rule is never decided alone).
2. Every quote, date and incident a new wording leaves out goes to notes/rule-history.md first, word for word, under the rule's name. Nothing she said is lost.
3. Do a move in one commit: the rule leaves one file and arrives in the other. Where a row says "takes in", the new text already holds the moved rule.
4. Fix the pointers in "Pointers that break" in the same commit. `.claude/` files go through the settings changer session.
5. Have the other model compare old and new, asked one thing: which rule is in the old text and in none of the new files.
6. Then set the size limit (last section).

Verdicts: **stale**, **said twice**, **enforced** (a tool refuses the mistake), **wrong reader**, **too long** (the rule stays, shorter), **contradicts**,
**keep**. An empty "New wording" means unchanged. "(removed)" means the lines go; the note says where to, or why nothing is lost.

## Sizes, in characters

| File | Now | After | |
|---|---|---|---|
| trainworld/CLAUDE.md | 27,174 | 13,177 | -52% |
| trainworld/docs/orchestrator.md | 28,568 | 20,388 | -29% |
| trainworld/docs/orchestrator/agents.md | 16,065 | 13,756 | -14% |
| trainworld/docs/orchestrator/tasks.md | 4,425 | 5,711 | +29% |
| trainworld/docs/orchestrator/landing.md | 13,815 | 9,127 | -34% |
| trainworld/docs/orchestrator/traps.md | 3,874 | 3,299 | -15% |
| trainworld/docs/orchestrator/handover.md | 6,381 | 4,850 | -24% |
| trainworld/docs/orchestrator/track.md | 3,617 | 2,414 | -33% |
| trainworld/docs/orchestrator/player-reports.md | 2,971 | 2,971 | +0% |
| trainworld/docs/orchestrator/publish.md | 19,603 | 16,478 | -16% |
| trainworld/docs/orchestrator/plan-check.md | 4,951 | 4,648 | -6% |
| trainworld/docs/orchestrator/planning-session.md | 3,482 | 3,482 | +0% |
| trainworld/docs/orchestrator-world.md | 19,861 | 11,725 | -41% |
| CLAUDE.md | 3,135 | 3,164 | +1% |
| .claude/skills/takeover/SKILL.md | 8,022 | 7,323 | -9% |
| .claude/skills/handoff/SKILL.md | 7,337 | 6,932 | -6% |
| .claude/skills/publish/SKILL.md | 1,248 | 1,248 | +0% |
| **Together** | **174,529** | **130,693** | **-25%** |

"After" counts text moved between these files. Text that leaves them (demand principles, changelog details, held-saves flags) goes to docs/demand.md,
docs/text-style.md, docs/changelog-style.md, docs/world-run.md and the header of checks/held-saves.mjs, about 4,000 characters, read only by the tasks that need it.
237 rows: 96 keep, 84 too long, 14 said twice, 14 stale, 10 wrong reader, 10 contradicts, 9 enforced.

## Contradictions

| # | One place | The other | Which stands |
|---|---|---|---|
| 1 | trainworld/CLAUDE.md 237: "A bigger shift is her call." (riders on a line move more than 1%) | orchestrator.md 154: "Everything else is reversible, however big: ... a landing that moves figures" | Question 1 |
| 2 | orchestrator.md 242: "Anything else an agent was refused still goes to her first." | agents.md 109-112: "give it to them ... someone else checks the new permission ... Tell her afterwards" | Question 2 |
| 3 | orchestrator.md 279: "One session keeps going through its compactions ... instead of handing over" | handoff skill 25-28 and the hook's note at 500k (.claude/hooks/orchestrator.py 261-268): "start your successor", pointing at that same section | Question 3 |
| 4 | trainworld/CLAUDE.md 107: a goal gap may land "without asking only when it clearly helps other goals a lot" | same file 111: "the close check refuses it until an answered ask is passed" (close_check.py 344-346 takes nothing else) | Question 4 |
| 5 | trainworld/CLAUDE.md 244: "Saves are hers: keeping old ones loading is a nicety, no real migration effort." (11-11) | GOALS.md Saves 1 (hers, 12-22): "Every line that ran in a 0.4 save still runs after converting, or the game tells the player what to change." | The goal, later |
| 6 | orchestrator.md 137: "A release cut holds landings, never starts" (12-20) | agents.md 53: "once a release has its own tree, master is free, so landings and building for the next update go on" (12-23) | 12-23, later |
| 7 | agents.md 124: "Helpers are Agent-tool subagents for research, diagnosis, plans and reviews" (12-09) | orchestrator.md 49: "Read-only investigation ...: Neon through `gemini_audit.py`, never a Claude helper" (12-20) | 12-20, later. In practice this orchestrator still starts Claude helpers for diagnoses |
| 8 | agents.md 133: "On a builder report run close_check.py ... --review" | landing.md 38: the landing agent "sweeps the reports and runs the review" (12-22) | The landing agent, later |
| 9 | handover.md 31: "Her words need no writing down as they come." (12-09) | orchestrator.md 283: "Her words go in ... her-words-<orchestrator>-<date>.md as they come, verbatim." (12-21) | 12-21, later |
| 10 | takeover skill 53: "if there are fewer than two for your role, start the replacement" | handover.md 8: "one for trainworld ..., two for world data" (12-21) | 12-21, later |
| 11 | trainworld/CLAUDE.md 115: when unsure, "the orchestrator files it as an ack for her instead of a task" (12-10) | tasks.md 23: "on the fence ... ask her first" (12-22) | 12-22, later |
| 12 | landing.md 50: "Push maps master a couple of times a session." | orchestrator.md 83: "Push once 50 commits are unpushed" | 50: the hook counts it |
| 13 | publish.md 28 "perf_bench on both saves", 131 "The bench, all three saves" | checks/player-saves.json: two saves (12-24) | Two |
| 14 | Every worker prompt, first line: read trainworld/CLAUDE.md "only on demand" (gemini_agent.py 172) | The same prompt's brief: "Read trainworld/CLAUDE.md first" (brief.py 415) | See "The builder's prompt" |
| 15 | trainworld/CLAUDE.md 78-80: TASKS.md, LINES.md, DECISIONS.md are edited by "agents" | Every worker prompt: "never change them in your tree" | The prompt |
| 16 | Her global CLAUDE.md, "For you": unanswered asks "are not repeated" | orchestrator.md 91: "Ping her about the open ones" (12-22) | Both: hers of 12-22 is for the orchestrator. Say so there |

## trainworld/CLAUDE.md (27,174 -> 13,177)

| Lines | Verdict | Size | New wording | Note |
|---|---|---|---|---|
| 1-2 | keep | 32 -> 32 |  |  |
| 3-6 | too long | 490 -> 351 | You are the owner and long-term maintainer of this codebase, and its design is up to you. Leave it slightly simpler and<br>more capable than you found it, and fix the fault rather than the place where it surfaced. Clean, durable code comes<br>before target dates, even when Anita is nudging for speed. The calls under "What waits for her word" stay Anita's. |  |
| 7-7 | keep | 0 -> 0 |  |  |
| 8-13 | too long | 647 -> 471 | Read this, then in `SPEC.md` the top, sections 1 and 2, the first lines of section 11, and the sections your task<br>touches. How a mechanic works: the wiki first (`wiki/index.md`, then `wiki/read/<page>.md`, which has the figures filled<br>in and ends with the doc section and code that own the rule), then the docs. Where code lives: `docs/code-map.md`. Grep<br>`TASKS.md`, `ARCHIVE*.md` and `DECISIONS.md`, never read them whole. Where rules came from: `notes/rule-history.md`. | Takes in lines 96-98. "The orchestrator also reads docs/orchestrator.md" goes: /takeover says it. |
| 14-16 | keep | 21 -> 21 |  |  |
| 17-19 | too long | 435 -> 311 | - **Reports go to the orchestrator**, 10-30 lines (over 40 lines or 6,000 characters is refused): what changed and<br>  where, check results, strings, and a question for Anita on its own line starting `Ask Anita:`. Detail goes in notes/.<br>  She doesn't read code: quote the value or list, or name the place on 8800. | The cap is enforced: `report_refusal` in tools/reports.py. |
| 20-20 | too long | 298 -> 210 | - **Anything meant for Anita assumes she has seen nothing**: plain English, each item standing on its own, no section<br>  numbers, code attributes or folder globs without saying what they are and why they matter. |  |
| 21-23 | wrong reader | 455 -> 0 | (removed) | Only the orchestrator gives her estimates. To docs/orchestrator.md "Telling her" (its new text has it). |
| 24-25 | too long | 170 -> 126 | - **A time saving as a percent** of the whole wait it belongs to, seconds after ("about 10% off an edit's wait, 11 of 105 s"). |  |
| 26-32 | keep | 270 -> 270 |  |  |
| 33-42 | wrong reader | 601 -> 102 | Everything else you decide. Say in your report what you chose and why when someone might revisit it. | Workers can't edit DECISIONS.md or file asks. The two kinds that get an ack go to docs/orchestrator.md "Deciding and asking". Heading "Decided, then acknowledged" goes; its pointers are orchestrator.md 157 and this file 225. |
| 43-44 | keep | 15 -> 15 |  |  |
| 45-55 | said twice | 1466 -> 219 | - **Before you add or change anything a player reads**, wiki included, read `docs/text-style.md` (her words, the word list, the<br>  phrases for waiting). Watch for an object or colour as the subject and for dropped words. | docs/text-style.md section 3 calls itself "the one list of use/avoid pairs" and already has trips/rides, manually, disembark, segment, reverse, turn around, loads, shows up, calculating trips, save and reload. Add there the three it lacks: "one-way track", "v0.4 turning", and that a gesture with no visible control gets its instruction in a tag. |
| 56-60 | too long | 554 -> 207 | - **Review**: list every in-game string you add or change, old -> new, exactly as shown, reused ones marked. Landing doesn't<br>  wait. Not listed: the wiki, zone, region and realm names, docs, commit messages. | What she answers, and the publish waiting for her OK, are the orchestrator's: already in the publish skill and text-style.md section 2. |
| 61-69 | said twice | 1097 -> 221 | - **Changelog**: a change a player would notice gets one raw item before you report (`tools/changelog.py add`; what counts, areas<br>  and `--note`: `docs/changelog-style.md`). When in doubt, none. List it with your strings. | docs/changelog-style.md Workflow 1 has `--note`, areas and the folding. Move there lines 64-65 (memory items), 66 (areas) and 68-69 (what gets no item). |
| 70-77 | keep | 460 -> 460 |  |  |
| 78-80 | contradicts | 287 -> 308 | \| `TASKS.md` \| Open work, by priority \| orchestrators \|<br>\| `LINES.md` \| Anita's lines: the conceptual units tasks group into, by area \| orchestrators \|<br>\| `DECISIONS.md`, `ARCHIVE.md` \| Choices worth revisiting, by area; finished tasks, newest first. Older archive: `ARCHIVE-to-2026-10-19.md` \| orchestrators \| | The table says "agents"; every worker prompt says "never change them in your tree". |
| 81-88 | keep | 458 -> 458 |  |  |
| 89-98 | too long | 830 -> 539 | - **The spec says what is true now.** Rewrite the affected text; never leave a section a later one contradicts. A rule a wiki<br>  page states changes that page too. Touch only the section your change touches; read sections, not whole files.<br>- **Docs hold current rules** and their deciding numbers. Measurements and how a figure was reached go in notes/; don't<br>  write down what the code says better.<br>- **Comments** only for a why the code doesn't show (a non-obvious choice, a unit, an invariant); never what the code does,<br>  never history. | Lines 96-98 go: folded into line 8-13; what qualifies for DECISIONS.md is at its own top. |
| 99-120 | wrong reader | 2995 -> 428 | - **Tasks**: use only the ids your brief gives you; TASKS.md is the orchestrator's. New work goes in your report as a line,<br>  title, context and goal, with what a player would see or what breaks without it. When a task stays open, give its title,<br>  context and goal as the part that's left. Detail goes in `notes/T-###.md`.<br>- **Goals** (`GOALS.md`) are hers. If your change would make one less true, stop and say so, quoting it. | No builder can run tasks.py (worker_allowlist.py refuses it) or edit TASKS.md (every worker prompt). Everything else to docs/orchestrator/tasks.md, new sections "Task fields" and "Goals" (text there). |
| 121-125 | wrong reader | 431 -> 214 | - **Done** means it runs, the spec matches, and the switches, probes and one-off scripts the task added are gone (or named<br>  in the report with why they stay). A replaced tool goes with its allowlist and doc lines. | Archiving, grepping TASKS.md, closing the parent: to docs/orchestrator/tasks.md "Bookkeeping", which points here today. |
| 126-126 | wrong reader | 437 -> 0 | (removed) | To docs/orchestrator.md "Deciding and asking": only an orchestrator adds rules (CLAUDE.md files are read-only to workers). |
| 127-127 | enforced | 115 -> 0 | (removed) | The Edit tool refuses a file changed since it was read, and workers can't write these files. "Never rewrite wholesale" goes to landing.md "Shared files". |
| 128-129 | too long | 181 -> 159 | - **notes/** is the agents'. Check outputs and screenshots go in `../artifacts/trainworld/`. A notes link that doesn't resolve is in<br>  `notes/archive/<band>/`. |  |
| 130-131 | wrong reader | 124 -> 0 | (removed) | To docs/world-run.md "Rules for any data run", which every data task reads first (line 159 sends them there). |
| 132-134 | keep | 24 -> 24 |  |  |
| 135-137 | too long | 262 -> 217 | - **Before starting**, `git status`; leave other agents' files alone. You may change a file or function your launch didn't list when a<br>  cleaner way needs it: gates.mjs lists those, and your report says why in a line. |  |
| 138-144 | too long | 903 -> 601 | - **A failing test**: fix your own code and keep going; changing a test's setup so it lays track the way the game does is<br>  fine too. Before you change an expected result, loosen or skip a check, or change a rule, and the plan doesn't already<br>  approve it, stop and ask (question.py; a builder reports), with the test, what it expected and got, and which you think<br>  is right. List each changed expected result, old and new. A run that died on your own typo may be repeated once per<br>  check; name it in the report. A check that fails the same way on master isn't yours: give master's result and go on. | Keep the name "A failing test": brief.py 373 and agent_cargo.py 1322 point to it. |
| 145-145 | keep | 119 -> 119 |  |  |
| 146-147 | enforced | 293 -> 153 | - **Git worktrees** only through `checks/agent-tree.mjs`. Deleting a tree folder by hand deletes the shared `app/node_modules` and<br>  `data` for everyone. | `git worktree add\|remove` is denied in .claude/settings.json and by the worker allowlist. The rebase line is in every brief. |
| 148-148 | wrong reader | 198 -> 0 | (removed) | Workers are refused `git stash` (worker_allowlist.py). To docs/orchestrator/traps.md "Git and landings" in short; GEMINI.md has it too. |
| 149-152 | keep | 493 -> 493 |  |  |
| 153-157 | said twice | 689 -> 391 | - **Before you report**, run what your brief lists (gates, Rust tests, typecheck). No full builds, never `npm run wasm`: your tree's WASM<br>  comes from `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, only when the typecheck or a game check needs it.<br>- **Rust**: keep the crate compiling between edits. Add a function to the WASM interface in Rust before any app code calls it. | brief.py prints the exact commands per change ("Before you report, run what the landing runs"). The brief stays: it is current with the landing. |
| 158-158 | said twice | 243 -> 126 | - **CPU**: a page's demand workers take about a core each: cap them to your claim. Claiming: ..\CLAUDE.md "Sharing CPU cores". | WORKER_CORES in every prompt and the maps CLAUDE.md have the rest. |
| 159-160 | keep | 185 -> 185 |  |  |
| 161-163 | too long | 383 -> 248 | - **One copy per rule**: a list, format or table used in more than one place sits behind one source (a table the typecheck<br>  checks, a shared helper, `--json` output). Where copies already exist and your task adds to them, name them in your report. |  |
| 164-166 | said twice | 333 -> 0 | (removed) | docs/orchestrator/agents.md line 69 says it, and no builder or app session has an advisor (orchestrator.md 64-65). |
| 167-167 | too long | 284 -> 130 | - **A refused command**: don't work around it (another spelling, a helper script). Stop and say which command and why you need it. | The rest is in every brief. |
| 168-168 | keep | 151 -> 151 |  |  |
| 169-173 | too long | 1224 -> 640 | - **Read before you run**: start from the code. Follow the player's action to what they see, and list what can go wrong and which of<br>  it a player could hit. State the general rule that should hold before coding, find every place with the same fault, and<br>  fix it there. If your fix would add one more branch to an if/else chain, or a second boolean that must stay in sync with<br>  the first, unify the rule underneath instead. The report leads with that reasoning. A test confirms one claim and never<br>  hunts for new failures (no trying 20 shapes to see what breaks); a generated property test only after the fix, checking<br>  the stated rule. | Keep the name: brief.py 415 points to it. The design and plan half (simplest model, cost in landings) is question 1 of planner-brief.md and plan-check.md. |
| 174-174 | too long | 198 -> 113 | - **No `--help` to learn a script** (one without it ran its default and made a freeze): read its top or `main()`. |  |
| 175-180 | too long | 776 -> 341 | - **Waiting**: `node trainworld/checks/wait.mjs` for a log or build, `play.mjs do 'wait.final()'` for the game; no `sleep` or polling loops.<br>  Never end your turn while something you need is running. A script you write that can take over a minute prints its<br>  progress at least once a minute (`checks/lib/progress.mjs`, `tools/progress.py`). |  |
| 181-189 | too long | 979 -> 796 | - **Testing and measuring budget** (your brief names your row and nothing adds to it):<br><br>  \| Kind of change \| In your tree \|<br>  \|---\|---\|<br>  \| UI, text, CSS \| typecheck + 1 screenshot (about 5 min); no benchmarks \|<br>  \| App logic \| typecheck + 1 game run showing the fix; no benchmarks \|<br>  \| Edit speed \| the above + 1 count of the edits' work, `node trainworld/checks/edit-work.mjs <tree>` (2-3 minutes, the tree against master; build the tree's WASM first), verdict in the report; no timed run \|<br>  \| Trip figures, sim \| Rust tests (`agent_cargo.py test --full` when the change moves routes or capacity); no figure diff, the landing runs it; a speedup adds the `edit-work.mjs` count, no timed run \|<br>  \| Loading, memory \| the above + 1 `perf_bench` run, judged on bytes and memory, never on seconds \| | The table must stay in this file: brief.py `budget_row` reads it from here and copies the row into each brief. |
| 190-195 | wrong reader | 818 -> 369 | Benchmarks are the orchestrator's to run: ask in your report. No standing checks in your tree, except the save checks near a<br>  change to how saves are written or loaded. A new standing check only for a bug that really happened and could quietly come<br>  back; grep `checks/INDEX.md` first. End your report with one line: benchmark runs and minutes of game checks used. | Who runs a benchmark and the bench_hold.ps1 command go to docs/orchestrator/agents.md line 64 (Helium, --bench-only). |
| 196-203 | too long | 755 -> 316 | - **Question what looks wrong**: check what an agent, an old note or a number claims against the code before you build on it.<br>  When a rule, test, step or penalty seems pointless or wrong, ask whether it is right before working around it, and say so in<br>  your report. In a diagnosis, say where your sources disagree. | Three rules of hers (12-09, 12-15, 12-21) that say one thing, folded. |
| 204-206 | too long | 252 -> 190 | - **Unit tests** only when they save more time than they cost: a rule likely to break again and slow to check any other way.<br>  One-off check scripts go in your scratch folder, never checks/. |  |
| 207-214 | too long | 861 -> 521 | - **A bug she reported**: read her description, her diagnostics (`node trainworld/tools/diag_report.mjs <file>`) and the code first. Reproduce<br>  only when the cause is still unclear, and then on her save: the newest `trainsworld-*.save` and `trainsworld-diagnostics*.json`<br>  in `C:\Users\anita\Downloads`. None there: say so in your report. Never an invented map; a test fixture copies a real save or a<br>  scene from docs/test-scenes.md. A fix someone suggests without running it is a lead to check, never an instruction. | Asking her for a save and listing it under "Her saves" goes to docs/orchestrator/agents.md "Reports". |
| 215-218 | enforced | 495 -> 201 | - **Old saves test only conversion**: that a save loads and comes out the same as before. Edits and track behaviour are tested on<br>  networks laid the game's way, or on a save made on the current build. | The landing runs held-saves.mjs by itself when loading changed (landing.md 86-88), and the brief lists it. |
| 219-223 | keep | 171 -> 171 |  |  |
| 224-232 | wrong reader | 1024 -> 232 | - **Demand is simple on purpose**: sensible and fun over fitting real cities. Before demand work read "Principles" at the top of<br>  `docs/demand.md`; a demand task states its "done when" before the first run and stops when it is met. | Lines 224-232 word for word to a new "Principles" section at the top of docs/demand.md. Only demand tasks use them. |
| 233-242 | contradicts | 1224 -> 496 | - **Performance**: do the big ones first. An approximation is welcome when a player couldn't tell; say in your report what the lie<br>  is. A speedup that changes figures at all says so, with the shift on the typical save and the kind of network that would show it<br>  worst; aim to keep most lines' riders within 1%. Count work rather than time it: seconds are judged only before a release.<br>  Test on Cores Auto, as she plays, and with a picked count too after a big change to loading or the workers. | "A bigger shift is her call" against orchestrator.md 152-155 ("everything else is reversible ... a landing that moves figures"): question 1 for her. The reading notes (T-4025, T-7306, T-4139, her Asia save) go to docs/orchestrator/publish.md "The full speed test". |
| 243-243 | keep | 104 -> 104 |  |  |
| 244-244 | contradicts | 85 -> 129 | - **Old saves** keep their lines running (goal Saves 1 in `GOALS.md`): convert on load, and keep no old model beside the new one. | "Saves are hers: keeping old ones loading is a nicety, no real migration effort" (2026-11-11) against GOALS.md Saves 1, hers of 12-22: "Every line that ran in a 0.4 save still runs after converting, or the game tells the player what to change." The goal is later and is what we do. |
| 245-245 | keep | 72 -> 72 |  |  |
| 246-246 | too long | 468 -> 293 | - **Track principles** live in `docs/track-rules.md`: name the rule rows your task enforces, and treat a case it doesn't cover as a question<br>  about that file, never an ad-hoc call. What gives way to what: `player act > existing rails/routes staying put > cheapest automatic<br>  choice > looks`. | The 0.5 scope note is over: 0.5.1 is live. |
| 247-251 | keep | 183 -> 183 |  |  |

## trainworld/docs/orchestrator.md (28,568 -> 20,388)

| Lines | Verdict | Size | New wording | Note |
|---|---|---|---|---|
| 1-26 | keep | 1554 -> 1554 |  | Pointer to rule-history stays; the table is what keeps the other files unread until needed. |
| 27-30 | too long | 441 -> 176 | - **Agent count:** `TARGET_AGENTS`, `MAX_AGENTS` and `UPNEXT_MIN` in `tools/tasks.py`. Keep the board full whenever planned work is ready,<br>  and keep plans ahead of free slots. |  |
| 31-37 | stale | 866 -> 384 | - **Which model does what** (`tools/worker_models.py`):<br>  - Code: Neon (`gemini_agent.py`) for sim-only tasks, Astra (`codex_agent.py`) for the rest; Opus only when neither can. Neither needs<br>    rationing.<br>  - **Opus effort is medium for everything.** Pass `effort: medium` in the Agent call as printed. A task that fails its review twice or<br>    spins moves to high, and she is told. | Runs out tomorrow, 12-25. Nothing flips it by itself: `code_model` returns "opus" for all production code with no date and no sim-only branch, so somebody has to change the function on 12-25, with this text. |
| 38-45 | too long | 1022 -> 496 | - **Helium** (`--model helium`, a trial): a task of about 45 minutes or less whose plan or finding names the files and the<br>    change, and whose result a test, typecheck or count proves. Not track rules, routing, saves, demand or money, not a plan or a review,<br>    and not a task that has already failed once. Its builds get an Opus review; a second failed run moves the task to Neon. Also<br>    benchmark runs, sorting player reports and drafting a batch of tasks. Sonnet only when Helium can't. | "After its first five tasks, compare and tell her" is a one-time job, still owed (handoff "Owed to her"): it stays there. |
| 46-50 | too long | 399 -> 307 | - A change a player sees: an Opus visual review of its screenshots before landing; with new or changed player text, a Neon text<br>    review too. Player text, changelog, translations: Neon.<br>  - Read-only investigation (disk, triage, logs, a slow load): Neon through `gemini_audit.py`, never a Claude helper. | Contradicts agents.md 124: see there. |
| 51-58 | too long | 890 -> 603 | - Plans and specs: an Opus planner; the plan check by the other model (Neon on an Opus plan, Opus on a Gemini one). Major designs before<br>    they go to her, and architecture questions she asks: `claude_audit.py --model opus`; Carbon when Opus wrote it.<br>  - Code reviews: Neon on Astra and Opus builds, Opus on Neon builds. The close check: Neon on Astra and Opus builds, Astra on Neon<br>    builds.<br>  - No Fable, except a planning session she talks to herself (`docs/orchestrator/planning-session.md`).<br>  - A run that spins: a diagnosis first; it moves to Opus only with that diagnosis, and she is told. |  |
| 59-60 | stale | 201 -> 0 | (removed) | Ended 12-14 (DECISIONS.md 12-07: "for about a week"), and T-5757, T-5752 and T-5760 are all done. Also orchestrator.md 145 and orchestrator-world.md 11-12. |
| 61-61 | keep | 67 -> 67 |  |  |
| 62-63 | enforced | 233 -> 118 | - **Command output** is cut at 8,000 characters; the rest is in the file it names. Read whole docs with the Read tool. | `bashOutputMaxChars` in .claude/settings.json. |
| 64-70 | too long | 704 -> 374 | - **Where orchestrator sessions run:** the Claude desktop app, account 1. Background work runs as background shell commands and Monitor, a<br>  Claude review as `claude_audit.py --model opus`. Sessions message only sessions on their own account.<br>- **Claude memory:** off for trainworld. The memory index is still in your context and your builders': don't act on it, write none. |  |
| 71-82 | keep | 857 -> 857 |  | Line 74, "Aim for 2.5-5 hours of continuous work a session", goes if the compaction trial ends in a yes (question 3): a session now runs about a day. |
| 83-85 | enforced | 343 -> 210 | 5. **Commit at the end of a round** or when a snapshot build needs it. Push when the Stop hook says 50 commits are unpushed, nothing<br>   mid-landing; no ask. If the push is refused, mention it once and carry on. | `push_note` in .claude/hooks/orchestrator.py. |
| 86-94 | too long | 1275 -> 649 | 6. **Short final messages**, as plain markdown (a bold heading, a bold sub-heading per kind, bullets), never in a code block. Each question<br>   is written out whole, with enough to decide on it: no ask ids, task ids or "as I said". File each with `asks.py add` before the<br>   message goes out, one ask per question: the board is where she looks. Close an ask that is settled. **Ping her about the open ones**:<br>   in the first message after about 3 hours with any still open, and in each morning summary, list them all again, written out<br>   whole. No text before tool calls (she can't see it); after a close the Stop hook blocked, add only what is new. | Differs from her global file ("Asks from earlier messages that she hasn't answered yet are not repeated"); hers of 12-22, later, for the orchestrator only. Add "(overrides your global file here)". |
| 95-98 | keep | 334 -> 334 |  |  |
| 99-101 | enforced | 354 -> 174 | 9. **The handoff is state only**: `notes/handoff.md` "Next" is one block, rewritten in place, within the limit `tasks.py check` prints.<br>   Lessons and rules go in these docs. | `HANDOFF_LINES` in tools/tasks.py. The handoff skill has the shape. |
| 102-118 | keep | 1145 -> 1145 |  |  |
| 119-131 | stale | 1533 -> 785 | - **Core track model first**: among track tasks ready for a slot, one that changes the model underneath (one owner for a piece of state, a<br>  second copy deleted) goes before a fix to one symptom or a look, unless she is waiting on that fix to play. Work on what is built<br>  or how trains run outranks how lines and badges are drawn.<br>- **Aim for 2-3 track tasks at once**: plan the queue so each starts after what it builds on and their files don't overlap.<br>- **A bug an open simplification already fixes isn't chased**: add it as a line to that task's Context, move that task up, and tell her<br>  which task it waits on; a separate fix only when it reaches live players.<br>- **Keep several tasks running at once**: a task waiting on world data, a review or her is no reason for empty slots. | The named chain is finished: T-5881, T-6111, T-6107, T-5537 and T-5862 are all done. The rules hold without them. |
| 132-136 | too long | 377 -> 308 | - **A simplification slot** (a trial): at least one running agent always works on one (deleting an old model, folding a duplicate, a<br>  code-health finding), the most lines deleted first. It never gives up its slot to a feature or a non-urgent bug. Each day's summary<br>  gives the net lines of game code added. |  |
| 137-138 | contradicts | 438 -> 310 | - **A release holds nothing else up.** Before it has its own tree, new work keeps starting and finishing in trees, and a finished tree<br>  waiting only for the cut is released from the board. Once it has its tree, landings on master go on too. Only a timed speed run<br>  stops other builds, and only while it runs. | "A release cut holds landings, never starts" (12-20) against agents.md 52-55 (12-23, later): "once a release has its own tree, master is free, so landings and building for the next update go on through its checks". One rule here; agents.md keeps none. |
| 139-143 | stale | 553 -> 220 | - **World data holds nothing back for more than about 30 minutes**: when a landing or release step would wait longer on a world run, message<br>  world data "pause for T-x", wait for its reply, land, then message "landed". | Its target T-7301 is done (12-20): simulation landings no longer wait for a world run, so this is left for pipeline landings and freezes. |
| 144-146 | stale | 277 -> 257 | Only these hold a task back: agent count, file overlap (`tasks.py launch --files`), cores, a call that is hers. A blocker held back only<br>by a non-blocker that started less than about 15 minutes ago takes its slot: stop that one, and it goes back to Up next. | The tooling freeze is over. |
| 147-151 | keep | 48 -> 48 |  |  |
| 152-158 | too long | 792 -> 809 | - **Decide, as long as it's not extremely hard to reverse**, most of all when it blocks other work. Extremely hard to reverse means only:<br>  it reaches live players, it deletes something with no copy left, or it spends money. Everything else is reversible, however big: code<br>  on master, a plan, a look, a number, a landing that moves figures. Never re-ask what a plan she approved or her own words settle:<br>  answer a worker's `Ask Anita:` on such a point yourself. Record it in DECISIONS.md if someone might revisit it, and tell her after.<br>  Two kinds also get an ack (`asks.py add --title "ack: ..."`), and the work doesn't wait: a complicating factor added to demand, and a<br>  plan that adds a control, panel or tool or changes a rule a player reasons about (fares, capacity, routes, what track can be laid). | Takes in trainworld/CLAUDE.md 33-41. |
| 159-161 | too long | 364 -> 525 | - **A rule is never decided alone**: tell her the change in its wording, and make it only after her OK. Drop one that is the only sane<br>  reading of rules already there.<br>- **A new rule pays its way**: only for a mistake that happened twice, at the highest level that works (one owner for each piece of<br>  state, then a type, lint or check whose error names the fix, then a test, a written rule last). Drop a rule once its mistake can't<br>  happen. The rule goes in its file; the story, date and quote go in notes/rule-history.md. | Takes in trainworld/CLAUDE.md 126. The last sentence is new: change A for her. |
| 162-162 | keep | 118 -> 118 |  |  |
| 163-167 | too long | 519 -> 388 | - **Unasked visible extras wait**: anything a player would see that her words didn't ask for (a new control, box or shortcut, a side effect<br>  on something else the player owns) is cut from the plan, put to her as a plain question with a picture or exact steps, and built only<br>  on her yes. When she says "use discretion", decide those yourself. Refactors and consistency work need no ask. |  |
| 168-170 | keep | 297 -> 297 |  |  |
| 171-172 | too long | 263 -> 108 | - **No hotfixes unless she calls one**: a fix for live players goes in the next release; don't offer or ask. |  |
| 173-179 | keep | 369 -> 369 |  |  |
| 180-182 | keep | 348 -> 348 |  |  |
| 183-188 | too long | 762 -> 300 | - **Rule wording she approves is plain**: what the player does and what the game does, in everyday words, no internal terms. Every message<br>  that asks about a rule gives, each on its own line: what it fixes, the old wording, the new wording, and any other point, however<br>  often it was quoted before. |  |
| 189-191 | keep | 361 -> 361 |  |  |
| 192-193 | too long | 256 -> 385 | - **World data stays out of your messages**, even when its asks show in `asks.py list`: they are its own orchestrator's to raise.<br>- **Estimates** in real minutes of one agent, read from similar finished agents (`tools/agent_tokens.py stats`), never "agent-days"; Claude's<br>  guesses run long, Gemini's don't. No deadlines, and never a time for a release unless she asks in that message. | Takes in trainworld/CLAUDE.md 21-23. publish.md 63-64 repeats the release half. |
| 194-213 | keep | 1759 -> 1759 |  |  |
| 214-225 | too long | 1357 -> 530 | - **Diagnosis before rerun** (`tasks.py launch` counts and refuses): after any failed run (a worker timeout or failure, a failed review, a<br>  check failing on master, a job marked done whose output didn't change), a 10-30-line diagnosis comes before the next run: what the<br>  failed run assumed, the observation that tests it, what changes next. Never an identical retry. It runs on another model than the<br>  builder, never Astra: Neon for an Astra or Opus build, Opus for a Neon build. How to start one: `agents.md` "While it runs". | Commands (lines 218-225) move word for word to docs/orchestrator/agents.md "While it runs": needed only at a failure. |
| 226-233 | keep | 913 -> 913 |  |  |
| 234-239 | too long | 713 -> 508 | - **A routine step is refused or fails**: your form differs from the documented one. Put your exact command beside it, recent runs in<br>  `notes/launches.jsonl` and the deny rules in `.claude/settings.json`; fix the difference and carry on. Never the same action through<br>  another tool. Go to her only when nothing you can change clears it, and say what you compared. If she's away and real work waits,<br>  dig further first (a read-only Opus diagnosis, the last sessions' logs), and keep everything else moving. |  |
| 240-242 | too long | 347 -> 197 | - **Test builds and speed tests an agent asks for** are yours to run without asking her: on this PC, for its own task, within the free cores.<br>  Anything else an agent was refused goes to her first. | Last sentence contradicts agents.md 109-112 ("Worker permissions ... Tell her afterwards"): question 2 for her. |
| 243-244 | too long | 248 -> 234 | - **Edits under `maps/.claude`** (skills, hooks, settings) are refused to you: SendMessage the session titled "Trainsworld settings changer" (id from<br>  `list_sessions`) the exact change and her words asking for it; it asks her itself. | traps.md 40 says the same; it goes. |
| 245-251 | keep | 237 -> 237 |  |  |
| 252-261 | too long | 1122 -> 671 | - **Up next** holds at least `UPNEXT_MIN` ready tasks, each planned and checked (`tasks.py upnext`; `--trivial "<why>"` for one too simple to<br>  plan). Refill it on every sweep; the head of the longest chain always has a plan. Tasks waiting on her or on a running task don't<br>  excuse a short queue. If it can't be filled, tell her why (`upnext short "<reason>"`).<br>- **Closing a pull request** waits for her OK, and never without a comment: the reason, thankful rather than apologetic.<br>- **Test asks say how complete the fix is**: "partly fixed", and what still shows. A check on a player's save is an agent's to run; ask her<br>  only for what needs her eye or her own save. | `restore_game.py --yes` and replies to players: said in player-reports.md 22-24, which stays. |
| 262-266 | said twice | 336 -> 22 | ### At takeover start | takeover skill step 3 has it, at the moment it is needed. |
| 267-275 | too long | 1018 -> 519 | - **Pending board actions first**: `venv\Scripts\python.exe trainworld/board/watch.py pending`. Apply each you own (`"owner": "main"`), then<br>  `watch.py handled <ids> --by <you> --note "..."` (how each type applies: notes/T-3391.md "Stage 2"). A `pad-send` is her scratch pad: split<br>  it, merge duplicates, file the rest. New ones arrive as `[board, automatic]` messages, the watch's as `[watch, automatic]`.<br>- Then ask the old session for anything she told it in its tab that is not in `asks-log.jsonl` or the handoff. |  |
| 276-288 | too long | 1142 -> 691 | ### Your own cycling<br><br>This session keeps going through its compactions instead of handing over (world data hands over at 500k).<br><br>- **Before one**, which can come at any time: update notes/handoff.md now and then and commit it; don't check your own context size. Her<br>  words go in `scratch/orchestrator/her-words-<orchestrator>-<date>.md` as they come, verbatim.<br>- **After one**: read notes/handoff.md, this doc, today's her-words file and `handoff.py status` before acting. Where the handoff and the<br>  summary disagree, check the logs.<br>- **A fresh session** (`docs/orchestrator/handover.md`) only when she asks, when this one breaks or gets muddled, or about once a day at a<br>  quiet moment. | Contradicts the 500k hook text and the handoff skill ("start the successor"), and handover.md 31 ("Her words need no writing down as they come"). Question 3 for her: end the trial. If she says yes this text stands and those three change. |
| 289-300 | too long | 971 -> 679 | ### World data<br><br>It has its own orchestrator and doc, `docs/orchestrator-world.md`: `pipeline/`, `data/`, `tools/rebuildq.py`, `tools/country/`, freezes, and<br>`tasks.py` `WORLD_LINES`. Leave its agents' reports unread, and hand over (never restart) a world worker your watch calls quiet. Read<br>"From world data" in `notes/handoff.md` at every wakeup, deleting each line once acted on; what is for it goes to "From trainworld" in<br>`notes/handoff-world.md` (plus `SendMessage` when blocking). **Demand discussion goes there too**, demand acks and a worker's<br>`Ask Anita:` about demand figures included. You build and land the sim/ code it hands over, and run the landing's figure diff. |  |

## trainworld/docs/orchestrator/agents.md (16,065 -> 13,756)

| Lines | Verdict | Size | New wording | Note |
|---|---|---|---|---|
| 1-5 | keep | 287 -> 287 |  |  |
| 6-12 | too long | 477 -> 319 | ## Anita's laptop<br><br>Anything done there over ssh, timings included (`tools/ops/laptop_bench.mjs`), goes to a `general-purpose` agent; a `tw-builder` can't use ssh.<br>The brief names each job and what not to touch: it is her own computer, so no restart, no setting changed and none of her<br>programs closed without her word. |  |
| 13-16 | keep | 268 -> 268 |  |  |
| 17-22 | said twice | 655 -> 56 | - **Goals are checked at planning**: `tasks.md` "Goals". | Four copies: here, trainworld/CLAUDE.md 103-113, plan-check.md 21-25, planner-brief.md 9b. One full text in tasks.md; plan-check and planner-brief keep what the reader must answer. |
| 23-26 | too long | 464 -> 238 | - **Track rules are approved at planning**: a plan lists every track rule it adds, changes or removes, with the row's new wording, and goes to<br>  Anita before the task starts. A rule row the plan did not list goes to her after the landing. |  |
| 27-32 | keep | 922 -> 922 |  |  |
| 33-36 | keep | 535 -> 535 |  | Trial still running: 19 of 20 plans in notes/T-7323.md. Its own top says what happens after the 20th: judge it then, and keep or delete these lines. |
| 37-39 | keep | 213 -> 213 |  |  |
| 40-48 | too long | 696 -> 466 | ## Size<br><br>**A task is one landing.** When filing it and again before launching it, estimate its minutes from similar finished tasks<br>(`tools/agent_tokens.py stats`, `run_history.py`) and say so in its Context. Over about 150 minutes it is filed as separate tasks before it<br>starts, each one landing. Structural track work gets the split from an Opus planner, as part of its plan. When a task needs a<br>second run, consider whether it was sized wrong, and tell her which. |  |
| 49-50 | keep | 16 -> 16 |  |  |
| 51-51 | too long | 261 -> 184 | - **"Like it is now"**: when Anita says something should stay as it is, the task says "unchanged from today", never a number. Compare a picture<br>  with her own words before she sees it. |  |
| 52-55 | said twice | 526 -> 215 | - **Below the target**, the board watch's idle line names the top Up next task to start. Heavy agents (Rust builds, big saves) can fill the<br>  machine with fewer; start one when its work is ready, not to fill a slot. | The release half is the one rule in orchestrator.md 137. |
| 56-63 | keep | 935 -> 935 |  |  |
| 64-66 | too long | 328 -> 447 | - **Benchmarks an agent asks for** are run by a Helium worker, never from your own session: `tasks.py launch <name> --task T-123 --tree <tree><br>  --bench-only "Measure NYC edit time"` (no `--files`), then `gemini_agent.py start <name> --model helium`. Its command:<br>  `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/perf_bench.mjs run ..."`<br>  (same for `edit_bench.mjs`). | Takes in trainworld/CLAUDE.md 191-193. |
| 67-68 | keep | 400 -> 400 |  |  |
| 69-70 | stale | 165 -> 0 | (removed) | No builder or app session has an advisor (orchestrator.md 64-65). The one sentence to keep if a terminal session comes back: "only for a big design decision nobody has made". |
| 71-72 | too long | 326 -> 301 | - **Worktrees**: one per code agent (`checks/agent-tree.mjs new <name>`), removed when its agent is done. In the Claude app never tick its Worktree<br>  box. Keep sessions in one permission mode (a held cross-session message drops after 5 minutes), and the terminal `claude` on PATH for claude_agent.py. |  |
| 73-74 | keep | 34 -> 34 |  |  |
| 75-81 | enforced | 865 -> 280 | - **For a manual launch, give `tasks.py launch` `--files`**, as `path#fn1#fn2`, `#use` for imports, or `path#*` for a whole file; docs are ignored. It<br>  refuses what overlaps and names the owner. Commit the main tree's own edits to those files first, so the tree starts with them. | `checks/overlap.mjs` refuses folders, bare files and overlaps with a message that names the fix. Line 78 is in every brief. |
| 82-91 | keep | 806 -> 806 |  |  |
| 92-103 | keep | 1417 -> 1417 |  | Add under this heading the diagnosis commands from orchestrator.md 218-225, word for word. |
| 104-108 | keep | 501 -> 501 |  |  |
| 109-115 | contradicts | 830 -> 469 | - **Worker permissions**: when a worker should be allowed a command, give it to them (`tools/worker_allowlist.py` and the worker settings); don't<br>  route around it with helpers or stall the task. Someone else checks the new permission first (a Neon or Opus review: what it allows,<br>  what it could write or delete), and she is told afterwards in one line.<br>  Workers restore tracked files with `node trainworld/checks/agent-tree.mjs restore <tree> trainworld/<file> ...`. | Against orchestrator.md 242: "Anything else an agent was refused still goes to her first." Question 2 for her. The Astra footer sentence ("its first three completed runs") is long past. |
| 116-121 | keep | 622 -> 622 |  |  |
| 122-130 | contradicts | 868 -> 548 | ## Helpers<br><br>**Helpers write notes, docs and artifacts only.** Read-only digging goes to Neon through `gemini_audit.py`; an Agent-tool subagent is for a<br>plan, a diagnosis or work you need to message while it runs. Building, benchmarks and data copies are a builder's, in its own tree,<br>and it removes what it made before it reports. So the board shows a helper: `venv\Scripts\python.exe<br>trainworld/board/helpers.py add <name> --stage diagnosis\|planning\|helper [--task T-x] [--topic "..."]` when you start it,<br>`helpers.py end <name>` when it reports. | "Helpers are Agent-tool subagents for research, diagnosis, plans and reviews" (12-09) against orchestrator.md 49-50 (12-20, later): "Read-only investigation ... Neon through gemini_audit.py, never a Claude helper". |
| 131-135 | contradicts | 230 -> 130 | ## Reports<br><br>- A builder's report goes to the landing agent, one line each (`landing.md` "The landing agent"); it runs the review. | This says you run `close_check.py --review` on a builder report; landing.md 38 (12-22, later) says the landing agent does. Both doing it means two reviews. |
| 136-146 | too long | 1119 -> 967 | - They land in `notes/agent-reports/` (`reports.py`). Put each ASK ANITA line to her and file it with `reports.py show <id> --file-asks --by <you>`<br>  (`reports.py read`, `tasks.py done` and `close` refuse until then). One already answered, or settled by you from her recorded words,<br>  is filed and answered at once (`asks.py answer <id> --note "<who settled it, from what>"`). `reports.py read` each once acted on.<br>- A report from a detached worker or another session's agent arrives as `[report, automatic]` with its id. A builder ends with the session that<br>  started it, so that session stays until its builders land.<br>- A bug of hers with no save in Downloads: ask her for one, and list it under "Her saves" in docs/test-scenes.md with what it shows.<br>- TaskStop leftover background work once a report is in. A builder that stopped without handing back: `venv\Scripts\python.exe<br>  trainworld/tools/builder.py close <run> --why "<one line>"` before landing its tree. | Takes in the orchestrator half of trainworld/CLAUDE.md 211. |
| 147-159 | keep | 1271 -> 1271 |  | Line 157-159 "Her messenger: a claude2 tab": check with her that it still exists; every session is in the app on account 1 since 12-08. |

## trainworld/docs/orchestrator/tasks.md (4,425 -> 5,711)

| Lines | Verdict | Size | New wording | Note |
|---|---|---|---|---|
| 1-13 | keep | 905 -> 905 |  |  |
| 14-18 | too long | 483 -> 317 | 4. **Use one `{after:}` tag for open task ids, open ask ids or future releases**, joined with `and`. For a data task, queue its rebuild with the<br>   task id: the unfinished job holds the task. At most 1 hop of waiting for P1 tasks, except the stages of a split plan, which are<br>   their own tasks chained by `{after:}`. |  |
| 19-24 | keep | 643 -> 643 |  | Line 23-24 (12-22, ask her first when on the fence) reverses trainworld/CLAUDE.md 115 (12-10, "files it as an ack for her instead of a task"). Line 115 goes with the move. |
| 25-34 | keep | 946 -> 946 |  |  |
| 35-38 | keep | 56 -> 56 |  |  |
| 39-45 | too long | 612 -> 2064 | - `venv\Scripts\python.exe trainworld/tools/tasks.py` from the maps root (flags in its help): `start` only for a task picked up beyond a brief's<br>  (launch marks that one), `done <id> --outcome "..."`, `check` at the end of a round. By hand: grep TASKS.md and notes/asks.json for the<br>  id, close a parent whose last stage this was, name any other open task the work also did.<br>- A task stays held while its tree exists: an idle line naming a task whose run ended long ago points at a leftover tree.<br>- File only TODO.md's short-term section unless she points at an item; her words go in Context. A duplicate may be folded in without asking.<br>- **Task sweeps** each leave `notes/task-sweep-<date>.md`.<br><br>## Task fields<br><br>- Written to her and very short; leave out what you're unsure of. Example: notes/T-3394.md. Her words where short, cut to the part that asks.<br>- **Priorities**: P1 goes in the next release, P2 soon, P3 normal, P4 someday (set by her on the board; not counted as open).<br>- Rewrite a field, never append. A task that stays open becomes the part that's left (`finish --left`), with a Goal that says what the<br>  rest would still give a player. If that isn't worth doing, with a second opinion when unsure, close it.<br><br>## Goals<br><br>Hers, in `GOALS.md` (id: section initial and number, as T5). A task that serves one carries its tag (`tasks.py add --serves T5`); `tasks.py check`<br>lists open goals no open task serves. A goal is marked achieved only by her answered ask (`asks.py answer <id> --yes T5`).<br><br>**A plan or task that would make one less true** (a new refusal a player could meet counts for Track 4 and 9, however rare) goes to her as<br>a plain question quoting the goal, before it is planned further or launched. An ack is never the route, and her reply to a review<br>is not approval. The close check refuses the landing until `--goal-ok <her answered ask>`. The gap is never written into the docs as a<br>rule, and a task to close it is filed. For a Performance goal only a measured slowdown of about 2x, in something at least about<br>10% of players hit, counts. | Takes in trainworld/CLAUDE.md 99-125. The exception in lines 107-109 ("without asking only when it clearly helps other goals a lot ...") is left out: `close_check.py --goal-ok` takes only an answered ask, so nobody can use it. Question 4 for her. |
| 46-55 | keep | 773 -> 773 |  |  |

## trainworld/docs/orchestrator/landing.md (13,815 -> 9,127)

| Lines | Verdict | Size | New wording | Note |
|---|---|---|---|---|
| 1-17 | keep | 1205 -> 1205 |  |  |
| 18-25 | too long | 955 -> 647 | - The landing agent runs `venv/Scripts/python.exe trainworld/tools/close_check.py T-123 --review` in the background (`--tree <name>` for a tree other<br>  than t123). For simulation work it runs both Helium reads too; add the row to notes/T-7323.md.<br>- FIX sends the findings to the worker to verify; PASS leaves a final report unread for `agent-tree.mjs finish`. Send the printed message<br>  yourself for an Agent-tool builder. Settle PLAN CHANGE in the plan before resuming by hand. A failed review sends nothing: choose<br>  `--reviewer opus\|neon\|astra` to retry. `--hold` for a fresh worker or a `--left` landing, `--ask "<question>"` for another look. |  |
| 26-32 | keep | 803 -> 803 |  |  |
| 33-45 | keep | 1084 -> 1084 |  | In daily use (it lands finished work since 12-22). |
| 46-51 | too long | 409 -> 245 | ## Commits<br><br>- **Commit without asking**: explicit `trainworld/` paths (and root `serve.py` for board changes), one plain sentence (`git commit -m "..." --<br>  <paths>`, `git add` new files first). Check the staged diff of shared docs right before. | "Push maps master a couple of times a session" contradicts orchestrator.md 83 (at 50 unpushed commits, which the hook counts). The 50 stays. |
| 52-58 | too long | 1125 -> 866 | - **Game json** is never committed by hand: runs, joins and queue jobs sync it (`pipeline/run_commit.py sync`); by hand only when a report says sync was<br>  skipped or refused.<br>- **Shared files** (`notes/handoff*.md`, `TASKS.md`, `ARCHIVE.md`, `LINES.md`, `DECISIONS.md`): small edits, never rewritten wholesale; stage only<br>  your own lines (`checks/keep_hunks.py`), then commit with no `--` paths. The other orchestrator may have uncommitted lines there.<br>- **Uncommitted on purpose**: `TODO.md` (hers), `notes/asks-log.jsonl`, `board-live.json`, `orch-messages.jsonl`, `agent-rounds.json`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`.<br>- **Taking back a rule or doc change**: retype the lines by hand; revert a file only when it is many lines. | The handoff carries a second copy of "Uncommitted on purpose": the handoff's goes. |
| 59-63 | keep | 304 -> 304 |  |  |
| 64-70 | enforced | 601 -> 187 | - Each tree rebases, makes its commit and runs the checks that apply by itself; `finish` prints when it runs them again and why. Use<br>  `--skip-checks` only for a known failure on master. | What agent-tree.mjs does is in its header; the reader needs only what to do. |
| 71-85 | stale | 1651 -> 481 | - **Several simulation trees in one landing** (`--and`, up to four): hold the first for at most 30 minutes to collect others; app trees and a fix<br>  Anita waits for never wait. No tree in a group can use `--skip-checks`. A failed tree is set aside: read the final failures even when<br>  others landed. After publication, `finish` prints what is left to do (missing ledger rows, parked changelogs, WASM, removals); a tree<br>  that gained edits is kept and named: look before removing it. | The trial ends today (12-24, T-7324). Its own count.py gives about 0.63 full runs per simulation change since 12-21, against 1.17 before and a goal of under 0.6; reports waited 68 min against 41. (I guessed the start as 12-21 06:00 UTC.) Judge it, then keep this shorter text or delete lines 71-85 and the code. |
| 86-102 | too long | 1624 -> 535 | - Changes to save levels, conversions or load repair run `checks/held-saves.mjs --landing`; release prep checks all 40. A refusal lists the losses,<br>  the lines and the verdict file, and prints the command to approve specific routes (`--pin`, `--stopped`, `--rail-loss`, each with<br>  `--why "<decision and reason>"`; one save per flag). Compare with `--new <main tree's app/src/wasm/track>` to see whether master already<br>  fails. Approve only what Anita or a decision covers; `--all` only when she approves replacing the whole reference. | The full flag reference moves to the header of checks/held-saves.mjs, where whoever runs it looks. |
| 103-108 | keep | 587 -> 587 |  |  |
| 109-126 | too long | 2014 -> 730 | - **Not done stops it**: `finish` refuses while the report ends `Fate: left: ...` or the notes have a "not done" heading, and the close check<br>  (the other model reads goal, report, notes and diff) refuses what it finds unfinished. Answer it, never route around it: do the rest,<br>  land with `--left T-x "<what is left>"`, or file the rest and add `--rest T-y`. Never `tasks.py close` a landed code task. A left step<br>  only you can run: run it, and resume the worker to check it and report `Fate: done`.<br>- `--no-close-check "<why>"` only when both reviewers fail. `--goal-ok <ask id>` only for a `further away` verdict, with her answered ask.<br>- A `--task`'s notes with a `## Deletes` block are the `--deletes` file without the flag. | How close_check.py reuses, retries and picks reviewers is at its own top. |
| 127-139 | keep | 1440 -> 1440 |  |  |

## trainworld/docs/orchestrator/traps.md (3,874 -> 3,299)

| Lines | Verdict | Size | New wording | Note |
|---|---|---|---|---|
| 1-22 | keep | 1967 -> 1967 |  | Add after line 19: "`git stash` is shared by all trees: name it, apply by SHA, never a bare pop." (from trainworld/CLAUDE.md 148) |
| 23-24 | keep | 297 -> 297 |  |  |
| 25-34 | keep | 742 -> 742 |  |  |
| 35-39 | keep | 150 -> 150 |  |  |
| 40-41 | said twice | 270 -> 0 | (removed) | The settings route is orchestrator.md 243. The WebSearch cap is in the memory index, but trainworld has memory off: keep "WebSearch is capped at 200 a session, subagents included" as one line. |
| 42-48 | wrong reader | 442 -> 0 | (removed) | World data only: to docs/orchestrator-world.md "Runs". |

## trainworld/docs/orchestrator/handover.md (6,381 -> 4,850)

| Lines | Verdict | Size | New wording | Note |
|---|---|---|---|---|
| 1-10 | keep | 587 -> 587 |  | If the compaction trial ends in a yes: "One standby for trainworld, two for world data", with no trial wording. |
| 11-22 | keep | 1181 -> 1181 |  |  |
| 23-29 | too long | 512 -> 391 | ## Handing over<br><br>- **Worker trees are cleaned up every 12 hours** and at each handover: on the watch's `trees:` line, an agent goes through every tree with no<br>  agent on the board. It lands what is finished, files what is unfinished as a task that names the tree, and removes the rest with<br>  `agent-tree.mjs remove` after reading its diff. A tree it keeps is listed in the handoff with why. | board/watch.py 392 names this rule by its first words: keep "Worker trees are cleaned up". |
| 30-31 | contradicts | 273 -> 191 | - **Nothing of hers gets lost at a handover**: SendMessage the successor every decision, answer and request she gave this session, verbatim, or<br>  the path of the her-words file that has them. | "Her words need no writing down as they come" against orchestrator.md 283 "Her words go in ... her-words-<orchestrator>-<date>.md as they come, verbatim". |
| 32-39 | too long | 825 -> 394 | - **Close what she answered in chat before handing over**: `asks.py answer` with her words, and the successor checks the open asks against<br>  the her-words file at takeover. An answer left only in chat is asked again.<br>- **A workaround written into the handoff files a task to remove it**, in the same step.<br>- **The handoff file** holds only what is true now; its shape is in the `handoff` skill. |  |
| 40-43 | too long | 380 -> 167 | - **A handed-over session still answers her questions**, in full in its own tab, passes what she said and what it answered to the successor, and<br>  starts no new work. |  |
| 44-60 | keep | 1576 -> 1576 |  |  |
| 61-68 | too long | 1039 -> 355 | **Watchdog**: the app's scheduled task "trainworld orchestrator watchdog" (hourly, `tools/ops/orch_watchdog.py --app`) takes over a stall in the app.<br>The Windows task of the same name is off at her word (12-20) and is never turned back on without it; a stall the app's task can't take<br>waits for her. Last lines: `%TEMP%\claude-orchestrator\watchdog.json`. |  |

## trainworld/docs/orchestrator/track.md (3,617 -> 2,414)

| Lines | Verdict | Size | New wording | Note |
|---|---|---|---|---|
| 1-6 | keep | 168 -> 168 |  |  |
| 7-13 | stale | 815 -> 0 | (removed) | All of it is past: 0.5.0.3 shipped, 0.5.1 left the beta on 12-23 and 0.5.1.1 is live; T-6330, T-6299, T-6300, T-6301, T-6295 and T-6283 are done. The rework chain is no longer in the handoff's Next. Anything still wanted of the exit conditions is a goal in GOALS.md. |
| 14-16 | stale | 329 -> 185 | - **A single track is the only real unit** (rules in `docs/track-rules.md`). Check every track design and brief against it, and tell her when her own<br>  feedback would pull away from it. | "Anything we intend to do about track configuration goes in 0.5: never propose moving such work after it" ended with 0.5.1. |
| 17-22 | keep | 629 -> 629 |  |  |
| 23-29 | too long | 484 -> 241 | ## Which track tasks run together<br><br>- Structural and small track tasks run together as file overlap (`tasks.py launch --files`), agent count and cores allow, core track work first.<br>  Each route-moving landing's figure diff is run on its own. | "No lane rule" names a rule nobody reading now has seen. |
| 30-42 | keep | 1186 -> 1186 |  | Lines 32-34 ("most runs fail", check logs every 30 minutes) date from 12-06: check against notes/agent-tokens.jsonl whether track runs still fail that often. The automatic messages now cover spinning, failures and quiet agents. |

## trainworld/docs/orchestrator/player-reports.md (2,971 -> 2,971)

| Lines | Verdict | Size | New wording | Note |
|---|---|---|---|---|
| 1-35 | keep | 2970 -> 2970 |  | Line 31 names the weekly rule-file prune: goes if the size limit replaces it (see the end). |

## trainworld/docs/orchestrator/publish.md (19,603 -> 16,478)

| Lines | Verdict | Size | New wording | Note |
|---|---|---|---|---|
| 1-8 | keep | 303 -> 303 |  |  |
| 9-13 | too long | 594 -> 376 | - **When to rebuild 8800**: about once every 6 hours when something a player could notice has landed, sooner only if she asks; no smoke, no<br>  prompt, never held behind our own checks. Tell her it is ready and what to try; a fault found afterwards goes to her straight away.<br>  If the batch raises the save level, tell her a save made there may not load if a change is reverted. |  |
| 14-26 | keep | 1194 -> 1194 |  |  |
| 27-28 | stale | 291 -> 211 | **Only on master**: after a batch lands (fix or revert a commit that breaks master), with 1 `perf_bench` run on the typical save if it touched<br>loading or memory, judged on bytes and memory; and before a publish. | "smoke and perf_bench on both saves" here, "the bench, all three saves" in line 131: there are two judging saves since 12-24 (checks/player-saves.json). Step 10 is the one place. |
| 29-31 | keep | 601 -> 601 |  |  |
| 32-32 | stale | 239 -> 0 | (removed) | 0.5.1 is out. What is left of the old-saves list is T-7506 (its title and goal also still say "before 0.5.1"). |
| 33-35 | keep | 344 -> 344 |  |  |
| 36-43 | said twice | 794 -> 547 | ## Release prep<br><br>1. The release review ("Before asking for the yes", step 0), one fix round, one full text and translation sweep across all locales<br>   (`i18n.mjs` + player wording), then the checks there.<br>   Generate the translation job with `trainworld/tools/brief.py <task-id> --no-start --kind translate --files none --tree <release-tree>` and never rebase that tree.<br>   A source check that fails on the release branch isn't excused by the last release failing it too: say what a player would see, and<br>   bring over master's fix if one exists. | The adversarial pass over everything since the last publish is written here and again in lines 102-104. Give the change's Goal, not the builders' reports: move that to step 0. |
| 44-57 | keep | 1622 -> 1622 |  |  |
| 58-59 | too long | 189 -> 130 | When a beta merges into the main game, take `channel: "beta"` off that series' entries in app/src/ui/updates.ts on that branch. |  |
| 60-65 | too long | 752 -> 439 | She reads the unpublished changelog on the board, its one place: never put it in a file or message for her. The start-menu line is hers,<br>   written there too: publish what is there, never ask for it. A file of new text holds only what the board doesn't show.<br>4. When she asks when an update goes out, read `notes/release-timings.md`; otherwise say only what is left (docs/orchestrator.md "Telling<br>   her"). Add a row after each publish. |  |
| 66-71 | too long | 376 -> 156 | ## The full speed test<br><br>- **When**: before an update deploy, and after a change likely to move loading, trip calculation or memory. Otherwise don't run it. |  |
| 72-87 | keep | 2628 -> 2628 |  | Add at the end, from trainworld/CLAUDE.md 237-242: how to read it is notes/T-4025.md and T-7306.md, `edit_bench` is notes/T-4139.md, her Asia save is a stress test only. |
| 88-96 | keep | 570 -> 570 |  |  |
| 97-105 | keep | 1310 -> 1310 |  | Steps are numbered 0, 1, 2, 3, 5, 6 ...: renumber. |
| 106-111 | said twice | 1557 -> 377 | 1. **Changelog review** (`docs/changelog-style.md` "Workflow": the Neon pass, the blind reader, the rewrite). Before she is told the list is on the<br>   board, for a hotfix's short one too, and again after items are added. Log a summary to `notes/changelog-review.md`.<br>2. **Sections**: with 20 or more open lines `changelog.py publish` adds area headers and highlights by itself. | changelog-style.md Workflow has the three passes with their commands. |
| 112-129 | keep | 1950 -> 1950 |  |  |
| 130-135 | stale | 732 -> 561 | 9. The smoke, from the release tree with `$env:TW_CORES='4'` (light mode only): as under "Smoke" above.<br>10. **The bench, both judging saves** (`checks/player-saves.json`): `node trainworld/tools/perf_bench.mjs build <hash> --label <version>`, then `run<br>   artifacts/trainworld/perfbench/dist/<version> --label <version>`. Anything it flags on memory, bytes or solver work goes to her as a<br>   trade-off with the numbers, before the yes. Slower or faster comes only from "The full speed test". After the publish:<br>   `perf_bench.mjs published <version> <version>`. | "All three saves" and "about 40 minutes" are from before 12-24. |
| 136-151 | keep | 945 -> 945 |  |  |
| 152-156 | too long | 561 -> 389 | 6. **When a beta series goes live**, once `--verify` passes: check on the website that a save made in the beta is in the main game's list, then<br>   `tools/deploy.py --retire-beta` and push the website, on her word as any push. `trackBuild.ts` must name the released series in<br>   `MERGED_BETA` and the next one in `BETA_CHANNEL`; deploy.py refuses a beta from code that names another series. | 0.5 has done this; it returns with 0.6 (BETA_CHANNEL is "beta-0.6"). |
| 157-162 | stale | 504 -> 110 | ## Wiki pages for the website<br><br>**On hold** since 11-21, until she decides: notes/T-3447.md has the commands. | A month on hold. |
| 163-187 | keep | 1525 -> 1525 |  |  |

## trainworld/docs/orchestrator/plan-check.md (4,951 -> 4,648)

| Lines | Verdict | Size | New wording | Note |
|---|---|---|---|---|
| 1-6 | keep | 489 -> 489 |  |  |
| 7-7 | too long | 864 -> 561 | 1. Does a simpler model exist (fewer files, store once instead of repair)? "VERDICT: simplest" (`tasks.py launch` refuses a plan without it) or "simpler exists: ...". A plan that replaces a system and keeps the old one beside it is not simplest: old saves convert on load, and the old one is deleted in this landing or a named follow-up. Then the rule itself, where a player meets it: say it in one sentence a player could follow, list every exception, and what a player would lose without it: "rule: <sentence>; exceptions: none" or each with "keep" or "drop". |  |
| 8-20 | keep | 2450 -> 2450 |  |  |
| 21-27 | keep | 1144 -> 1144 |  | The reviewer needs its half of the goals rule here; it reads no other file for it. |

## trainworld/docs/orchestrator/planning-session.md (3,482 -> 3,482)

| Lines | Verdict | Size | New wording | Note |
|---|---|---|---|---|
| 1-47 | keep | 3481 -> 3481 |  | Used three times this week and short. Line 16 (Fable) is the exception orchestrator.md 56 names, not a contradiction. |

## trainworld/docs/orchestrator-world.md (19,861 -> 11,725)

| Lines | Verdict | Size | New wording | Note |
|---|---|---|---|---|
| 1-7 | too long | 392 -> 315 | # Orchestrating world data<br><br>For the world-data orchestrator. `/takeover trainworld world` reads it after trainworld/CLAUDE.md. Your plan: notes/handoff-world.md;<br>wherever docs/orchestrator.md, docs/orchestrator/ or `/handoff` say "handoff.md", read that file. Live state: `handoff.py status`,<br>`rebuildq.py status`. |  |
| 8-10 | keep | 291 -> 291 |  |  |
| 11-13 | stale | 198 -> 133 | - Shared with the trainworld orchestrator: TASKS.md through `tasks.py`, the agent count, the core cap. Each lands only its own area. | The tooling freeze ended 12-14. |
| 14-21 | keep | 631 -> 631 |  |  |
| 22-25 | enforced | 271 -> 0 | (removed) | `HANDOFF_WORLD_LINES` in tools/tasks.py checks the length; the handoff skill and orchestrator.md 99 say the rest. |
| 26-33 | too long | 961 -> 411 | ## Beside the trainworld orchestrator<br>- Hand-overs go through the files: "From world data" in notes/handoff.md, "From trainworld" in notes/handoff-world.md. Read your heading at<br>  every wakeup and delete a line once acted on. Write only when blocked or needing something; when blocked, also SendMessage it.<br>  Her board actions on world things, reports and watch lines come to you directly as automatic messages. |  |
| 34-38 | too long | 524 -> 299 | - After compacting, re-read this doc and notes/handoff-world.md: the reminder is only the trainworld orchestrator's.<br>- Never edit code yourself (brief a worker in a tree; the code guard refuses it, .json settings in pipeline/ excepted). Rebuild scripts and<br>  kits are a worker's or helper's job too. |  |
| 39-41 | said twice | 268 -> 0 | (removed) | agents.md "Starting one" and "Helpers". |
| 42-44 | too long | 300 -> 231 | - Both talk to Anita, each about its own area. **Demand discussions are yours**: talk demand questions and acks through with her and settle them;<br>  a change to the game's code goes to the trainworld orchestrator to build and land. |  |
| 45-58 | too long | 1344 -> 694 | ## Choosing world work<br>- Player priority: Japan (about 70% of players), then Europe, China, Indonesia, the Philippines, Korea, the US, the rest of East and<br>  Southeast Asia; other regions last unless a job blocks a publish.<br>- 6 cores, a ceiling: queue jobs, hand-run solves and your workers together (`cores.py` holds the `world` pool to 6; a hand claim joins with<br>  `--pool world`). Idle cores under 6 mean start the next job. `rebuildq.py cores 6` when nothing else of yours runs beside the queue, `cores 4`<br>  when you want 2 for a hand run. Work that needs 2 more behind a 6-core run waits for it to end; never stop the run for it unless she asks for that work first.<br>- Priorities are yours. |  |
| 59-61 | too long | 248 -> 193 | - A new country's docs after its solve (register rows, DECISIONS) are their own small task.<br>- No tooling tasks unless she asks: a repeat failure goes to her with the general fix you would file. |  |
| 62-64 | keep | 342 -> 342 |  |  |
| 65-73 | too long | 970 -> 519 | - Farm and family workers (T-7041), only for countries moving forward: when preparing a country's next solve, list it in borders.json<br>  `vulnerable_at_home` at 0.5 before its fit-board measure (docs/demand-worldwide.md; a scratch sweep sets the share first with<br>  `work_from_home.scale_pack(id, stem=<root>/data/packs/<id>)`). Only where farming is at least 7% of jobs (World Bank SL.AGR.EMPL.ZS):<br>  China and the Philippines in; Japan, the US, Europe, Korea and Canada off. Shipped countries stay off until that solve. |  |
| 74-80 | keep | 627 -> 627 |  |  |
| 81-94 | too long | 1522 -> 715 | - **No piecemeal rebuilds**: any rebuild in a country whose no-cut rebuild at its fitted reach hasn't run is held and folded into that<br>  country's no-cut rebuild, in player order.<br>  **A held job is work to prepare, not to park**: every country with a held fix has a task on the borders line for its no-cut conversion,<br>  and its status in notes/no-cut-plan.md "Countries with held fixes". Keep at least the next one in player order prepared; when its fit is<br>  ready, its held fixes and its no-cut solve go in as one queue job, at once. A rebuild of any member solves its whole unit, so the held<br>  fix's rebuild is that solve: no separate solve job. A question about an earlier country's result doesn't hold the next. |  |
| 95-98 | keep | 189 -> 189 |  |  |
| 99-101 | too long | 316 -> 222 | - Test small before hours: a run over about an hour starts only after its riskiest step has passed on the smallest case that shows it (the<br>  failed rows, one country, one solve), and runs only what the next decision needs. |  |
| 102-106 | keep | 506 -> 506 |  |  |
| 107-119 | too long | 1300 -> 623 | - Look at every run about 5 minutes and 2 hours in: its log and progress against where it should be. Any single step still going after an<br>  hour gets a read-only diagnosis at once.<br>- Every end inside the queue reaches you as a message from `rebuildq`, once `handoff.py status` has recorded your inbox (run it right after<br>  claiming the handoff). A session that gets a failure it didn't start acts on it or passes it on.<br>- A live solve still at or over 0.5% (`intercity.SETTLED`) after `SOLVE_STEPS` fails without writing; loosening either waits on her word, and a<br>  big flow shift from a solve or fit change is told to her. |  |
| 120-129 | too long | 995 -> 438 | - Spare cores go to the rebuild queue: `rebuildq.py add <file.json> [--before <id>]` after landing work that readies a job. Big figure changes go<br>  in with `hold` until she says yes. No strict order between countries: when the world cores are idle, lift whatever ready job is held<br>  only for ordering.<br>- **Plan ahead**: the next country's plan is written and checked before the current country's run starts, so the cores never wait on it. |  |
| 130-137 | keep | 765 -> 765 |  |  |
| 138-152 | too long | 1725 -> 863 | - **Pausing for a landing**: when the trainworld orchestrator asks, `rebuildq.py pause`, then `world_run.py stop <job-id>`, tell it at once, and<br>  resume when it says landed with `rebuildq.py again <id> --why "paused for <its task> landing"` and `rebuildq.py run`. Not stopped in 10<br>  minutes, or in a solve: `stop <job-id> --now` (safe in a build and in a solve, never in a kit's `retire` step or a solve's swap to live).<br>  Every country kit takes `-From <step>` and keeps an existing backup folder (brazil.ps1 is the model): set the job's `-From` to the step it<br>  stopped in before `again`. With no answer from you in 10 minutes the trainworld orchestrator runs these itself.<br>  The runner: `rebuildq.py run` in a .cmd through `tools/country/start_hidden.ps1`; after a STOP, land the fix or change the entry first<br>  (else `--why "<40+ char diagnosis or T-id>"`). |  |
| 153-157 | too long | 511 -> 337 | - Each wakeup, also run `rebuildq.py status` (and `world_run.py status` while a run is live) and `tools/stalled.py`, and put each stalled ask or queue<br>  failure to her as it says; a job she asks for gets an `asked` field (`{"on": "YYYY-MM-DD", "words": "..."}`). To her, a rebuild is<br>  named by country and city, never by a job id alone. |  |
| 158-174 | too long | 1819 -> 931 | - **Before a region's run**: (0) read notes/zone-fixes-by-country.md for the country and fold in every entry it has, or say in the job's note why<br>  one waits; strike what ships: it is the only place those are looked at. (1) Check each queue job's age, task, kind and places<br>  against the plan or registry. (2) Preview with `--dry` and check that every solve unit belongs to the region. (3) Measure the<br>  country's fit if it isn't on the board (`fit_board.py measure <cc> --label "..."`).<br>  **After**: tell her the three fit numbers' change against the with-cut game the country had before, labelled that way, never against<br>  "10 km". An expected result ships without her (`fit_board.py yes <cc>`), and so does one whose only miss is a low share of trips over<br>  10 km, down to 0.09. Any other miss or strange figure puts that country back to its copy from before the solve, and goes to<br>  her; it never holds up work in other places. |  |
| 175-181 | too long | 749 -> 207 | - **A major world change gets a changelog item** (`tools/changelog.py add`) when it first ships, never during release prep, under the release it<br>  shipped in; one missed is added to that release's own file. |  |
| 182-199 | too long | 1666 -> 550 | ## Cycling<br>When the hook's note says context passed 500k, bring notes/handoff-world.md current and SendMessage a `standby: world data A` or `B` session, by its<br>session id from `list_sessions`, "Please run /takeover trainworld world now (Skill takeover, args trainworld world)." With none left:<br>`next_orchestrator.py trainworld --role world` prints the `start_session` call; make it. Never ask her to start it: she may not be here.<br>Wind down as `/handoff` says. Standbys and the watchdog: docs/orchestrator/handover.md, which holds for this role too. |  |
| 200-201 | too long | 404 -> 226 | - **Before asking Anita about a design, read its task note's record of her answers**: a settled call is not asked again. When its figures have moved<br>  since, say which call, what she saw then and what it is now, in one review. | Sits under "Cycling" by accident: move to "Choosing world work". Holds for both orchestrators, so docs/orchestrator.md is the better home. |

## CLAUDE.md (3,135 -> 3,164)

| Lines | Verdict | Size | New wording | Note |
|---|---|---|---|---|
| 1-41 | keep | 2266 -> 2266 |  | The maps-wide file is in good shape. |
| 42-45 | too long | 364 -> 393 | Projects run by an orchestrator (trainworld, isochrone, noritetsu) keep its live state in `<project>/notes/handoff.md`: `/takeover <project>` starts one,<br>`/handoff` keeps the file current and covers winding down. Hooks (`.claude/hooks/orchestrator.py`) give each session its id, note a long context,<br>and stop a taken-over session starting new agents (an `in-flight:` description gets through). | "orchestrators then start their own successor" is not true for trainworld while it compacts instead. |
| 46-52 | keep | 502 -> 502 |  |  |

## .claude/skills/takeover/SKILL.md (8,022 -> 7,323)

| Lines | Verdict | Size | New wording | Note |
|---|---|---|---|---|
| 1-49 | keep | 4000 -> 4000 |  | Skill edits go through the settings changer session. |
| 50-56 | contradicts | 726 -> 537 | 3b. **Replace the standby you were** (trainworld, both roles). Read `trainworld/docs/orchestrator/handover.md` "Two standbys always" now. On her first<br>   turn after the takeover, if `list_sessions` shows fewer than that file's number for your role, start the replacement with the call<br>   `venv\Scripts\python.exe trainworld/tools/ops/next_orchestrator.py trainworld [--role world] --standby` prints. A turn begun by a message or an<br>   automatic event can't start one. Never propose a card for it, and never ask her to start or click one. | "if there are fewer than two for your role" against handover.md 8-9: one for trainworld, two for world data. |
| 57-80 | keep | 2513 -> 2513 |  |  |
| 81-91 | said twice | 779 -> 269 | While orchestrating, keep `notes/handoff.md` current as you go (the `handoff` skill). A project with no orchestrator doc: at every report and at<br>least every couple of hours, look over what is not done and start whatever can go ahead; hold back only for a stated reason. | orchestrator.md "Choosing what to start" and "Up next" say it for trainworld. |

## .claude/skills/handoff/SKILL.md (7,337 -> 6,932)

| Lines | Verdict | Size | New wording | Note |
|---|---|---|---|---|
| 1-19 | keep | 1185 -> 1185 |  |  |
| 20-30 | contradicts | 596 -> 532 | ## Cycling when the hook says 500k<br><br>- Trainworld's own orchestrator doesn't: it goes on through its compactions (docs/orchestrator.md "Your own cycling"). World data and<br>  other projects do.<br>- Only when the hook's note says so, never on your own estimate: finish anything mid-landing, bring this file current, and start the<br>  successor with the project's command. Keep starting agents right up to then; the successor adopts them.<br>- Once the new orchestrator messages you, wind down as "After another session takes over" below says. | It says to start the successor as docs/orchestrator.md "Your own cycling" describes, and that section says not to. The hook's own message (orchestrator.py 261-268) says the same and changes with it. |
| 31-103 | keep | 4070 -> 4070 |  |  |
| 104-108 | said twice | 485 -> 143 | - **Clean up worker trees**, the one exception to "start no new work": trainworld/docs/orchestrator/handover.md, "Worker trees are cleaned up". |  |
| 109-117 | keep | 997 -> 997 |  |  |

## .claude/skills/publish/SKILL.md (1,248 -> 1,248)

| Lines | Verdict | Size | New wording | Note |
|---|---|---|---|---|
| 1-17 | keep | 1247 -> 1247 |  | What good looks like: 1,248 characters, only what needs her word, the steps in one doc. |

## C:\Users\anita\.claude\CLAUDE.md (17,841, her own file, every project)

Every agent of every project gets it, trainworld builders included. Nothing here has to change; these are offers.

| Section | Verdict | Note |
|---|---|---|
| About me, Say so, Shape of the problem, Latin characters, Kaomoji, Asking questions | keep | |
| Final messages (4,647) | keep | One line would clear contradiction 16: "An orchestrator's own doc may say to list open asks again." |
| User-facing text (4,487) | keep | The largest part a code agent rarely needs. Moving it to its own file with a pointer would save it for most agents, but her other projects have no text review to catch an agent that skips the pointer. trainworld does. |
| Her own lists, Long-running commands, Blocked downloads | keep | |
| Git commits and pushes (1,328) | keep | "a couple of times a session" is the older form of trainworld's 50 commits; harmless. |
| Keep Bash commands auto-approvable (1,355) | keep, check | Written for sessions that stop at a permission prompt. In auto mode a check decides instead and the prefix rules matter less. Whether her other sessions still run without auto mode I can't see. |
| Gemini agents, Closing windows | keep | |
| Subagent model tier (1,506) | said twice | trainworld decides its own (orchestrator.md "Current settings": Helium took over Sonnet's work 12-21). Add "unless the project's doc sets its own split". |

## MEMORY.md, the index (13,782)

108 one-line entries, each pointing at a file. Memory is off for trainworld (12-15), but the index is still put into every session and subagent in maps, about
3,500 tokens each. Nothing in the repo switches it off for an app session or its subagents. No entry contradicts a trainworld rule except "[Rules and questions] ... don't re-ask", which
12-22 overrides for the orchestrator. Verdict: keep; a merge of the entries is the `consolidate-memory` skill's job and hers to start. Only the index was read, not the files.

## The builder's prompt (t7665, 10,665; made by tools/brief.py and tools/gemini_agent.py)

Of 264 builder transcripts in the last four days, the app loaded trainworld/CLAUDE.md by itself for 240 (it does when an agent opens a file under trainworld/), and 159 of those
also read it with the Read tool because the brief says to. That is the file twice, about 7,000 tokens each time.

| Prompt line | Verdict | Change |
|---|---|---|
| 3, "only on demand" and 32, "Read trainworld/CLAUDE.md first; it has the rules, which this brief doesn't repeat" | contradicts | Claude builders: "trainworld/CLAUDE.md loads by itself when you open a file in your tree; don't read it again." Neon and Astra: "Read trainworld/CLAUDE.md first." One sentence, set in gemini_agent.WORKER_RULES and brief.py 415. |
| 32, "Start from the code ..." | said twice | Keep "list every caller, reader and sibling in your plan" and "grep docs and wiki when you rename"; the rest is CLAUDE.md "Read before you run". |
| 13, one copy per rule, comments, no windows | said twice | In CLAUDE.md. Goes. |
| 14, player text | keep | Point at docs/text-style.md and docs/changelog-style.md once the rules move. |
| 22-24 and 53, the report | said twice | One paragraph at the end. |
| 38-43, what the landing runs | keep | The one copy; CLAUDE.md points here. |
| 50, a refused command | keep | |

## artifacts/trainworld/scratch/orchestrator/planner-brief.md (4,319)

Good shape. It sits in a scratch folder, outside git: a rule file every planner gets should be `docs/orchestrator/planner-brief.md`.

| Item | Verdict | Change |
|---|---|---|
| 1 and 2 | keep | A line break is missing between them ("(her 12-16).2."). |
| 4, deletes; 9a, 30 words | too long | Drop the quotes. "Say the rule, not its exceptions or history" is enough. |
| 9b, goals | said twice | "Goals: if the plan makes any goal in GOALS.md less true (a new refusal counts for Track 4 and 9), stop, say so at the top quoting the goal, and give the version that keeps it." |
| 10, "the builder (Gemini Neon for track work)" | stale | "the builder, per docs/orchestrator.md Current settings". Opus builds everything until 12-25. |

## Pointers that break when text moves

- brief.py 69 reads the budget table out of trainworld/CLAUDE.md: the table stays there, two columns, "Kind of change" as its head.
- brief.py 373 and 415, agent_cargo.py 1322: the names "A failing test" and "Read before you run" stay.
- gemini_agent.py 178 and its copies: CLAUDE.md "Player text" and "Changelog" become docs/text-style.md and docs/changelog-style.md.
- docs/text-style.md 40, docs/changelog-style.md 4, 12, 19: they send the reader to CLAUDE.md "Player text" for the words. Turn them round.
- docs/orchestrator/tasks.md 39 (CLAUDE.md "Done"), agents.md 21 (CLAUDE.md "Goals"), orchestrator.md 157 (CLAUDE.md "Decided, then acknowledged"), landing.md 136 (budget table).
- board/watch.py 392: handover.md "Worker trees are cleaned up" keeps its first words. test_watch.py checks them.
- .claude/hooks/orchestrator.py 189 and 264: "Your own context" and "Your own cycling" keep their names.
- Broken already: docs/adding-a-city-by-hand.md 10 and 265, docs/adding-a-country.md 10, tools/country/backup.py 15 name sections of CLAUDE.md that no longer exist ("Working here", "Keep your context lean", "Pack rebuilds").

## The big docs

Reads by Claude sessions and subagents in four days (828 transcripts; Neon and Astra not counted):

| File | Now | A month ago | Read whole | Read in part | Searches | Agents that read it |
|---|---|---|---|---|---|---|
| docs/track-and-service.md | 382,501 | 256,254 | 2 | 300 | 662 | 100 |
| docs/ui-panels.md | 224,665 | 188,208 | 2 | 104 | 229 | 40 |
| docs/ui-building.md | 157,804 | 118,204 | 0 | 46 | 115 | 21 |
| docs/ui-inspectors.md | 150,251 | 125,618 | 0 | 52 | 132 | 23 |
| docs/ui-map.md | 144,985 | 114,693 | 0 | 92 | 262 | 39 |
| docs/architecture.md | 133,324 | 90,911 | 0 | 82 | 243 | 35 |
| DECISIONS.md | 223,555 | 65,676 | 0 | 16 | 1,250 | 8 |
| docs/track-rules.md | 57,735 | new | 63 | 114 | 1,105 | 74 |
| trainworld/CLAUDE.md | 27,183 | 18,842 | 587 | 40 | 657 | 328, and loaded by itself for 574 |
| docs/orchestrator.md | 28,568 | 20,655 | 124 | 10 | 380 | 31 |

**The size is not a problem in practice.** Agents search and read a part, 5,000 to 9,500 characters at a time. The notes folder (7,695 .md files with its subfolders) and DECISIONS.md work the same way: found by
task id or word, never read through. DECISIONS.md has more than tripled in a month, and its limit per entry in `tasks.py check` keeps each hit short.

The two that would gain most:
1. **docs/track-and-service.md.** The most read, and the one that grew most. It has 951 task ids, and rules for today sit in the same sentence as how older saves are converted. "Track settings" (39,189) and "Scheduling" (34,082) are too long to read as a part.
   One task per section, those two first: rewrite to what is true now, move the history to notes/, put a conversion rule beside the save format in architecture.md, and leave to docs/track-rules.md what it already states. Splitting the file alone gains nothing, since nobody reads it whole.
   Safely: a list of every rule in the old section, each marked "kept at line n", "in track-rules row n", "moved to" or "wrong, the code does x"; the other model checks the list against the code; landed at once, because launches ignore docs and another tree may hold the same lines.
2. **docs/architecture.md, "App, map and basemap"** (40,456, no headings inside). Add about eight headings and change no text. No risk, and a search then lands in a part of 5,000.

docs/track-rules.md is worth watching: it is read whole, and by 74 agents. It has its own check (30 words a row).

## Why the two main files grew

- **trainworld/CLAUDE.md**: 18,842 on 11-24, 27,183 now, over 93 commits since 11-20: 409 lines added, 360 removed, so mostly rules rewritten longer. The 12-07 prune took out about 1,300 characters. Three kinds of additions: a new rule after one incident or one remark of hers, usually the
  same day (44 bracketed notes with her date); rules for one kind of reader put where everybody reads (goals and task fields about 2,000, changelog, benchmarks); and a second and third version of a rule beside the first (goals changed on 12-14, 12-16 and twice on 12-17, failing tests on 12-10, 12-14 and 12-21).
- **docs/orchestrator.md**: not a steady climb. It was 22,116 on 11-22, 36,550 on 12-13, cut to 19,060 on 12-14 (T-6546) and is back at 28,568 ten days later. Her quotes and dates in brackets are 2,587 of that, about a quarter of the ten days' growth. The rest is trials and temporary settings (Helium, Opus until 12-25, the compaction trial, the 30-minute rule) and rules with their story.
- **The 12-14 cut moved text more than it removed it.** The orchestrator docs together were 19,573 on 11-20, 75,446 on 12-12, 71,804 after the cut on 12-14, and 127,774 on 12-23.
- **There is already a weekly review of these files**, and it doesn't work. tools/recurring.py files "Weekly rule-file prune". It ran once (12-07; its list alone was 76,158 characters). T-6459, filed 12-14 at P3, was never started, and while it is open no new one is filed.
- **It costs more now** because the trainworld orchestrator compacts many times a day and rereads docs/orchestrator.md each time (124 whole reads in four days).

## What would keep it from happening again

**A size limit in `tasks.py check`, in characters, in place of the weekly review.** I think it works, for two reasons seen here: the handoff's limit took notes/handoff.md from 57,692 characters (12-07) to 8,598, and the limit on a DECISIONS.md entry holds.

- Beside `HANDOFF_LINES` in tools/tasks.py: trainworld/CLAUDE.md 15,000; docs/orchestrator.md 22,500; docs/orchestrator/*.md and docs/orchestrator-world.md together 85,000. About a tenth above the sizes after this cut.
- Characters, not lines: at 58 lines the handoff once held 13,600 characters, because the lines grew. One line of trainworld/CLAUDE.md is 685 characters today.
- One number for the whole folder, or text just moves next door, as on 12-14.
- The message says what to do: "drop or merge a rule, or move its story to notes/rule-history.md".
- Delete the `rules-prune` job from tools/recurring.py and close T-6459. One process less, not one more.

What it won't do: notice a rule that has expired or that contradicts another. For the first, a trial or a hold with an end date goes on a task, never only in a doc (T-7324 did this; the tooling freeze didn't, and stood ten days too long). For the second there is no cheap check: the limit only makes somebody read the file when it is full.
Set it only after the cut, or `check` fails from the first day and gets ignored.

## Trials and dates that end now

- **12-25**: Opus for all code. `code_model` in tools/worker_models.py returns "opus" for every production file, with no date and no branch for sim-only work. On 12-25 somebody has to change it, or it stays on Opus.
- **12-24**: landing simulation changes together (T-7324). Its count.py, with a start I guessed (12-21 06:00 UTC), gives 0.63 full test runs per change against 1.17 before; the goal was under 0.6. Reports waited 68 minutes on average against 41.
- **19 of 20 plans**: three Helium reads per simulation plan (T-7323).
- **Compaction instead of handing over** (12-21): question 3.
- T-7506's title and goal still say "before 0.5.1", which went out 12-23.

## Questions for Anita

1. A speed change that moves riders on some lines by more than 1%: does it wait for her, or does the orchestrator decide and tell her? (row trainworld/CLAUDE.md 233-242)
2. A worker is refused a command it needs: may the orchestrator allow it after a second model has checked it and tell her afterwards, or does it ask first? (agents.md 109-115, orchestrator.md 240-242)
3. Does the trainworld orchestrator keep going through compactions for good? notes/handoff-log.md: about 40 entries since 12-21, nothing lost; slips were one task id used twice, a landing called done that wasn't, and rereading up to 50 minutes late. (orchestrator.md 276-288, handoff skill 20-30, handover.md 1-10, 31, the hook)
4. A landing that makes a goal less true: always ask first? The exception can't be used today. (tasks.md "Goals")
5. Is moving her quotes and dates out of the rules into notes/rule-history.md fine, now and for new rules? (every "too long" row)
6. Is the claude2 messenger tab still in use? (agents.md 157-159)

## Not checked

- The memory files behind the index, .agents/skills/orchestrate-trainworld (the Gemini orchestrator's copy of some of these rules), and noritetsu's and isochrone's own docs.
- Whether Neon and Astra workers read trainworld/CLAUDE.md whole: their logs were not counted.
- "Keep" rows were read and compared with the other files; not every command in them was run. Every file and task they name was looked up: no file is missing.
- Whether track runs still fail as often as on 12-06 (track.md 32-34).

## Carried out 2026-12-24 (T-7698)

Her answers: a speedup that shifts riders is decided and then told to her; a refused command is allowed after a second model's check, and on the fence
she is asked; the main orchestrator goes on in one session, a fresh one about daily; the goal exception is dropped; quotes, dates and stories go to
notes/rule-history.md; the messenger tab and the second account go.

**Not applied yet: the rule files themselves.** Auto mode refused writing the new trainworld/CLAUDE.md, docs/orchestrator.md, docs/orchestrator/*.md and
maps CLAUDE.md. They still hold the old text of ae994df8b. The finished versions are in
`artifacts/trainworld/scratch/rules-draft/` and in `C:\Users\anita\AppData\Local\Temp\claude\s\706628693200\scratchpad\draft\`, one file each, the path with `/` as `_`
(`trainworld_docs_orchestrator_agents.md`). They differ from the table above where her answers or a clause worth keeping changed them. That folder also
holds the first drafts of the skills: use notes/rules-review-skills.md, not those. When they go in, lower `RULE_FILE_CHARS` in tools/tasks.py to
15000, 22500, 70000 and (with the world doc) 13000.

Applied: the texts moved into docs/text-style.md, docs/changelog-style.md, docs/demand.md, docs/world-run.md and the top of checks/held-saves.mjs (until the
rule files go in, those rules stand in both places); notes/rule-history.md; the brief's and the worker prompt's wording; the size check; recurring.py without the weekly
prune. Waiting for others: notes/rules-review-skills.md and notes/rules-review-world.md.

### Every rule dropped (not moved, not shortened)

| Rule | Where it stood | Why |
|---|---|---|
| Agents don't call the advisor; log your own advisor calls | CLAUDE.md, agents.md | No session or builder has an advisor |
| "Decided, then acknowledged" when unsure if work is worth it: file it as an ack | CLAUDE.md Tasks | Her later rule: ask her first |
| Without asking, when it clearly helps other goals a lot | CLAUDE.md Goals, agents.md | Her answer 4; the close check never allowed it |
| Keeping old saves loading is a nicety, no real migration effort | CLAUDE.md principles | Her later goal Saves 1 says the opposite |
| A shift over 1% of riders is her call | CLAUDE.md Performance | Her answer 1 |
| Re-read shared files right before editing | CLAUDE.md Doc rules | The Edit tool refuses a file changed since it was read |
| At most one light check every 4-5 minutes on background work | CLAUDE.md Waiting | "No sleep or polling loops" covers it |
| Don't call something impossible by a time; aim for the next release | CLAUDE.md Estimates | Follows from real minutes and no deadlines |
| Say in your report what you folded or removed when you add a rule | CLAUDE.md, A new rule pays its way | Workers don't add rules; the size limit forces the cut |
| Anita's 0.5 scope in notes/track-single-unit.md; all track configuration goes in 0.5, never later | CLAUDE.md, track.md | 0.5.1 is live |
| Tooling freeze, and its mentions | orchestrator.md, orchestrator-world.md | Ended 12-14 |
| Neon and Astra keep only what they are building, tests and checks while Opus codes | orchestrator.md settings | Ends 12-25, and code_model decides |
| After Helium's first five tasks compare it with Neon and tell her | orchestrator.md settings | A one-time job, in the handoff's "Owed to her" |
| 2.5-5 hours of continuous work a session | orchestrator.md | Her answer 3 |
| Log in handoff-log.md what a compaction lost; world data keeps its rule until the trial is judged | orchestrator.md cycling | The trial is over: her answer 3 |
| An idle watch line whose task is blocked means: start the next track task with a plan | orchestrator.md | "Keep several tasks running at once" covers it |
| The named chain tasks (T-5881, T-6111, T-6107, T-5537, T-5862) and target T-7301 | orchestrator.md | All done; the rules stand without them |
| A held release cut stops landings | orchestrator.md | Her later rule: once the release has its tree, landings go on |
| Plan the stage after each running chain task first; look over the order once a session | orchestrator.md Up next | The chain is finished; `tasks.py upnext` orders by the chain head |
| Sessions message only sessions on their own account; `--account 1/2` | orchestrator.md, handover.md | Her answer 6: one account at a time. The tool option stays |
| Her messenger: a claude2 tab | agents.md | Her answer 6 |
| Review the refused calls of Astra's first three runs | agents.md | Long past |
| The orchestrator runs close_check on a builder's report | agents.md | The landing agent does it |
| Helpers are Agent-tool subagents for research | agents.md | Later rule: Neon digs, through gemini_audit.py |
| An Agent-tool subagent has your permissions, so it can `git apply` or rebase | agents.md | Building in a tree is a builder's job |
| Larger tasks have been going faster | agents.md Size | An observation |
| At most 1 hop for P1, "a longer chain is one task with stages" | tasks.md | Against "one task is one landing"; the 1 hop stays |
| Push maps master a couple of times a session | landing.md | Against "push at 50 unpushed commits", which the hook counts |
| How a simulation group is tested, searched by halves and retried; how to stop the trial | landing.md | The tool does it and prints what to do. T-7324 is still to be judged |
| How the close check picks, reuses and retries reviewers | landing.md | At the top of close_check.py |
| Her words need no writing down as they come | handover.md | Against the her-words file, which is in use |
| After each playtest track two numbers: confirmed fixes, new bugs | track.md | Belonged to the finished rework chain |
| 0.5.0.3 includes features; beta exit conditions; the five must goals first | track.md | Shipped; what is still wanted is in GOALS.md |
| No lane rule | track.md | The lane it drops is forgotten |
| At release, pause new agents; smoke and bench on both saves | publish.md | Against "a release holds nothing else up"; the bench step has its own line |
| Before 0.5.1: every old-saves row closed | publish.md | 0.5.1 is out; T-7506 holds the rest |
| Flag anything more than 10% worse on CPU or solver time | publish.md bench | Seconds are judged only by the full speed test |
| How to rebuild the player wiki's website | publish.md | On hold; notes/T-3447.md has the commands |
| The weekly rule-file prune | player-reports.md, recurring.py | The size limit replaces it |
| Builders are started through builder.py; the handoff's 60 lines | orchestrator-world.md | Said in agents.md; `tasks.py check` enforces it |

### Decided differently from the table

- The table left quotes in the rows it kept; the new versions have none.
- Put back after the first draft cut them: report every number of a perf_bench run, screenshots from her mean the save is there, what counts as hard to
  reverse, `bench_hold.ps1` for Astra, the figure-diff script's last line, "tell her what changed" after the changelog review, and `handoff.py status` after claiming.
- After the second model's comparison (notes/rules-cut-check.md) every rule it missed is back, and so are conditions lost while shortening: "or overwrites", the
  three player waits, `scale_pack` without `stem` rewriting the live pack, what an expected result is, one repeat only for a run that never reached the
  code being tested, dropping a stash by name, the handoff's other sections staying, and a demand ask going to world data, not to her.
- The heading "Two standbys always" stays, with "(trainworld: one)": the skill and the world doc point at it.
- World data still hands over at 500k: question 3 was asked about the main orchestrator.
- The size limits are a little above today's sizes, not the new ones, so the check doesn't fail for everybody before the cut is in.
