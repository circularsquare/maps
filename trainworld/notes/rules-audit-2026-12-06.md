# Rules audit, 2026-12-06 (T-5524)

Read-only audit of every rule in the five rule files, against master `5579a239e`. Nothing was edited. Anita's short
version, holding only the delete rows and conflicts: `notes/rules-audit-for-anita.md`.

Sources (line numbers as of `5579a239e`): `trainworld/CLAUDE.md` (C, 236 lines), `trainworld/docs/orchestrator.md`
(O, 112), `trainworld/docs/orchestrator-ref.md` (R, 231), `GEMINI.md` at the maps root (G, 23), and
`.agents/skills/orchestrate-trainworld/SKILL.md` (S, 53). `.agents/` is outside the tree's sparse checkout, so S was
read from the main tree (`C:/Users/anita/projects/maps/.agents/...`).

Actions: **keep**; **merge** = the rule stays but in one place (named in the reason), or moves to the doc it belongs
in, or is shortened to the part no tool does; **delete** = goes entirely. Deletion criteria (Anita approved):
(a) one incident, not needed since; (b) contradicted by a later rule; (c) already enforced by a hook or tool;
(d) a knob that belongs only in orchestrator.md "Current settings". `rh:N` = `notes/rule-history.md` line N.

Enforcers checked in the code: `.claude/hooks/orchestrator.py` (`code_guard`, `agent_guard`, `read_nudge`, `intake`,
`reply_nudge`, `floor_block`/`_quiet_block`, `agent_budget` at 400k), `tools/ops/tree_guard.py` (TASKS, DECISIONS,
ARCHIVE, LINES in a tree), `tools/aws/guard.py`, `tools/tasks.py` (`FIELD_WORDS` 30/60/30, `HANDOFF_LINES` 240,
`MIN/TARGET/MAX_AGENTS` 2/5/8, launch circuit-breaker incl. 6-run/6-h `--anita-ok` ceiling), `tools/reports.py`
(`REPORT_LINES` "10-30 lines", used by `brief.py`, `claude_agent.py`, `gemini_agent.py`), `tools/agent_cargo.py`
(claims cores itself), `checks/agent-tree.mjs finish` (`--change`, `--left`/`--no-task`, line-limit, quick checks).

## trainworld/CLAUDE.md

| ID | Source | Rule (short) | Action | Reason |
|---|---|---|---|---|
| C01 | CLAUDE.md:3-5 | Own the code; fix the cause; keep it simple | keep | Core stance |
| C02 | CLAUDE.md:5-6 | Durable code and invariant fixes beat target dates, even when she nudges | merge | Same rule as O41 (orchestrator.md:85); one copy here, drop O41 |
| C03 | CLAUDE.md:6 | What the game is, and "waits for her word" calls, stay Anita's | keep | Pointer to C10 |
| C04 | CLAUDE.md:8-13 | Reading list: SPEC top/§1/§2/§11, wiki first, code-map, rule-history | keep | Entry point |
| C05 | CLAUDE.md:10 | Grep TASKS.md for your id, don't read it | keep | Every brief relies on it |
| C06 | CLAUDE.md:17 | Report 10-30 lines, `Ask Anita:` lines, detail in notes | keep | Single number source is `reports.py` `REPORT_LINES`; see conflict K4 |
| C07 | CLAUDE.md:18-19 | She doesn't read code: quote the value or name the place on 8800 | keep | Recurring |
| C08 | CLAUDE.md:20-21 | Estimates in real agent-minutes from `agent_tokens.py stats`; never "agent-days" | keep | rh:14, rh:31 |
| C09 | CLAUDE.md:21-22 | "Claude's guesses run pessimistic (Gemini's do not...)"; never call something impossible by a time | merge | Fold into C08 as one clause; the stats already correct the bias |
| C10 | CLAUDE.md:22 | No deadlines unless she gives one; aim for next release | keep | rh:14 |
| C11 | CLAUDE.md:23-24 | Time savings as a percent of the whole wait | keep | rh:32 |
| C12 | CLAUDE.md:28-31 | List of what waits for her word (publish, deploy, demand factor, build limits, open spec, big design) | keep | rh:15; the one copy R85/O32 should point to |
| C13 | CLAUDE.md:31-32 | Everything else: decide, record in DECISIONS if revisitable, tell her after | keep | |
| C14 | CLAUDE.md:32-33 | A slip gets a fix, not a new standing process | keep | The rule this audit applies |
| C15 | CLAUDE.md:37 | Voice: her global CLAUDE.md "User-facing text", wiki included | keep | |
| C16 | CLAUDE.md:37-40 | Word list: trips vs rides, "manually", "disembark", "segment", "reverse", "turn around" | keep | rh:24, rh:25, rh:33 |
| C17 | CLAUDE.md:41-44 | Speed wording: "loads", "shows up", "calculating trips", "uses N MB less memory" | keep | rh:16 |
| C18 | CLAUDE.md:45 | Reload/quit prompts save first ("Save and reload") | merge | A UI design rule from one call (her 11-28); belongs in `docs/ui-panels.md` "Look" |
| C19 | CLAUDE.md:46-47 | Watch object-as-subject and dropped words; gesture with no control gets a tag | keep | |
| C20 | CLAUDE.md:48-49 | List every in-game string old -> new; landing doesn't wait | keep | |
| C21 | CLAUDE.md:49 | Propose wording, never ask her to write it | keep | |
| C22 | CLAUDE.md:49-51 | Not reviewed: wiki, names, docs, commits, reused text | keep | rh:23 |
| C23 | CLAUDE.md:51-52 | Changelog items not asked at landing; publish waits for her OK on new text | keep | rh:17 |
| C24 | CLAUDE.md:53-54 | One raw changelog item for a player-noticeable change; when in doubt none | keep | rh:19 |
| C25 | CLAUDE.md:55 | `changelog.py add` command line | keep | |
| C26 | CLAUDE.md:56 | Plain factual sentences; polish in Neon batch pass; "avoid LLMisms" | merge | "avoid LLMisms" repeats the clause before it and `docs/changelog-style.md`; keep the first half |
| C27 | CLAUDE.md:57-58 | No "uses less memory" item when release memory went up | merge | One call (her 11-24); belongs in `docs/changelog-style.md` that the Neon pass applies |
| C28 | CLAUDE.md:59-60 | Areas list; fix = area + `--fix` | keep | |
| C29 | CLAUDE.md:61 | `--note` provenance for folding | keep | |
| C30 | CLAUDE.md:62-63 | No item for internals, too-fiddly changes, tooltip/alert text | keep | rh:21, rh:22 |
| C31 | CLAUDE.md:67-79 | Files table (who edits what) | keep | |
| C32 | CLAUDE.md:78 | TODO.md is Anita's only | keep | Not hook-enforced |
| C33 | CLAUDE.md:83-85 | Spec says what is true now; rewrite, never "Update:"; section >150 lines moves to docs | keep | |
| C34 | CLAUDE.md:84-85 | Small UI tweak changes a doc only if a rule changed; wiki page follows its rule | keep | |
| C35 | CLAUDE.md:86 | Touch only your section; read sections | keep | |
| C36 | CLAUDE.md:87-88 | Docs hold rules and deciding numbers; measurements in notes | keep | |
| C37 | CLAUDE.md:89-90 | Comments only for a why; never what or history | keep | Brief preamble repeats it (brief.py), fine |
| C38 | CLAUDE.md:91 | ARCHIVE grepped, never read whole; entry format | keep | |
| C39 | CLAUDE.md:92-93 | DECISIONS: what qualifies is at its top | keep | |
| C40 | CLAUDE.md:94 | Tasks written to her, very short; leave out what you're unsure of | keep | rh:26 |
| C41 | CLAUDE.md:95-100 | Head-line and field format (`- T-012 [P2] {L:slug}`, field order) | delete | (c) `tasks.py add`/`left` write the format and `tasks.py check` flags malformed lines |
| C42 | CLAUDE.md:101-102 | Priorities P1-P4; someday = P4 | keep | |
| C43 | CLAUDE.md:103-104 | Use only your brief's ids; file with `tasks.py add` (works from a tree) | keep | |
| C44 | CLAUDE.md:105-106 | `tasks.py start` only for an extra task; `done`; `check` | keep | |
| C45 | CLAUDE.md:107-108 | Word limits 30/60/30 plus the "middle task is 23 words" justification | delete | (c) `tasks.py` `FIELD_WORDS` enforces; the statistic is dead weight |
| C46 | CLAUDE.md:109 | Longer detail in notes/T-###.md; keep her words short | keep | |
| C47 | CLAUDE.md:110-112 | Rewrite fields, never append; `tasks.py left`; `finish --left`/`--no-task` | merge | Keep "rewrite, use `tasks.py left`"; the `finish` clause is R70's and is enforced |
| C48 | CLAUDE.md:113 | A left task restates Goal as player value; orchestrator judges | merge | Same rule as R69 (orchestrator-ref.md:137); keep one copy (here) |
| C49 | CLAUDE.md:114-118 | Done definition (runs, spec matches, probes gone, archived, close parent, new work = new task) | keep | |
| C50 | CLAUDE.md:119 | Shared files: re-read, small edits, never rewrite TASKS/DECISIONS/ARCHIVE wholesale | keep | |
| C51 | CLAUDE.md:120-121 | In a tree, TASKS/DECISIONS/ARCHIVE/LINES are never edited (hook refuses) | delete | (c) `tree_guard.py` refuses it with its own message |
| C52 | CLAUDE.md:121-122 | Changelog items in a tree are `<tree>-1` until landing numbers them | delete | (c) `changelog.py` and `finish` do it; a fact, not a rule |
| C53 | CLAUDE.md:122 | Never edit docs with PowerShell 5.1 Get-Content/Set-Content | keep | rh:44; not enforced for workers |
| C54 | CLAUDE.md:123-124 | notes/ is the agents'; outputs in artifacts/; dead links in notes/archive/ | keep | |
| C55 | CLAUDE.md:125-126 | Data register cell updated when a source is used/ruled out | merge | A "when X, update Y" item; belongs in `docs/checklists.md` |
| C56 | CLAUDE.md:130 | `git status` and "taking" marks first; leave others' files | keep | G11 duplicates it |
| C57 | CLAUDE.md:131-133 | Own Vite on 6100-6199; 8800 is hers; run from your tree | keep | |
| C58 | CLAUDE.md:134-135 | Worktrees only via `agent-tree.mjs`; forced remove deletes shared links | keep | rh:35, rh:83 |
| C59 | CLAUDE.md:135-137 | Tree is sparse (T-4672); Rust build folder copied at first `agent_cargo.py` run | delete | (c) description of what the tools do, not a rule |
| C60 | CLAUDE.md:137-139 | Conflict in a tree: decide text, `git add`, `agent-tree.mjs continue` | keep | R78 repeats it |
| C61 | CLAUDE.md:140-142 | Probe with `play.mjs`; standing checks through `checks/lib/play.mjs`; reads in `reads.mjs` | keep | |
| C62 | CLAUDE.md:143 | Real save is `T-007-real-nyc.save`; `?new=1` writes no slot | keep | |
| C63 | CLAUDE.md:144-145 | Typecheck command; no full builds, no commits | keep | |
| C64 | CLAUDE.md:146-147 | Rust: `agent_cargo.py test/check/wasm`, not `npm run wasm` | keep | rh:38 |
| C65 | CLAUDE.md:148 | "Your tests link differently from the shipped build (DECISIONS 2026-11-18)" | delete | Fact recorded in DECISIONS; no action follows from it |
| C66 | CLAUDE.md:148-149 | Add a WASM function in Rust before app code calls it | keep | |
| C67 | CLAUDE.md:150-151 | Core cap is the ledger; a claim waits at the cap | delete | (c) `cores.py` waits at the cap itself (rh:37, T-4108) |
| C68 | CLAUDE.md:151-152 | Playwright checks claim themselves; claim by hand for pipeline, **Rust** and own-browser scripts | merge | Contradicted by the tool: `agent_cargo.py` claims its own cores (its docstring line 2). Drop "Rust" from the hand list |
| C69 | CLAUDE.md:152 | A page's demand workers ~1 core each: cap them to your claim | keep | |
| C70 | CLAUDE.md:153 | Data runs/packs/AWS: read world-run.md top first | keep | |
| C71 | CLAUDE.md:154-155 | No `cmd /c start ... /b` through Git Bash | delete | (a) one incident (rh:42), not repeated; Traps section is the place if kept |
| C72 | CLAUDE.md:155-157 | No windows: `windowsHide`/`CREATE_NO_WINDOW`, never `DETACHED_PROCESS` | keep | rh:27; every brief restates it, no tool enforces |
| C73 | CLAUDE.md:158-160 | One copy per rule; name existing copies in report | keep | |
| C74 | CLAUDE.md:161-163 | Advisor only for big undecided designs; say whether you called it | merge | See conflict K7 (Fable in Current settings); one copy with R23 |
| C75 | CLAUDE.md:164 | Refused permission: make it safer and retry | keep | |
| C76 | CLAUDE.md:165-166 | Stop at a clean point if work outgrows a context: finish stage, file the rest | keep | |
| C77 | CLAUDE.md:166-167 | At the 400k hook note: finish the step, write state, report | delete | (c) `orchestrator.py` `agent_budget` delivers exactly this instruction at 400k |
| C78 | CLAUDE.md:168-170 | Read before you run: start from the code, follow the player's action, fix the cause | keep | rh:11 |
| C79 | CLAUDE.md:170-172 | State the invariant before coding; unify instead of stacking a branch | keep | Same as O40 parts 1-2; this is the one copy |
| C80 | CLAUDE.md:172 | Report leads with the reasoning and invariant | keep | |
| C81 | CLAUDE.md:172-173 | A test confirms a claim; it never hunts | keep | Conflict K1 with O40 part 3 |
| C82 | CLAUDE.md:174-175 | No sleep/poll loops: `wait.mjs` ≤170 s, `wait.final()` | keep | |
| C83 | CLAUDE.md:175-176 | Never end turn while something you need runs | keep | |
| C84 | CLAUDE.md:176-177 | Background work: ≤1 light check per 4-5 min | keep | |
| C85 | CLAUDE.md:177-178 | Final checks write a log; wait and read before reporting | keep | |
| C86 | CLAUDE.md:179-188 | Testing and measuring budget table | keep | |
| C87 | CLAUDE.md:189 | ≤2 benchmark runs per tree; no re-runs for noise | keep | |
| C88 | CLAUDE.md:189-190 | Don't build the old version; compare master's stored numbers | keep | |
| C89 | CLAUDE.md:190-192 | Timing runs through `bench_hold.ps1` | keep | R41 duplicates it; this is the one copy |
| C90 | CLAUDE.md:192-193 | Big saves only when the brief names them, 1 run | keep | |
| C91 | CLAUDE.md:193 | Breadth is the batch review's and release's | delete | Says only "see R63"; C86/C87 already bound the tree |
| C92 | CLAUDE.md:194 | No smoke/standing checks in a tree, except save checks | keep | rh:100 |
| C93 | CLAUDE.md:194-195 | Standing check only for a real bug that could come back; grep INDEX first | keep | |
| C94 | CLAUDE.md:195-196 | End report with benchmark runs and game-check minutes | keep | |
| C95 | CLAUDE.md:197-199 | Unit tests only when they save more time than they cost | keep | rh:29; conflict K1 |
| C96 | CLAUDE.md:199 | One-off scripts in scratchpad, never checks/ | keep | |
| C97 | CLAUDE.md:200-203 | Her bug: read description/diag/code first; reproduce small only if unclear | keep | |
| C98 | CLAUDE.md:207-208 | Whole world first, tier 0; tailor later | keep | |
| C99 | CLAUDE.md:209-210 | Demand simple; rail-share targets A ≥85%, B ≥50%; complications to her | keep | rh:30 |
| C100 | CLAUDE.md:211 | A demand rule change updates `docs/demand-worldwide.md` | merge | A "when X, update Y" item: `docs/checklists.md` |
| C101 | CLAUDE.md:212-213 | Every demand task has a "done when"; stop when met | keep | |
| C102 | CLAUDE.md:214-217 | General sources; local factors where figures show a gap; look outward | keep | rh:30 |
| C103 | CLAUDE.md:218-219 | Performance: quantify, biggest first; approximations named in DECISIONS | keep | |
| C104 | CLAUDE.md:219 | Speed measured on real saves only | keep | rh:39 |
| C105 | CLAUDE.md:219-222 | No bit-exact rule; report the shift on NYC; aim ≤1%; bigger is hers | keep | |
| C106 | CLAUDE.md:222-224 | Report all perf_bench numbers; >10% worse on any goes to her | keep | |
| C107 | CLAUDE.md:224-226 | She plays Cores on Auto; test Auto and a picked count after big loading changes | keep | |
| C108 | CLAUDE.md:226-227 | Asia save stress-only; `edit_bench` notes link | merge | Fold into C90 (big saves) |
| C109 | CLAUDE.md:228 | Simple prices: base plus per km | keep | |
| C110 | CLAUDE.md:229 | Saves are hers; no migration effort | keep | |
| C111 | CLAUDE.md:230 | UI principles live in `docs/ui-panels.md` | keep | Pointer |
| C112 | CLAUDE.md:231 | Track principles: single unit + precedence; keep at foreground | keep | The one copy; O36/O37 duplicate it |
| C113 | CLAUDE.md:235-236 | Build stack and build-order pointer | keep | |

## trainworld/docs/orchestrator.md

| ID | Source | Rule (short) | Action | Reason |
|---|---|---|---|---|
| O01 | orchestrator.md:3-7 | Reads after CLAUDE.md; `handoff.py status [--wake]`; pointers | keep | |
| O02 | orchestrator.md:9 | Current settings is the one place for knobs; never copy to DECISIONS/handoff | keep | |
| O03 | orchestrator.md:11 | Scope: deletion & simplification roadmap | keep | Knob |
| O04 | orchestrator.md:12 | Agent floor numbers, and the `tasks.py` constants restated in parentheses | merge | Knob stays; the parenthetical copy of `tasks.py:73` is a second copy (C73) |
| O05 | orchestrator.md:12 | Floor counts lanes; never a 2nd writer in a lane; `allow-fewer` | keep | R10 duplicates it |
| O06 | orchestrator.md:14 | Fable ↔ Carbon review of major designs | keep | Knob; conflict K7 |
| O07 | orchestrator.md:15 | Claude Opus default implementation and review of Gemini work | keep | Knob |
| O08 | orchestrator.md:16 | Neon for fast work, all player text & changelog, review of Claude work | keep | Knob |
| O09 | orchestrator.md:17 | Hydrogen vs Sonnet trial; ~50/50 Claude/Gemini | keep | Knob |
| O10 | orchestrator.md:18 | Core cap = `cores.py list`, only on her explicit word | keep | O19 duplicates it |
| O11 | orchestrator.md:19 | Rebuild 8800 right after landings; never gated on browser checks | keep | R56 duplicates it |
| O12 | orchestrator.md:23 | 2.5-5 h per session; orchestrate and answer her only | keep | S03 duplicates it |
| O13 | orchestrator.md:25 | When she writes, answer her first | keep | rh:56, rh:95 |
| O14 | orchestrator.md:26-28 | Delegate, don't investigate; anything over a minute in the background | keep | rh:95, rh:123; conflict K3 |
| O15 | orchestrator.md:28-29 | "Hooks block code edits and nudge on context, output and code reads" | delete | (c) `code_guard`, `intake`, `read_nudge` tell the orchestrator themselves |
| O16 | orchestrator.md:30-31 | Never poll; one wakeup; `--wake` and open more only for what it shows | keep | |
| O17 | orchestrator.md:32-33 | Count before each start; "above 10 asked first" | merge | Count rule stays; "above 10" is a knob and contradicts `MAX_AGENTS = 8` (conflict K8) |
| O18 | orchestrator.md:33-34 | Stop hook refuses the turn when the floor says start, once per 5 min (T-4667) | delete | (c) `floor_block` does this |
| O19 | orchestrator.md:35-36 | Core cap only on her word; not daytime, not overnight max | delete | Duplicate of O10 (rh:103-105) |
| O20 | orchestrator.md:37 | Short briefs: point to CLAUDE.md, never restate or paste task blocks | merge | `brief.py` writes the brief; keep one line "use brief.py" (rh:123) |
| O21 | orchestrator.md:38 | Handoff holds plan, her words, judgement; never live state | keep | rh:123 |
| O22 | orchestrator.md:39-40 | Commit at the end of a round, folded together | keep | rh:123 |
| O23 | orchestrator.md:41-42 | Short final messages; For you repeats every unanswered ask until she replies | keep | T-5502; rh:61 says the opposite and is stale (conflict K9) |
| O24 | orchestrator.md:42 | No text before tool calls; one message at the end; after a blocked close only what's new | keep | |
| O25 | orchestrator.md:43-44 | Read only verdict lines; pass the path; after Gemini review the file list is enough | keep | Conflict K3 |
| O26 | orchestrator.md:45-46 | Don't read files inside a tree (10k tokens of CLAUDE.md) | keep | rh:127 |
| O27 | orchestrator.md:50-59 | "Before you act": which ref section to read when | keep | |
| O28 | orchestrator.md:63-66 | Board inbox under Monitor; apply pending; `handled`; pad-send at once | keep | |
| O29 | orchestrator.md:67-68 | Cores 0-1 hers: run `reserve_cores.ps1 -All -Loop 30` | keep | rh:102 |
| O30 | orchestrator.md:72-74 | Her ask: grep `repeats.md` and ARCHIVE first; then queue; asking is not a start | keep | rh:118 |
| O31 | orchestrator.md:75-77 | Her calls: ask and wait (incl. restore `--yes`, player replies); PR close comment, normal capitals, waits for her OK | keep | rh:134; restore part duplicated by R93 |
| O32 | orchestrator.md:78 | Her lasting calls in DECISIONS; temporary holds on tasks | keep | rh:121 |
| O33 | orchestrator.md:79 | Biggest cost first, fixed now | keep | rh:119 |
| O34 | orchestrator.md:80 | Her asks aren't gospel: say so and ask intent | keep | |
| O35 | orchestrator.md:81 | Single track is the only real unit; all track config work in 0.5 | merge | Principle is C112's; keep only "check every track brief against it" and the 0.5 clause |
| O36 | orchestrator.md:82 | Track rule precedence 1-4 | delete | Duplicate of C112 (same list, same "only cautiously with her approval") |
| O37 | orchestrator.md:83 | No unplanned divergences; follow NIMBY/TF2 and physics; only planned divergence is auto-laid crossovers | keep | Conflict K5 (track-rules.md lists two) |
| O38 | orchestrator.md:83 | No special-case `if` to keep a brittle test green; flag tests for update/deletion | keep | |
| O39 | orchestrator.md:84 | "invariant fix" ritual (1) state invariant (2) unify (3) property test over the whole class | merge | (1)-(2) are C79; keep the keyword and (3); conflict K1 |
| O40 | orchestrator.md:85 | Invariant fixes beat target dates | delete | Duplicate of C02 |
| O41 | orchestrator.md:86 | 2 fix/review rounds per tree, then diagnose; plain-English write-up before a 3rd patch | merge | Overlaps O42 (2 runs or 2 h); make one breaker rule |
| O42 | orchestrator.md:87 | Retry circuit-breaker: 3rd run or >2 h needs `--diagnosis`; RECONSIDER + NOTIFY ANITA | merge | (c) `tasks.py launch` enforces and prints the instruction; prose misses the 6-run/6-h `--anita-ok` ceiling (commit a7d2cef99). Keep one line pointing at the tool |
| O43 | orchestrator.md:87 | Workers may `git rm` within `git_rm_guard.py` | delete | (c) `git_rm_guard.py` enforces; a worker permission misplaced in the orchestrator file |
| O44 | orchestrator.md:88 | One ID per landing; the nine rules are in the reference | delete | Duplicate of R02-R10 |
| O45 | orchestrator.md:88 | `{after:X}` only when the whole task can't start; never bury an independent slice | delete | Duplicate of R05/R12 (the reference holds the task-filing rules) |
| O46 | orchestrator.md:88 | handoff `## Next` as a 3-lane runway | keep | |
| O47 | orchestrator.md:89 | After any failure: diagnose why and change strategy; never an identical retry | keep | Conflict K3 |
| O48 | orchestrator.md:89 | Propose a lightweight tooling fix, filtered against DECISIONS/rule-history | keep | |
| O49 | orchestrator.md:93 | Hand over at ~500k, day or night; keep starting agents until then | keep | rh:55 |
| O50 | orchestrator.md:94-96 | Standby session from `notes/standby.txt`: SendMessage it, delete its line | keep | rh:93 |
| O51 | orchestrator.md:96-99 | Else `next_orchestrator.py --advisor fable`; Windows Terminal; `--account` | keep | rh:94 |
| O52 | orchestrator.md:100 | Watchdog: what it watches and when it starts a successor | delete | (c) describes `orch_watchdog.py` (notes/T-4582.md, T-5308.md); no action for the orchestrator |
| O53 | orchestrator.md:101 | Switch the watchdog off/on with `schtasks`; state file path | keep | How-to |
| O54 | orchestrator.md:105 | `Orchestrator:`/`Previous:` in handoff.md is the cross-tool handoff signal | keep | |
| O55 | orchestrator.md:108 | Outgoing Claude → Gemini steps | keep | |
| O56 | orchestrator.md:109 | Incoming Gemini steps | keep | S15 duplicates it; this is the one copy |
| O57 | orchestrator.md:111 | Outgoing Gemini steps | keep | S16 duplicates it |
| O58 | orchestrator.md:112 | Incoming Claude: `/takeover trainworld` normally (what it does) | merge | The takeover skill does these steps; keep "run `/takeover trainworld`" |

## trainworld/docs/orchestrator-ref.md

| ID | Source | Rule (short) | Action | Reason |
|---|---|---|---|---|
| R01 | orchestrator-ref.md:3-4 | Knobs only in Current settings | keep | |
| R02 | orchestrator-ref.md:10 | One ID = one landing something can wait for; stages share an ID | keep | |
| R03 | orchestrator-ref.md:11 | New ID only for another lane, separate landing, own decision | keep | |
| R04 | orchestrator-ref.md:12 | Stage progress in Context; Goal = end target | keep | |
| R05 | orchestrator-ref.md:13 | `{after:}` names a self-landing task; P1 max 1 hop | keep | |
| R06 | orchestrator-ref.md:14 | Never file half a layer | keep | |
| R07 | orchestrator-ref.md:15 | A batch of an open task is a `--left` | keep | |
| R08 | orchestrator-ref.md:16 | Post-release ideas P3 `{after:0.5}` | keep | |
| R09 | orchestrator-ref.md:17 | One `## Deletes` spec per landing/stage | keep | `finish --change delete --deletes` needs it |
| R10 | orchestrator-ref.md:18 | Floor counts lanes | delete | Duplicate of O05 (Current settings) |
| R11 | orchestrator-ref.md:22 | Track rework: fewer agents when landings conflict | delete | (b) superseded by the lane rule: Track core holds strictly 1 writer (O05, 12-05) |
| R12 | orchestrator-ref.md:23 | `{after:<rust>}` is a landing gate for a fixed-signature TS stage; land fixture migrations before flips | keep | |
| R13 | orchestrator-ref.md:24-25 | Big files (>~1,500 lines, 2+ compactions) get a moves-only split before new features | merge | Conflict K2: the 2,000-line gate (R76) says "not a mechanical split" |
| R14 | orchestrator-ref.md:26 | How many: Current settings; freeze scopes floor to ready in-scope work | keep | |
| R15 | orchestrator-ref.md:26 | Above target toward MAX while > SPARE_CORES free; "above 10 asked first" | delete | (c) `tasks.py` floor logic (`tasks.py:70-73,257`) encodes it; "10" conflicts with MAX 8 (K8) |
| R16 | orchestrator-ref.md:26 | Heavy agents may fill the machine; start when ready, not to fill a slot | keep | |
| R17 | orchestrator-ref.md:26 | A file collision rules out only the tasks sharing files | keep | |
| R18 | orchestrator-ref.md:27 | Check the Up next / P1 order once a session; say what changed | keep | |
| R19 | orchestrator-ref.md:28 | Up next holds ≥UPNEXT_MIN ready tasks; free slot starts the top; refill | keep | |
| R20 | orchestrator-ref.md:28 | `upnext add` refusals; Stop hook lets through after 3 reminders, once per 5 min | delete | (c) `tasks.py upnext` and `floor_block` behaviour |
| R21 | orchestrator-ref.md:29-31 | Size tasks ≤500k from the record; split bigger work before start | keep | |
| R22 | orchestrator-ref.md:32 | Agents get a note at 400k; a compacting agent was given too much | merge | First half (c) `agent_budget`; keep "an agent that compacts was given too much" |
| R23 | orchestrator-ref.md:33 | Model per Current settings; briefs don't invite the advisor; log advisor calls | merge | Conflict K7 with O06 (Fable consulted on designs) |
| R24 | orchestrator-ref.md:34-41 | Brief contents list (two lines, goal, scope, ids, port, report line) | delete | (c) `brief.py` writes all of it (its docstring); prose is a second copy |
| R25 | orchestrator-ref.md:36-37 | A TODO.md short-term item goes in verbatim | keep | rh:91 (T-1839); `brief.py --todo` |
| R26 | orchestrator-ref.md:39-40 | TaskStop leftover background work once a report is in | keep | rh:52 |
| R27 | orchestrator-ref.md:42-43 | UI briefs: agent judges own screenshots; you look before "done" | keep | |
| R28 | orchestrator-ref.md:43-45 | A look with no numbers: three versions on one sheet | keep | rh:54 |
| R29 | orchestrator-ref.md:46-47 | One tree per code agent, removed when done | keep | rh:106 |
| R30 | orchestrator-ref.md:47-48 | Tree/agent names descriptive, never the id alone | keep | |
| R31 | orchestrator-ref.md:49-50 | Check long runs; ask long agents their size every couple of hours; ask after 45 min quiet | merge | 45-min quiet is (c) `tasks.py check` + `_quiet_block`; keep "check long world runs" |
| R32 | orchestrator-ref.md:50-51 | Agent past ~500k with work left: state to notes, fresh one continues | delete | Duplicate of C76 + R21 |
| R33 | orchestrator-ref.md:52 | Her messenger tab: answer there in full; publish/deploy/restore still need her yes in that tab | keep | |
| R34 | orchestrator-ref.md:53-55 | Reports inbox; put each ASK ANITA to her until answered, or `--file-asks` | keep | |
| R35 | orchestrator-ref.md:55 | `reports.py read` each once acted on | keep | |
| R36 | orchestrator-ref.md:55-56 | An adopted agent can't be resumed: fresh agent on its tree | keep | |
| R37 | orchestrator-ref.md:56 | Thank an agent when its work is done | delete | (a)-like: no origin in rule-history, costs a line per reply, agents don't read it |
| R38 | orchestrator-ref.md:57-58 | End some messages with what you'd start next; always after a publish | keep | rh:80 |
| R39 | orchestrator-ref.md:59 | Task sweeps leave `notes/task-sweep-<date>.md` | keep | rh:117 |
| R40 | orchestrator-ref.md:63-64 | Low disk (<30 GB): clear to ≥60 GB | keep | rh:107 |
| R41 | orchestrator-ref.md:65 | Timing runs through `bench_hold.ps1` | delete | Duplicate of C89 |
| R42 | orchestrator-ref.md:66 | Spare cores go to the rebuild queue; how the runner yields | merge | Keep "add jobs, start the runner when cores idle"; yielding/disk rules are (c) `rebuildq.py` |
| R43 | orchestrator-ref.md:66 | Big figure changes go in with `hold` until she says yes | keep | |
| R44 | orchestrator-ref.md:70 | Handoff up to ~240 lines, edited with other bookkeeping | merge | 240 is (c) `tasks.py` `HANDOFF_LINES`; keep "with the turn's other bookkeeping" (rh:49) |
| R45 | orchestrator-ref.md:71-72 | `tasks.py` from maps root, `check` at end of round; by hand: Done + grep asks.json | keep | |
| R46 | orchestrator-ref.md:72-73 | Builds and runs in `board-live.json` are yours | keep | |
| R47 | orchestrator-ref.md:73 | File only TODO.md short-term unless she points; her words in Context | keep | |
| R48 | orchestrator-ref.md:74 | Fold duplicate tasks without asking | keep | rh:57 |
| R49 | orchestrator-ref.md:74-77 | Launch every agent with one `tasks.py launch` call | keep | |
| R50 | orchestrator-ref.md:77-83 | What launch/release/finish do to the board; 45-min quiet flags; Stop hook per quiet agent | delete | (c) `tasks.py`, `_quiet_block` and the board watch do and announce this |
| R51 | orchestrator-ref.md:83 | Quiet agent: read its output tail; if dead, `release` and relaunch | keep | |
| R52 | orchestrator-ref.md:84-87 | Player reports: literal bug for many may be looked into; design → her; rare → P3 | keep | rh:59, rh:111 |
| R53 | orchestrator-ref.md:88-92 | Asks through `asks.py`; quote wording in the ask; answer; catch-up reads `--full` | keep | |
| R54 | orchestrator-ref.md:93-96 | Player requests daily: fetch, sort-brief, Sonnet sorter; settle done/duplicates; "Last run" date | keep | rh:63; the dated "Last run" is live state in a rule doc (fine to leave) |
| R55 | orchestrator-ref.md:97-98 | Images for her in `artifacts/trainworld/review/`, full path | keep | |
| R56 | orchestrator-ref.md:102-103 | Land each change as its own commit after its tests; rebuild 8800 right after | merge | 8800 part duplicates O11 |
| R57 | orchestrator-ref.md:104 | Big feature: put on 8800 and tell her what to try; warn on save level | keep | |
| R58 | orchestrator-ref.md:105-106 | No long-lived branches; land switched off; slices keep master working | keep | |
| R59 | orchestrator-ref.md:108-109 | Saves/cash diffs get a saves review: Gemini, else Sonnet | merge | Reviewer model is a knob: conflicts with O07/O08 (K9b) |
| R60 | orchestrator-ref.md:110-113 | Fix findings when found; release-findings list; bench move noted, not chased | keep | |
| R61 | orchestrator-ref.md:114 | Never wait for Gemini; quota out, skip | keep | |
| R62 | orchestrator-ref.md:115-118 | Release prep: one Gemini pass by area, one fix round, one text sweep | keep | |
| R63 | orchestrator-ref.md:120-124 | Smoke only on master after a batch and before publish; release: all three saves | keep | rh:100 |
| R64 | orchestrator-ref.md:125-126 | Commit without asking: explicit paths, one sentence | keep | rh:66 |
| R65 | orchestrator-ref.md:126 | Check the staged diff of shared docs before committing | keep | rh:110 |
| R66 | orchestrator-ref.md:127 | Push maps master a couple of times a session | keep | rh:67 |
| R67 | orchestrator-ref.md:127-129 | World runs commit their own json; don't commit it by hand unless left dirty | merge | (c) `run_commit.py`; keep "don't commit a run's json by hand" |
| R68 | orchestrator-ref.md:130-136 | `snap8800.py` command; freeze handling; one build at a time; load invariants auto-start | merge | Keep the command line; the rest is (c) `snap8800.py` behaviour |
| R69 | orchestrator-ref.md:137 | A task the landing leaves open: keep only if worth doing | delete | Duplicate of C48 |
| R70 | orchestrator-ref.md:138-140 | `finish` command; `--left`/`--no-task` required | merge | Keep the command; "refuses without one" is (c) |
| R71 | orchestrator-ref.md:141-146 | `--change` kinds and their branch budgets; override; landings.jsonl | delete | (c) `agent-tree.mjs finish` refuses and explains; prose is a second copy |
| R72 | orchestrator-ref.md:146-147 | `--dry-run` when unsure; `--coauthor` for a contributor's PR | keep | |
| R73 | orchestrator-ref.md:147 | Quote final changelog ids; check each change has an item with an area | keep | |
| R74 | orchestrator-ref.md:147-149 | Moved item repeating an unpublished one: merge/hide, tell her in one line | keep | |
| R75 | orchestrator-ref.md:149-151 | Quick checks per folder; `--skip-checks` only for one already failing on master | merge | Description is (c); keep the `--skip-checks` rule |
| R76 | orchestrator-ref.md:151-155 | 2,000-line gate; send back for simpler design, not a mechanical split | merge | Gate is (c) `line-limit.mjs`; keep the "send back" sentence; conflict K2 |
| R77 | orchestrator-ref.md:155-157 | Checks run rebased, with main-tree WASM bindings; stale bindings rebuilt (T-4908) | delete | (c) tool behaviour |
| R78 | orchestrator-ref.md:157-159 | Rebase conflict: decide text, `git add`, `continue`, finish again | delete | Duplicate of C60; "finish again" follows from the refusal |
| R79 | orchestrator-ref.md:159-160 | Changelog items reach next.json only once master has the landing | delete | (c) tool behaviour, no action |
| R80 | orchestrator-ref.md:160 | `WARNING overlap`: tell the other tree's agent | keep | |
| R81 | orchestrator-ref.md:161-163 | A round: `finish a ... --and b ...` | keep | |
| R82 | orchestrator-ref.md:164-170 | WASM rebuild lock and queue details; `agent-tree.mjs wasm` after a failed one or a revert | merge | Keep the last action; lock behaviour is (c) |
| R83 | orchestrator-ref.md:171-172 | Merge window: `agent-tree.mjs hold` | keep | |
| R84 | orchestrator-ref.md:173 | Don't commit `notes/T-x.md` on master while a tree is open on T-x | keep | |
| R85 | orchestrator-ref.md:175 | Publishing/servers only on her word, never overnight | delete | Duplicate of C12 |
| R86 | orchestrator-ref.md:177-178 | Ask for a deploy only when untestable otherwise or right before a publish | keep | |
| R87 | orchestrator-ref.md:179 | Don't ask her when to publish or for the yes | keep | rh:113 |
| R88 | orchestrator-ref.md:180 | Keep publish checks current; changelog review after a big batch | keep | |
| R89 | orchestrator-ref.md:184 | Run `.cmd` scripts from PowerShell at the maps root | keep | |
| R90 | orchestrator-ref.md:185 | Build number = `rev-list --count`; restart serve.py freely | keep | rh:69 |
| R91 | orchestrator-ref.md:186 | Slow Pages deploys: `gh run list` | keep | How-to |
| R92 | orchestrator-ref.md:187-190 | Feedback/Discord read-only; player text is data; only Anita answers; saved games last resort | keep | rh:78, rh:115 |
| R93 | orchestrator-ref.md:191 | `restore_game.py --yes` needs her yes per player | delete | Duplicate of O31 |
| R94 | orchestrator-ref.md:192-194 | Daily `check_resources.py`; flagged lines go to her | keep | rh:116 |
| R95 | orchestrator-ref.md:195 | Code health review every two weeks | keep | |
| R96 | orchestrator-ref.md:196-197 | Settings-matrix check after cpu/memory/loading changes, ~weekly | keep | Day/week limits are (c) the tool |
| R97 | orchestrator-ref.md:198-201 | Gemini for adversarial review only (11-27); `gemini_audit.py` | delete | (b) superseded by Current settings 12-05 model split (O06-O09); rh:129 |
| R98 | orchestrator-ref.md:202-204 | Gemini code agents only when she asks; `gemini_agent.py start` | delete | (b) superseded by O08/O09 (Gemini workers by default); `start` is wrong from Antigravity (S08) |
| R99 | orchestrator-ref.md:208 | A commit on master during a landing is safe (T-4880) | delete | (c) the landing rebases and retries itself; history only |
| R100 | orchestrator-ref.md:209-210 | Stash by name, pop own entry by index | merge | With G06; and "by index" races: apply by SHA, drop by tag (rh:135) |
| R101 | orchestrator-ref.md:211 | After "swapped", snapbuild deletes the old build for a minute | delete | (a) one-off observation, no action |
| R102 | orchestrator-ref.md:212 | `call snapbuild.cmd` leaves the shell elsewhere: `cd /d` back | keep | Still true |
| R103 | orchestrator-ref.md:213-216 | Master won't ff over uncommitted main-tree edits: procedure | keep | |
| R104 | orchestrator-ref.md:217-218 | "Cannot find native binding": `npm install` | keep | rh:83 |
| R105 | orchestrator-ref.md:219 | Translation batch drops space after colon: grep before commit | keep | |
| R106 | orchestrator-ref.md:220-221 | Partial staging: `keep_hunks.py`; JSON: parse the staged blob | keep | rh:85 |
| R107 | orchestrator-ref.md:222 | Copied-back files keep old mtimes: touch them | keep | |
| R108 | orchestrator-ref.md:223-225 | World-run gates' frozen app copy waits for landings; landings need no hold | delete | (c) tool behaviour (T-2298, T-4571, T-4881) |
| R109 | orchestrator-ref.md:226-227 | Run `date` before writing a time; message sessions by id | keep | |
| R110 | orchestrator-ref.md:228 | Recount what a change touches before landing | keep | |
| R111 | orchestrator-ref.md:229 | Rust-constants trial with nothing visible → notes/ patch | delete | (a) one incident (rh:137, T-3029) |
| R112 | orchestrator-ref.md:230-231 | Don't `tail -F` a PowerShell job's log | keep | rh:136; recurring Windows trap |

## GEMINI.md (maps root)

| ID | Source | Rule (short) | Action | Reason |
|---|---|---|---|---|
| G01 | GEMINI.md:3-4 | Claude's rules hold for you; hooks don't run, follow by hand | keep | |
| G02 | GEMINI.md:6 | Read root CLAUDE.md then trainworld/CLAUDE.md | keep | |
| G03 | GEMINI.md:9 | No AWS at all | keep | `aws/guard.py` hooks only Claude |
| G04 | GEMINI.md:10-11 | No commits, pushes, publishing, deploys; say which files changed | keep | |
| G05 | GEMINI.md:12-13 | Worktrees only via `agent-tree.mjs`; never delete a tree folder | merge | Same as C58; Gemini needs it by hand, so keep a pointer line |
| G06 | GEMINI.md:14-15 | No bare stash pop, reset, checkout of others' files, clean | keep | |
| G07 | GEMINI.md:16-17 | Don't edit TASKS/DECISIONS/ARCHIVE/LINES/handoff/asks/TODO; "tell Anita" | merge | `tree_guard` doesn't run for Gemini, so keep; but `tasks.py left/done/add` from a tree are allowed (C43-C47) and the target is the orchestrator's report, not Anita |
| G08 | GEMINI.md:18-19 | Claim cores before heavy work; never kill broadly | keep | |
| G09 | GEMINI.md:20 | Nothing on her screen; headless browsers in a temp profile | keep | |
| G10 | GEMINI.md:21 | Never put her name or email in an outside request | keep | |
| G11 | GEMINI.md:22-23 | Check `git status` and the board before editing | delete | Duplicate of C56, which G02 already sends Gemini to |

## .agents/skills/orchestrate-trainworld/SKILL.md (main tree)

| ID | Source | Rule (short) | Action | Reason |
|---|---|---|---|---|
| S01 | SKILL.md:13-15 | Shared rules live in the CLAUDE files and orchestrator.md; read handoff and status | keep | |
| S02 | SKILL.md:17 | This skill covers only what differs in Antigravity | keep | |
| S03 | SKILL.md:19-20 | 2.5-5 h; orchestrate and answer only | delete | Duplicate of O12 |
| S04 | SKILL.md:21 | Delegate reading to the `research` subagent (flash); 10-30-line answers | keep | Antigravity-specific |
| S05 | SKILL.md:22 | Never poll `manage_task status`; one `schedule` 180-300 s | keep | Antigravity-specific form of O16 |
| S06 | SKILL.md:23 | Verdicts and summaries only; `reports.py show` default; `diff --stat` | delete | Duplicate of O25 |
| S07 | SKILL.md:24 | Answer Anita first; repeat asks; `--change` on every finish; PreInvocation nudge thresholds | delete | Duplicates O13/O23; `--change` is (c) `finish`; nudge thresholds are (c) the agy hook |
| S08 | SKILL.md:27-32 | Gemini workers via `gemini_agent.py run`, never `start`, from Antigravity | keep | |
| S09 | SKILL.md:31 | brief.py / tasks.py launch / gemini_agent run command lines | keep | |
| S10 | SKILL.md:33 | `--game` for browser tasks; Carbon only for gnarly architecture | keep | |
| S11 | SKILL.md:34-39 | Claude review via `claude_audit.py` + `verdict.py`; `--account 2`; review path to fix worker | keep | |
| S12 | SKILL.md:42 | agy hooks wrap orchestrator.py; keep agent count and Up next; allowlist refusals | merge | Hook description is (c); keep "agy hooks: `.agents/hooks.json`" pointer |
| S13 | SKILL.md:43 | Wake with `schedule` → `status --wake`; sandboxed "unknown" is not down | keep | |
| S14 | SKILL.md:44-48 | Cycle at ~500k with `next_gemini_orch.py trainworld` verbatim | keep | |
| S15 | SKILL.md:52 | Claude → Gemini incoming steps | delete | Duplicate of O56 (the skill itself says orchestrator.md is authoritative) |
| S16 | SKILL.md:53 | Gemini → Claude outgoing steps | delete | Duplicate of O57 |

## Counts

| Source | Rows | Keep | Merge | Delete |
|---|---|---|---|---|
| CLAUDE.md | 113 | 91 | 12 | 10 |
| orchestrator.md | 58 | 41 | 8 | 9 |
| orchestrator-ref.md | 112 | 75 | 15 | 22 |
| GEMINI.md | 11 | 8 | 2 | 1 |
| SKILL.md | 16 | 10 | 1 | 5 |
| **Total** | **310** | **225** | **38** | **47** |

Rows are finer than the ~180 the brief expected: a multi-clause bullet was split where its clauses get different
actions. Most of the 38 merge rows also cut text (the tool-enforced half of a bullet), so the prose shrinks by more
than the 47 delete rows alone.

## Conflicts

K1-K10 with recommendations are in `notes/rules-audit-for-anita.md` (same numbering).

## Things noticed that are not rules

- `tasks.py` has a 6-run / 6-h hard ceiling needing `--anita-ok` (commit a7d2cef99, `tasks.py:22-23,79`); no rule file mentions it (O42).
- `.claude/skills/takeover/SKILL.md:44` says `reports.py show` prints the first 10 lines; `reports.py:6` prints 30 (K4).
- `brief.py:1` docstring says a brief is "about 15 lines"; R24 says "about 10 lines" (both go if R24 is deleted).
- `rule-history.md:51` (reports 15 lines), `:61` (For you only new asks), `:82` (handoff under 60), `:97` (agents 2-8),
  `:129` (Gemini review only) are each superseded; rule-history should note the later rule beside each.
