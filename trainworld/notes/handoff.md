# Orchestrator handoff, trainworld

Orchestrator: session ec97491b-f424-497d-a17b-6f2c23805c4b, name trainworld orchestrator 21, account 1, since 2026-12-14 21:03
Updated: 2026-12-15 00:15

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** Her words, verbatim: artifacts/trainworld/scratch/orchestrator/**her-words-orch21.md** (items 1-22, newest), then -orch18.md. Read both.
**Her goals: trainworld/GOALS.md** (four sections, ids by section letter + number, T5, P2). Tasks carry {goal:X}; a goal is marked achieved only by her answered ask (`asks.py answer <ask> --yes <id>`); `goals.py list` shows open goals and which tasks serve them; the close check refuses a landing that makes a goal less true (Performance only on a measured ~2x step hitting ~10% of players, her 12-14). Plan and close checks quote the goal (T-6602).
**0.5.0.3 hotfix: she said "lets please just deploy" (23:40).** It now waits only on T-6604; expected ready for her yes in the morning. Plan: notes/plan-0.5.0.3.md. **Freeze 20261214-114527** (live in 0.5.0.2), never 20261214-175242 or later. T-6201 and T-6176 stay OUT of this release (her "just deploy").
1. **T-6604 (RELEASE BLOCKER, Astra in t6604 since 00:02):** after T-6551 (landed a4458a453), old saves' load no longer lays the turnback crossovers master's load lays, so 56 held-save lines take other ways (up to 6x longer, new reversals). Diagnosis artifacts/trainworld/review/T-6604-paths-2026-12-14.md; plan notes/T-6604-plan.md (checked twice). When it reports: land it (sim change, full tests at landing), then rerun the held-saves comparison (scripts artifacts/trainworld/scratch/t6604/) to confirm the 56 lines keep master-before-T-6551 routes.
2. **Then release prep (publish skill, read it):** cut the release branch at the tested commit (her 12-13), snap8800, one light smoke (checks/smoke8800.cmd), perf_bench on the three saves by a Sonnet builder with bench_hold (also T-6590, NYC load after T-6551), release review (Gemini over everything since v0.5.0.2), translations, playtest list, start-menu line (`changelog.py line`). Changelog reviewed (notes/changelog-review.md): 10 lines plus c670 (far-track gaps fix) and c671 (simulation stop fix) added after. **Her OK on every new player string and the changelog lines is still owed: put them in one message.** Then her yes, deploy.py, open-source sync.
3. **8800:** snap8800 of ebd4ba23e (T-6551 in) started 00:03 (log artifacts/trainworld/scratch/orchestrator/snap8800-ebd4ba23e.log); when up, tell her: replay Berlin, delete/add tracks at a station; old saves may show wrong routes until T-6604 lands; save level 94.
**Running (Astra):** t6604 (blocker), t6476 (T-6476 drawing extends the clicked track, goal T5), t6474 (T-6474 flip warnings). Both track ones land after the release cut.
**Land right after the cut:** T-6201 (trains on own track), T-6176 (line widths way A, rebase onto T-6201), T-6462 (ready, review fixed), T-6525 (fares; Opus close check, DECISIONS replaces T-3753, close T-5218), T-6553 (her two tooltips still owed), T-6515 (her OK on strings).
**Start next (her 00:12 "what other work can we do tonight", my list given):** T-6605 (P1, conversion check: load-path landings refused unless held saves keep every line's route; needs a plan), T-6519 (plan checked, notes/T-6519-plan.md) then T-6573, T-6600 (plan notes/T-6600-plan.md, uncommitted, needs Neon check; rewrite the 99 phrase tags on master from its table first, then Astra builds the tool), T-6583 (plan checked), edit-speed landing 1 (T-6556..), T-6594 (city in view loads first), then the track rework T-6576..T-6580 after T-6519.
**Left from T-6551:** T-6603 (World Sandbox day-73 loads 112 vs 65 s; she accepted it for the release, keep as P2 follow-up), T-6590 (NYC load in release bench), T-6573.
**Sweep follow-ups (artifacts/trainworld/review/narrowed-goals-sweep-2026-12-14.md):** widen the Goals of T-6311, T-6275, T-3764 to her words; fold 100 ms into T-6567, close T-4442 and T-4451; housekeeping: LINES.md done marks on trains-drawn and station-placement, T-6411's answered ask, T-5275 into T-6053, T-3247's missing note, T-3501/T-4020 check, T-6391 close text, repeats.md.
**Open asks to her:** a-2026-12-14-77 (R3 reworded by edit + rework's done test), track goal 8 "the whole track system can be described in about a page of plain rules" (asked in chat, not filed), goal T4 wording: should the place's own limits (tight curve, slope, water, money) still refuse (asked in chat).
**Tooling landed tonight:** Astra say/question (T-6586; `codex_agent.py say <name> "<text>"` works for runs started since), Claude say/question (T-6589), refused-command counts and first-run permission asks for Astra and Claude (T-6587/6588; notes/agent-rounds.json is the live count, untracked), progress lines in long runs (T-6591; rule in CLAUDE.md "Waiting"), tests count work not seconds (T-6572), rebase continue stages files (T-6584). Live checks of say passed for Astra and Claude.
**Owed after the landings:** message world data orch 10 (local_018c4359-78ee-48b4-a417-5e9388820b4e) that the hotfixes are in and Europe's second half may start. Delete scratch/bzhc/bzhc.save (a player's). File scratch/orchestrator/followups-0503.md (11 items, judge each).
**Standbys:** B is up; A (local_52f9e98f-4c66-415a-9032-8ee9e9338f14) is being used for this handover; start a new A on the first turn she begins with you.
**Track rework, her yes 19:30 12-14:** plan artifacts/trainworld/scratch/orchestrator/simplify-track/rework-plan.md; T-6576..T-6580; T-6570 replaced by T-6579.
**Paused, resume by name later:** T-6366, T-6522, T-6542.
**Settings changer** waits for her yes in its own tab: the three skill pointers, the light smoke line.
**Server** live at 0e5d106 since 12-14 16:07, pushed. **Hotfix list for live 0.4.7.x:** T-5634, T-6286, T-6420's fault.
**Task ids:** next free is T-6606; world data files in the same range.
**Disk:** keep C: over 46 GB.
**Release leftovers:** open-source sync for 0.4.x; master sync of v0.4.7.3/0.4.7.4 updates.ts and changelog json; push tags v0.4.7.3, v0.4.7.4, v0.5.0.2 (local).
**Traps:** no commits while landing.lock is held. `--files` is one comma-separated string. Astra model id `gpt-6.3-astra` (plain `astra` fails). A Gemini worker can't write outside its tree. A landing refuses files outside trainworld/ (apply them by hand on master, then finish). A shell whose cwd is inside a tree blocks `agent-tree.mjs remove`. `git commit -- trainworld/TASKS.md` commits tasks.py's archive moves too: commit ARCHIVE.md with it. A worker's "N lines changed" or "for review" in a report gets explained before anything moves on.

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- T-5960's two pinned Rust tests need your OK when its values land (world data, later, with one world market pass after Europe's re-solve). T-6327 landed 12-12 (c4354dc84).
- 12-11 09:20 world data orch 17: for a publish (her 09:15: "publish is in view i think. maybe this evening"), use
  freeze **20261211-090028** (after Russia's census; freeze.py says publishable). Her call on Bangladesh: "im fine
  shipping with a 130k hole here" (Feni Sadar is in no zone until Bangladesh's rebuild ships, about a day). Thailand,
  Vietnam and Bangladesh rebuild all day; freezes taken while they run carry their rows, so prefer this one.
- 12-10 17:55 world data orch 17: T-5885 is an app/ change, so yours. Fix (Opus review artifacts/trainworld/t5885/opus-review.md,
  finding 1): replace Vite's `/noritetsu` proxy to 8800 in app/vite.config.ts with a configureServer middleware serving
  `<maps>/noritetsu/dist` (HEAD/GET/206 like serve.py). Neon's Playwright-route handler is a start: artifacts/trainworld/t5885/diff.patch,
  with findings 2-7. Not urgent (8800 restarts outside any session since T-6084). World data's t5885 tree is already gone.

## Only a person knows
- Her 12-14: a goal in trainworld/GOALS.md is marked achieved only with her yes (`asks.py answer <ask> --yes <id>`); tasks close freely; nothing lands that makes a goal less true (T-6602, landed eb5bcac14). New goals go at the end of their section.
- Never clear trainworld/data/work/pre-T5548: Anita wants it kept indefinitely (12-14, through world data). The queue's disk limit is 40 GB now (T-6530).
- Release prep (12-13, 0.5.0.1): the freeze kept at the start of prep went stale when world data shipped Ecuador and synced master's game json to a newer freeze; snap8800 and freeze.py build then refuse the release commit. Re-run `freeze.py list` right before the final build and keep the freeze that matches the release commit's game json (snap8800 names the mismatch). Superseded by her 12-13 call (DECISIONS Tooling and process): next release cuts a short-lived release branch at the tested commit; world data asked to confirm its sync leaves it alone. Publish skill and orchestrator-ref "release prep" still need the step written in (skill edits go through the settings changer).
- NYC figure diff scripts (scratch/fd6124/run.sh, fdtrack/run5.sh): add `git -C .tw-trees/<t> checkout -- trainworld/app/src/game/` before each tree remove line, or `agent-tree.mjs remove` refuses the dirty tree and it is left behind (orchestrator 8, 12-11).
- keep_hunks.py on TASKS.md after tasks.py moved a task block (launch, finish) can commit a duplicate or a dropped task (12-11, T-6164 twice): after staging, count the ids in `git show HEAD:trainworld/TASKS.md`.
- `git commit -- <paths>` commits the paths' whole working copy, not the staged hunks: after keep_hunks, commit with no paths (12-12).
- tasks.py add: title at most 10 words, Context at most 60, Goal at most 30; a line whose open tasks are all done needs another line (`--section` matches two headings); ids: check TASKS.md and ARCHIVE.md for the next free one, world data files in the same range.
- In the app (her 22:34 "ok all moved over"): Monitor and background commands work; a held cross-session message drops after 5 min, so keep sessions in one permission mode; never tick the app's Worktree box (trees only via agent-tree.mjs); the terminal `claude` must stay on PATH for claude_agent.py workers.
- Bench and measuring briefs: never tell a worker to run `reports.py show` (orchestrator-only; tree_guard refuses it). Twice on 12-08 (t5837b, t5835b) a bench worker stopped on it; brief only the commands it runs.
- Leftover worktrees with a data JUNCTION inside (never delete recursively; T-5804 cases): artifacts/trainworld/scratch/figdiff-t5668/A and B. A worktree entry for C:\Users\anita\AppData\Local\Temp\claude\s\996424601333\scratchpad\before remains though its folder is gone (`git worktree prune` clears it).
- gemini_agent.py stop keeps the conversation id since T-5867 (12-08), so `resume` after a stop should continue it; not yet proven live (T-6194's landing check proves it). Until then, a spinning worker may still get a new run on the same tree with the diagnosis in its brief.
- agent_cargo.py's rerun-note check needs a NEW `## Before rerun N` section each time and parses its cause table only with leading pipes (`| cause | count | what to do |`); an Astra worker lost two resumes to it on 12-12 (T-6283). Say so in the resume note when a run had >10 failures.
- Persistent processes, don't kill: `serve.py` (8800), `rebuildq.py run`.
- Agent-tool subagents run with the orchestrator's permissions (can `git apply`, rebase); claude_agent.py workers rebase their own tree (T-5551).
- Agents keep adding task ids in code comments; landing's branch-delta gate catches it; a one-line fix via a small subagent.
- Uncommitted on purpose: `TODO.md` (hers), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `notes/agent-rounds.json`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`, `notes/T-4214.md`.
