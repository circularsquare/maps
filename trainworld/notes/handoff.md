# Orchestrator handoff, trainworld

Orchestrator: session ede69081-2b4b-45e3-bdc5-7a1f01162061, name trainworld orchestrator 8, account 1, since 2026-12-15 08:44
Updated: 2026-12-15 11:20

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** Her words this session: artifacts/trainworld/scratch/orchestrator/her-words-orch8.md. **Goals: trainworld/GOALS.md.** Her 12-15: stay focused, finish some goals (track rework, edit speed) before starting others.
**Live:** beta 0.5.0.3 published 12-15 ~09:30 (R2 data reused from 2026-12-14, website de08613, merged back 81fb0589e, open-source pushed, perf_bench published). No hotfixes unless she calls one (docs/orchestrator.md). Next release 0.5.0.4: notes/plan-0.5.0.4.md needs bringing current (T-6576, T-6537, T-6644, T-6636/38/39/42 landed).
**8800:** snap8800 started ~11:00 on 14b8256bd (log scratch/orchestrator/snap8800-1115.log); tell her it is ready with what to try (track rework stage A, looping lines, demand-stop fix, any-platform ends, broken-line marks + No route near, Track issues toggle, Alt-click Auto, no beta label on loading).
**Open ask:** a-2026-12-15-20: her question whether a deleted island's leftover spread makes placing an island a few metres off harder. Answer by a check on master (place island, delete, place again 0/3/10 m off; built, refused or rails moved), tell her plainly what a player sees, then settle T-6578 call (1) (marked PROVISIONAL at the plan's top). Her 12-15 rule: ask her what principle each option breaks; settle what GOALS/precedence settle, but tell her the choice and its effect so no rule appears without her knowing (docs/orchestrator/track.md).
**Running:**
- tb6577 (Opus builder, Agent tool, tree t6577, brief scratch/orchestrator/brief-tb6577.md) since 10:53: T-6577 landing 1's new test setup (held Construct). Production code done, Neon review findings fixed. Then land (calls at the plan's top). Then T-6634 (its landing 2), T-6578 (C) and T-6579 (D) together, then T-6580 (E, structural, save level 95, after C), T-6647 after C, T-6625, T-6583 (structural test helpers, after B).
- Plan checks for T-6578/79/80 (Neon, background) -> notes/T-657x-check.md; plans committed. Mid-build calls at the tops of T-6578 and T-6579 plans (2 and 3 settled; 1 provisional).
- t6559 (Astra, tree t6559) since 10:54: blueprint clicks do no train work (edit speed). Answered: test 1 plain built end, test 4 blueprint extension the player's way (at the plan's top). Bench runs after: a Sonnet builder with tasks.py launch --bench-only.
- T-6544 waits for T-6559 (net/edit.rs).
- t6641 (achievements wait for settled figures): Neon review FAIL "redo simpler": the trip calculation publishes one settled signal from demandClientPublish (cleared on load, edit, relevel) and achievements read only that. Her 12-15: "achievements are inherently not that complicated and we really should keep it simple". Next: a design round (--design), then a fresh Astra run on tree t6641.
- World data runs T-6640 (no cut, 10 km default) with worker t6640a; its questions reach this inbox: forward them to world data orch 10 (it answers). T-6640's sim part (cross::commute_reach) comes back to be landed here. T-6646 (reseam --countries) filed for world data.
**Landed 12-15 (orchestrator 8):** T-6623 (bench fix + three NYC runs: one way on not slower), T-6633 (--bench-only), T-6635 (Gemini translators: scratch writes, brief.py --kind translate), T-6576 ed8db028c (track rework A), T-6636, T-6638 38523b097, T-6639 e9a77f649, T-6537 555c13cb1, T-6644 1abd632f8 (live demand stop), T-6642 c9b6669eb (changelog c687 hidden, her call).
**Owed:** one NYC figure diff covering T-6576 + T-6537 (a builder, CLAUDE.md budget table). T-6624 (edit_bench names the step behind an I3 banner; seen again 12-15 on piece 1715, rail moved 119.9 cm).
**Filed, not started:** T-6629, T-6640, T-6646 (world data); T-6630 (P1, no "Tracks the station covers" hover, out by 0.5.0.4); T-6632 (riders stay on through a looping end, after T-6537); T-6634; T-6637 (freeze.py build relative paths); T-6643 (answers to a worker's question go onto its plan automatically: twice today a landing was refused for that); T-6645 (astra model alias); T-6647.
**Feedback:** scan done 12-15 (30 reports, g310-g318); her calls applied. Bug groups left open on the board (g315, g294, g311, g316, g317, g313, g318); she thinks most are already fixed.
**Fake crossover:** seen once on a fresh 0.5.0.3 game merging quad into single (repeats.md); not reproduced; ask for a save if it shows again.
**Bench pattern:** a Sonnet tw-builder with `tasks.py launch <n> --task T-x --tree <t> --model sonnet --bench-only "<why>"`; a builder's hand-back isn't on the board: file it with reports.py add before finish.
**Release steps that bit (12-15):** freeze.py build needs absolute --tree/--out (T-6637); same freeze as the last publish -> deploy.py --data-prefix <old> --skip-data; master's reviewed changelog wording must be copied onto the release branch (scratch/orchestrator/rel_changelog.py); merge back: master's next.json minus the published ids (scratch/orchestrator/drop_published.py), game json kept master's.
**Track rework, her yes 12-14 19:30:** artifacts/trainworld/scratch/orchestrator/simplify-track/rework-plan.md; closes only on zero moved rails in the add-a-track and passing-track tables.
**Paused:** T-6366. **Server** live at 0e5d106 since 12-14. **Task ids:** next free T-6648. **Disk:** keep C: over 46 GB.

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
