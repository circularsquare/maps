# Orchestrator handoff, trainworld

Orchestrator: session ec97491b-f424-497d-a17b-6f2c23805c4b, name trainworld orchestrator 21, account 1, since 2026-12-14 21:03
Updated: 2026-12-14 21:03

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** Her words, verbatim: artifacts/trainworld/scratch/orchestrator/**her-words-orch18.md (newest; items 22-25 and what is owed)**, then -orch16.md. Read those two; grep the older ones. Orchestrator 21 writes her-words-orch21.md.
**0.5.0.3 is a hotfix, as soon as possible** (her 16:45 12-14: "deleting track not leaving others alone in particular is game breaking"), one release, Tuesday 12-15 midday as told. Plan: notes/plan-0.5.0.3.md. Don't pass the hurry on to workers (said twice); check on them about every 30 minutes.
**Her track principle (DECISIONS Track 12-13):** each track behaves as if stored as a single track from its real start to its real end; "branch" only for one track becoming two; v0.4 turning only from converting a legacy save; **no new refusals** (12-14).

**Landed for it:** T-6501, T-6569, T-6512, T-6571 (14b401939), T-6540 (25388a3d9), T-6554 (669fe1ac2; check: add table 119 to 0 of 225, passing 60 to 37, Berlin 42 to 37, held saves same; case tables as standing tests went to T-6573 by --rest). Also T-6575 (test tool asks first).
**8800:** snap8800 669fe1ac2 started 19:52 (log scratch/orchestrator/snap8800-669fe1ac2.out); when up, tell her to replay Berlin and delete/add tracks at a station (her 19:05: we look in the game at the same time, faults to her at once; DECISIONS-free habit in publish.md).
**Left, in order:**
1. **T-6551** (Astra, tree t6551; resumed 21:05 under the new failing-test rule): the last 2 of the 4 post-rebase failures are its own (t4624 NoWayBack after two blueprint additions; deleting_termini not running), both pass on master; it fixes the cause keeping expected values, then full suite, gates, wasm. Diagnosis sections 1-9 in artifacts/trainworld/review/diag-t6551-2026-12-14.md. Then the before/after check (`sh tree.sh t6551` in scratch/hotfix0503), finish (--rest T-6573 if the close check wants the tables), 8800 at once. **She wants T-6551 in this release (21:00).** Changelog to add: old saves with a two-platform terminus on two-way single get their passing loop on load. DECISIONS line proposed in its report.
2. **All together:** 8800 again after T-6551, the combined check, bzhc.save once (scratch/bzhc/peak.mjs), a look in the game at a passing station and her Berlin save. Then release prep (publish skill): changelog and text to her early, translations, one light smoke, perf_bench. **Freeze 20261214-114527** (live in 0.5.0.2), never 20261214-175242 or later. Add Add-passing-tracks refusals only via the rework (T-6579), not in the hotfix.
3. **Owed after the landings:** message world data orch 10 (local_018c4359-78ee-48b4-a417-5e9388820b4e) that the hotfixes are in and Europe's second half may start (it waits on T-6569, T-6551, T-6571, T-6554; T-6570 left the hotfix). Delete scratch/bzhc/bzhc.save (a player's). File scratch/orchestrator/followups-0503.md (11 items, judge each).
**Beside it, state at 21:10:**
- Ready, land in this order after T-6551: T-6201 (trains on their own track, green), T-6176 (line widths: way A only, her pick "A, of course"; rebase onto T-6201; Opus visual review passed with A), T-6515 (broken lines; review fixed; her OK on its strings is asked; lands for 0.5.0.4), T-6525 and T-6462 after the cut.
- T-6584 landed 3c0b3b026 (T-6347 closed with it; workaround lines gone). T-6585 landed 5d9694f9c.
- T-6583 plan + Neon check committed (ad94f3611), PASS WITH FIXES: launch Astra right after T-6551 lands. T-6519 plan written (notes/T-6519-plan.md, Opus), needs its Neon plan check and a commit; rework waits for the release.
- Her new rule (21:00): trainworld/CLAUDE.md "A failing test" (fix your own code, lay test track the game's way, ask only before an expected result, a check or a rule changes). Her 21:00 "please set up a way to message astra mid session": T-6586 (P1) filed 21:05, Opus planner writing notes/T-6586-plan.md; then Neon plan check, Astra builds it.
**Standbys:** B is up; new A started 21:10 (local_52f9e98f-4c66-415a-9032-8ee9e9338f14).
**Her 21:08:** "if there are any other permissions holes or anything else that we can't do with astra that we can do with other agents, we should try to make those uniform too." Passed to the T-6586 planner (gap list in its plan; split by landing). "6551 is still main priority please."
**Track rework, her yes 19:30:** DECISIONS Track 12-14; plan artifacts/trainworld/scratch/orchestrator/simplify-track/rework-plan.md (Opus, Neon check PASS WITH FIXES folded in); tasks T-6576 to T-6580 filed, T-6518/T-6519/T-6573 rewritten; T-6570 replaced by T-6579 (close it when T-6579 lands; tree t6570 kept until then). Close stations: keep the one-step neighbor curve (her "whatever is simpler").
**Ready to land after the musts:** T-6553 waypoint buttons (her two tooltips and changelog line are with her).
**Paused, resume by name after the musts:** T-6366 (Korea probe, rebase onto T-6551, then her two screenshots). T-6522 (rerun its test, Opus review). T-6542 (one room short in t6542_terminal_platforms_turn_separately).
**After the release cut, 0.5.0.4** (notes/plan-0.5.0.4.md): T-6525 fares (Neon running; then changelog, Opus close check, DECISIONS replaces T-3753, close T-5218, NYC and Asia diffs), T-6531, T-6532; city load (notes/city-load-scale-2026-12-14.md, two fixes to plan and file); edit speed; T-6462 (28 small gaps to compare with master, report r-bfb93872 unread on purpose); T-6574 (longer passing loops, her yes), T-6474, T-6476, T-6318, T-6518, T-6479; T-6491 (its top has her rule); T-6477, T-6538, T-6495; T-6515 to T-6517; T-6537; T-6543 to T-6545; T-6513; T-6521; T-6568 parked by her.
**Right after the fixes, kept light (her):** T-6519, then T-6573 (T-6534 and T-6492 wait for it: notes/refusals-2026-12-14.md). T-6572 (time limits in tests).
**Settings changer** waits for her yes in its own tab: the three skill pointers, deleting handoff line 110, the light smoke line. `.agents/skills/orchestrate-trainworld/SKILL.md` line 48 points to the same deleted section.
**Server** live at 0e5d106 since 16:07 (boards by continent and region, account fixes), pushed.
**Hotfix list for live 0.4.7.x:** fares of a new line copied from a deleted one (T-5634, T-6286); candidate T-6420's fault (a broken browser save blocks its account copies). Batch them.
**Players, for her to answer:** weik's Melaka line turns back at Tampin now (notes/T-6428.md). Check Chongqing North's shape (4 tracks becoming 2) on 8800 once. Whether Laluan Tambun's drawing warning is gone.
**Task ids:** next free is T-6586; world data files in the same range: `tasks.py add` first, launch only if it says "filed".
**Disk:** keep C: over 46 GB (t6462 parked 19:40 freed 23 GB; publish/2026-12-14, 3.4 GB, on R2, can go).
**Owed, older:** Osaka train-count edit in the browser (T-6336 diag 3); T-6345 browser benches; T-6348 follow-up "Offers and the way-back check read where trains stop" (P3, not filed); figure diffs T-6398, T-6317, T-6283 L3, T-6276, T-6278, T-6267, T-6266, T-6467, T-6484, T-6478, T-6362; edit_bench runs for T-6404, T-6412.
**Tooling to file now the freeze is over:** edit_bench's default save to boblovespi; refuse a commit while landing.lock is held; `restore_game.py list` is done (T-6547); deploy.py --verify's entry script check fails on its own parsing (12-14: checked by hand, page fine); beta builds are all labelled "v0.5 beta" in feedback-inbox/builds.json; T-6302, T-6303, T-6312, T-6259; saves review leftovers (gemini/b0501-saves-review.md); Niigata Line 4 pieces 366/367 gap to T-6431's landing check.
**Release leftovers:** open-source sync for 0.4.x; master sync of v0.4.7.3/0.4.7.4 updates.ts and changelog json; push tags v0.4.7.3, v0.4.7.4, v0.5.0.2 (local).
**Traps:** no commits while landing.lock is held. tasks.py launch takes `--files` as one comma-separated string. A codex worker has no `say`: stop and start again. A builder can't make trees. A Gemini worker can't write outside its tree: copy files in for it. Planner and worker "Ask Anita" lines land on her ask list by themselves: answer technical ones at once. A stopped review worker: one Opus classification of its failures, then resume. `git commit -- trainworld/TASKS.md` commits tasks.py's archive moves too: commit ARCHIVE.md with it. Claude builders run Bash through `builder.py run <run> -- '<command>'`.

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
- Never clear trainworld/data/work/pre-T5548: Anita wants it kept indefinitely (12-14, through world data). The queue's disk limit is 40 GB now (T-6530).
- Release prep (12-13, 0.5.0.1): the freeze kept at the start of prep went stale when world data shipped Ecuador and synced master's game json to a newer freeze; snap8800 and freeze.py build then refuse the release commit. Re-run `freeze.py list` right before the final build and keep the freeze that matches the release commit's game json (snap8800 names the mismatch). Superseded by her 12-13 call (DECISIONS Tooling and process): next release cuts a short-lived release branch at the tested commit; world data asked to confirm its sync leaves it alone. Publish skill and orchestrator-ref "release prep" still need the step written in (skill edits go through the settings changer).
- NYC figure diff scripts (scratch/fd6124/run.sh, fdtrack/run5.sh): add `git -C .tw-trees/<t> checkout -- trainworld/app/src/game/` before each tree remove line, or `agent-tree.mjs remove` refuses the dirty tree and it is left behind (orchestrator 8, 12-11).
- keep_hunks.py on TASKS.md after tasks.py moved a task block (launch, finish) can commit a duplicate or a dropped task (12-11, T-6164 twice): after staging, count the ids in `git show HEAD:trainworld/TASKS.md`.
- `git commit -- <paths>` commits the paths' whole working copy, not the staged hunks: after keep_hunks, commit with no paths (12-12).
- tasks.py add: title at most 10 words, Context at most 60; a line whose open tasks are all done needs another line (`--section` matches two headings); ids: check TASKS.md and ARCHIVE.md for the next free one, world data files in the same range.
- In the app (her 22:34 "ok all moved over"): Monitor and background commands work; a held cross-session message drops after 5 min, so keep sessions in one permission mode; never tick the app's Worktree box (trees only via agent-tree.mjs); the terminal `claude` must stay on PATH for claude_agent.py workers.
- Bench and measuring briefs: never tell a worker to run `reports.py show` (orchestrator-only; tree_guard refuses it). Twice on 12-08 (t5837b, t5835b) a bench worker stopped on it; brief only the commands it runs.
- Leftover worktrees with a data JUNCTION inside (never delete recursively; T-5804 cases): artifacts/trainworld/scratch/figdiff-t5668/A and B. A worktree entry for C:\Users\anita\AppData\Local\Temp\claude\s\996424601333\scratchpad\before remains though its folder is gone (`git worktree prune` clears it).
- gemini_agent.py stop keeps the conversation id since T-5867 (12-08), so `resume` after a stop should continue it; not yet proven live (T-6194's landing check proves it). Until then, a spinning worker may still get a new run on the same tree with the diagnosis in its brief.
- agent_cargo.py's rerun-note check needs a NEW `## Before rerun N` section each time and parses its cause table only with leading pipes (`| cause | count | what to do |`); an Astra worker lost two resumes to it on 12-12 (T-6283). Say so in the resume note when a run had >10 failures.
- Persistent processes, don't kill: `serve.py` (8800), `rebuildq.py run`.
- Agent-tool subagents run with the orchestrator's permissions (can `git apply`, rebase); claude_agent.py workers rebase their own tree (T-5551).
- Agents keep adding task ids in code comments; landing's branch-delta gate catches it; a one-line fix via a small subagent.
- Uncommitted on purpose: `TODO.md` (hers), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`, `notes/T-4214.md`.
