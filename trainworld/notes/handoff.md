# Orchestrator handoff, trainworld

Orchestrator: session 0b021709-20f4-4dd0-9386-df82fe08ed73, name trainworld orchestrator 10, account 1, since 2026-12-16 10:30
Updated: 2026-12-16 10:55

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** **Goals: trainworld/GOALS.md.** Her 12-15: finish track rework and edit speed first; aim for 2-3 track tasks at once (her 12-16 evening; 4 were running then, so start none until below 3) (docs/orchestrator.md "Choosing what to start"). Live: beta 0.5.0.3, live game 0.4.7.4; no hotfixes unless she calls one. Next release 0.5.0.4: notes/plan-0.5.0.4.md (stale since 12-15: rewrite it from 12-16's landings).
**Her 12-16 calls (also in asks-log):** a goal may get worse when she approves it in an answered ask (trainworld/CLAUDE.md Goals bullet; finish --goal-ok, T-6735 landed 814d5c853); every rule question quotes old and new wording in that message (docs/orchestrator.md "Telling her"); passing tracks keep today's features, T-6724 closed (DECISIONS Track); fake hops go everywhere, old saves mended on load (T-6726, her call on build and option A/B pending).
**8800:** 0d990a20 (T-6570 and earlier). Rebuild after the next round (T-6534, T-6482, T-6661 L1a, T-6710, T-6735, T-6722 since).
**Landed 12-16:** orch 7: T-6717, T-6495 L1 (left open), T-6564, T-6689, T-6570, T-6482, T-6534, T-6661 L1a 0d2ac1181 (rest: T-6727, T-6728, T-6729), T-6710 4bf8a7874 (changed R9 unlisted: a-2026-12-16-28). Orch 10: T-6735 814d5c853.
**Mid-landing:** t6603 tree as T-6722 with --goal-ok a-2026-12-16-22, T-6603 kept open with --left (World Sandbox day-73 load 418 rounds, 8.72 s native vs master's 465, 8.15 s: judge after T-6723 lands, close if as fast as before). Log artifacts/trainworld/scratch/orchestrator/finish-6603.log.
**Running (Astra):**
- T-6723 (t6723): edit settle 407 -> 125 rounds on World Sandbox; its load rose 465 -> 653 rounds. Cause found: Capacity::fill counts a line as fixed at full rate on one crossing before cutting it elsewhere, so an unheld line gets zero and settling loops (master too). Told: leave the probe, report, and give the fill fix as a follow-up task (file it from the report). Full suite: 3 failures (question 10:58, reached world data while this file was briefly empty).
- T-6486 (t6486): fix written; two calls by orch 10: keep A's pick (R22: the arriving copy holds it), check closed-lap arrivals only, autofill_in matches arrivals leaving each lap's departure out. Running regression plus full suite.
- T-6487 (t6487, 10:33): reversing a track never moves its joins.
- T-6727 (t6727, 10:43): L1 of notes/T-6661-plan.md, a platform runs across track type and spacing changes. Then T-6728 (L2), before T-6702.
**Her open questions (asks.py list):** a-2026-12-16-26 T-6726 (build? option A: added track takes over the far join, or B). Put to her 10:47 with R9 rebased on T-6710's: "Tracks meet at nodes where trains follow stored moves, rails of joined pieces of 2 or more tracks meet within 0.5 m, and a blueprint node leaves through routes intact until Construct splits the host track." a-2026-12-16-28 R9 as T-6710 reworded it (keep?). a-2026-12-16-27 is world data's (France long trips).
**Up next, in order:** T-6705 (her yes; R27/D6), T-6718 + T-6612 (her R66 yes; finish --task T-6718,T-6612), T-6728 (after T-6727), T-6702 then T-6703 (plan order: after T-6727 and T-6728), T-6491 (after t6603 lands: shares wasm/saves.rs), T-6625 (after t6603), T-6726 (on her answer), T-6725 (P3, blueprint pairs widen like built).
**Her Test (in chat):** 8800: pairs at 102-106% thicker than one line?; passing tracks at a Paulstrasse-like station; Guro lines on their tracks.
**Owed:** NYC figure diff covering T-6570, T-6534, T-6722, T-6710, T-6723 (once landed) plus the 12-15/16 list: T-6610, T-6617, T-6576, T-6537, T-6577, T-6634, T-6640, T-6578, T-6579, T-6672, T-6544, T-6670, T-6666, T-6671, T-6611, T-6668, T-6674, T-6580, T-5951, T-6531.
**To check:** T-6722's worker flagged that a late water or bus-stop rebuild can clear an earlier rail count-reduction flag (notes/T-6722.md): verify, then file. Every T-6724 scene run showed the red I6 invariant banner ("found later") on plain scenes: look at it with T-6726. Track rules grew today (106 -> 107 rows after R102 deleted); T8 wants fewer.
**To file:** (1) i18n.mjs --no-scan fails on master for existing keys (help.shiftTrack, help.autoClick, help.autoTrack; trackPicture.makeAuto in 15 languages): small Neon translation task. (2) agent_cargo.py's core wait inside a Codex sandbox can't create cores.json.lock. (3) agent_cargo.py --save refuses artifacts/trainworld/held-saves/saves/ for workers: allowlist read-only after a Neon review. (4) P3 idea: can the end-of-load T-4932 Auto-link pass go now that settle_old_joins stores Auto joins? (5) play.mjs's 10-call cap per worker run stopped a screenshot builder twice (s6724): raise for screenshot briefs or say so in briefs. (6) T-6723's Capacity::fill follow-up (from its report). (7) finish's not-done guard reads one report per task, so a two-task tree's last report covers only one (T-6603/T-6722, 12-16).
**Disk:** C: about 50 GB free after the publish copy (her yes) and the target-demand cleanup.
**Lessons 12-16:** finish's WIP step commits untracked build output in trees older than fdfc7dfb2: `git ls-files trainworld/sim/target-demand` before finish (T-6721). `finish --left T-x` never with `--task T-x`; `--rest` can't name a task in the same `--task`. A close check wanting the rest named needs every follow-up in `--rest T-a,T-b,T-c`. brief.py can take the wrong landing's Production files from a multi-landing plan, and misses a "- **Production files**" list item: check --files against the landing's own list. Test files never go in --files. A task whose Context names its plan only in prose needs "Plan: <path>" for launch. While this file has no Orchestrator line naming you, worker questions route to world data.
**China packs out on purpose (world data, 12-16 02:53):** packs return region by region; a watch "missing: data/packs" line for China is expected.
**Lead, not filed:** I5 drawn-gap banner at load on master: her North America day-640 save, boblovespi day 506. Check against T-6626, T-6593 and held-saves first.
**Trees kept, no agent:** t6553 (P1, 300+ behind: fresh worker, or file and remove). t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t5960l, t6720, t6731: no agent on the board at takeover, not in orch 7's list: check owner (world data?) and file or remove. t6305/t6431/t6438 0 MB non-worktree folders (never delete recursively). Old trees' work as patches: artifacts/trainworld/scratch/<tree>/fetched/old-<tree>-wip.patch.
**Standbys (her 12-16 evening: "pelase have 4 standby sessions started", for the night):** besides A (local_12a6b341) and B (local_998743a6), C local_b253af69, D local_7d83234a, E local_ee8b063d, F local_9127cd21. At a handover take any live `standby: trainworld <letter>`, A first; replacements wait for her own turn as usual.
**Task ids:** next free T-6737 (check TASKS.md and ARCHIVE.md; world data files in the same range).

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-15 18:30 world data orch 16: T-6694 (P3, after T-6656) is a sim/ task for you: joint_gravity.rs stops reading
  the seamless list (Rust part of notes/T-6656-plan.md; T-6656's Python part is with Astra t6656 now). No rush: a
  missing list already reads as empty.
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
