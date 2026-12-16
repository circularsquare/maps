# Orchestrator handoff, trainworld

Orchestrator: session 05093640-abf6-4bcc-8bda-262291a510b4, name trainworld orchestrator 4b, account 1, since 2026-12-16 04:23
Updated: 2026-12-16 07:10

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** **Goals: trainworld/GOALS.md.** Her 12-15: finish track rework and edit speed first; aim for 3-4 track tasks at once (docs/orchestrator.md "Choosing what to start", her 12-16). Live: beta 0.5.0.3, live game 0.4.7.4; no hotfixes unless she calls one. Next release 0.5.0.4: notes/plan-0.5.0.4.md (not rewritten since 12-15: update it from 12-16's landings).
**Her day off 12-16:** on her first own turn, top up trainworld standbys to about 6 (`tools/ops/next_orchestrator.py trainworld --standby` prints the call; extend its name list) and tell world data to do the same. Only C was left when orch 4b handed over to it, so none are left now. No session can be started from an automatic turn.
**8800:** rebuilt 01:10 (98aa5b3b), far behind master: rebuild (player-visible since: T-6668, T-6580, T-5951, T-6669, T-6713, T-6531, T-6657, T-6630, T-6610, T-6617, T-6176). China's packs are out until world data's rebuild ships them.
**Landed 12-16 by orch 4b:** T-6667 bd6991e42 (E28 gone), T-6630 6e33337f3, T-6614 12417d728, T-6685 L1 e80e35d41, T-6686 a0af8984a, T-6610 b58f89039, T-6617 def0dcead, T-6688 (L2), T-6176 978abde6e. Rules: 107 -> 106 rows, 5352 -> 5326 words.
**Running (board max 7, world data holds t5960l):**
- bm2 (Sonnet bench builder, an Agent subagent of orch 4b's session, so its report reaches orch 4b, who passes it on): T-6564 NYC 3+3 vs master tree mbench, then T-6717 Asia clicks, then T-6603's perf_bench compare (dists artifacts/trainworld/perfbench/dist/master-6603 and T-6603). Results go into each tree's notes "## Bench". Vites from orch 4b's shell: mbench 5191, t6564 5192, t4442 5193. Afterwards: stop those Vites, delete t6564's and t4442's sim/target-demand (build output), remove mbench (`git -C .tw-trees/mbench checkout -- trainworld/app/src/game/`, then `agent-tree.mjs remove mbench`).
- T-6564 (tree t6564, 9a1, Fate done): land if no NYC row is 2x worse than master (--change feature); then T-6710 (planned), then T-6702, T-6703.
- T-6717 (tree t4442, T-4442's landing 1, Neon review PASS): land after its Asia bench (--change fix).
- T-6603 (tree t6603, Fate done, Neon review PASS; World Sandbox 73 native load 8.6 -> 6.8 s): land after its perf_bench compare if no save is 2x worse (--change fix). Then start T-6625.
- T-6689 (T-6685 L3, tree t6689, Astra, 07:00, port 5186).
- T-6719 landed, and master's rail totals are pinned in artifacts/trainworld/held-saves/reference.json (held-saves now fails a save that loses track).
**Up next:** T-6269 (first-map bench vs v0.4.7.2; perf_bench builds are the orchestrator's), T-6625 (plan b8edc0774, T-6628 folded in; after T-6603 lands).
**Planned, waiting on her:**
- T-6661 (stations across a track change; four Astra landings L1a 60, L1 85, L2 50, L3 90; order 9a1, L1a, L1, L2, T-6702, T-6610, L3, T-6492): rule changes a-2026-12-16-12; extras a-2026-12-16-11, -13. On her yes, file L1, L2, L3 as their own tasks (L1a is T-6661). Tell her T-6497 closes at L1.
- T-6718 + T-6612 (plan 58fb43cee; one landing, 60 min Astra; check fixes go in the brief): R66 wording a-2026-12-16-15. Launch as T-6718, finish --task T-6718,T-6612; T-6718's drawing-order part closes as designed (her 12-11 words).
- T-6618 (plan f8f1626c9, check FAIL only on the goal conflict plus two small gaps): a-2026-12-16-14, Track 3 (ease 4 old rail ends) vs Track 1 (keep as saved, orch 4b's pick, closes it unbuilt).
- T-6705 (plan notes/T-6705-plan.md): a-2026-12-16-7 rule wording.
- Other open asks: a-2026-12-16-17 (blueprint pairs widen too?), a-2026-12-16-18 (delete publish/20261214-114527, 7.3 GB; hiberfil), a-2026-12-15-22.
**Her Test (filed in chat, not an ask):** after the 8800 rebuild, do pairs at 102-106% look thicker than one line, or push toward 110% (sheet artifacts/trainworld/review/t6176-pairs.png)?
**Next, in order:** T-6710 after T-6564; T-6625 after T-6603; plan T-6483 from T-6718's R66 wording once she answers; T-6698 (Opus spike first), T-6704; T-6693, T-6682 need plans.
**To file:** (1) i18n.mjs --no-scan fails on master for existing keys (help.shiftTrack, help.autoClick, help.autoTrack missing context; trackPicture.makeAuto missing {key} in 15 languages): a small Neon translation task. (2) agent_cargo.py's core wait inside a Codex sandbox can't create cores.json.lock. (3) agent_cargo.py --save refuses artifacts/trainworld/held-saves/saves/ for workers (T-6603, T-6617 needed copies in scratch/<worker>/fetched/): allowlist the folder read-only, after a Neon review of the rule. (4) Idea from T-6617's planner, P3: can the end-of-load T-4932 Auto-link pass go now that settle_old_joins stores Auto joins?
**Owed:** NYC figure diff covering T-6610 + T-6617 + T-6603 (once landed) + T-6576 + T-6537 + T-6577 + T-6634 + T-6640 + T-6578 + T-6579 + T-6672 + T-6544 + T-6670 + T-6666 + T-6671 + T-6611 + T-6668 + T-6674 + T-6580 + T-5951 + T-6531 (fares).
**Disk:** C: 35 GB (12-16 07:00; target 60). The 7.3 GB publish copy and hiberfil wait on her (a-2026-12-16-18). After bm2: target-demand folders and mbench (about 25 GB).
**Lessons 12-16:** a worker's test files go out of `--files` (tests never count; a declared one blocks other launches). Bench pairs must share one master base: check `git merge-base` of every tree before a pair (t4442 was on an older master). snap_wasm's sim/target-demand is now ignored (fdfc7dfb2); a tree made before that floods the watch with clash lines until it rebases. In a .ps1 script, keep `$ErrorActionPreference = 'Continue'`: cores.py writes its wait lines to stderr. Use `finish --left T-x` without `--task T-x`. A bench builder's report reaches only the session that started it: write results into the task's notes in the tree before finish. PowerShell 5.1 splits double quotes inside a native argument.
**China packs out on purpose (world data, 12-16 02:53):** t6709-cn-build unregistered 711 China zones; packs return region by region. Backup trainworld/data/work/pre-T6709/20261216-025359. A watch "missing: data/packs" line for China in that window is expected.
**Lead, not filed:** I5 drawn-gap banner at load on master: her North America day-640 save, and boblovespi day 506 (243 places, worst line 46 at 4.32 px). Check against T-6626, T-6593 and held-saves before filing.
**Trees kept, no agent:** t6176 (stale, not reused by T-6176's landed plan: remove after reading its diff), t6553 (P1), t6570 (P1), t6534 (all 300+ behind: fresh worker with rebase, or file and remove). t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6305/t6431/t6438 0 MB non-worktree folders (never delete recursively).
**Task ids:** next free T-6720 (check TASKS.md and ARCHIVE.md; world data files in the same range).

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
