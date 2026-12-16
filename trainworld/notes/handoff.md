# Orchestrator handoff, trainworld

Orchestrator: session feba89a8-c956-436f-a85b-65662b6e15d3, name trainworld orchestrator 14, account 1, since 2026-12-16 14:46
Updated: 2026-12-16 14:46

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** **Goals: trainworld/GOALS.md.** Her 12-15: finish track rework and edit speed first; 2-3 track tasks at once (her 12-16). Live: beta 0.5.0.3, live game 0.4.7.4; no hotfixes unless she calls one. Next release 0.5.0.4: notes/plan-0.5.0.4.md (rewritten 13:45).
**Her 12-16 calls:** a goal may get worse with her answered ask (finish --goal-ok); every rule question quotes old and new wording in that message; passing tracks keep today's features (T-6724 closed); fake hops everywhere, old saves mended on load (T-6726, ask a-2026-12-16-26 open). Afternoon (to orch 12): "still outside but what are the things that most need me?"; "sure, 450m fine." (T-6705 design 3 option b, a-2026-12-16-32 answered).
**8800:** 706c1a158 (12:15), now ~40 commits behind master. Rebuild after this round (T-6723, T-6702, T-6750, T-6718, T-6703 to come) and send her Test item then.
**Landed 12-16 by orch 12:** T-6723 8744572a0 (c719), T-6702 14e124884; T-6750 715204a89 with --left (left: a quiet-machine Asia clickrun pair, master before vs after). Orch 12 wound down 15:0x, its trees removed.
**Running (Astra unless noted), with the calls made (each at the top of its plan):**
- T-6718 (t6718; finish with --task T-6718,T-6612): review findings being fixed. Calls: stored equal-count fans accepted at junctions too; widening changes only what it adds (existing tracks keep direction and joins, new track default_way beside a single, each tool's default on 2+); one shared helper for Tracks::widened and add_tracks_on; stored S1/D0/S2 fixture; superseded test expectations listed old -> new. Lands FIRST of the rebuild.rs pair.
- T-6703 (t6703, landing 9c of notes/T-6564-plan.md): review's 4 findings being fixed. Calls: host edits apply the record change then materialise blueprint nodes via split_plan; exact hit reuses; at MAX_BLUEPRINT_NODES keep a real split; same SPLIT_ROOM as real splits. Rebase onto T-6718 when it lands (tell it).
- T-6729 (t6729, L3 of notes/T-6661-plan.md): Add a track across a count change (R97) left as a follow-up task from its report.
- T-6751 (t6751, Astra, started 14:51): T-6269's L5 corridors cut, filed as its own task because T-6269 had landed in four pieces (plan notes/T-6269-plan.md). b6269r's bench (notes/T-6269-bench-resaved-2026-12-16.md): re-saved save removes 44% of the first-map gap, 11.7 s vs v0.4.7.2's 7.7 s; but trips take 122.6 s on it against 79.2 s on the 0.4 save (added to T-6260's Context). b6269r is orch 12's builder: it releases it.
- Planner p6737 (Opus, read-only) for T-6737; then a Neon plan check (gemini_audit.py, --out notes/T-6737-check.md), then Up next. T-6748 closed 14:5x: a duplicate of T-6736 (landed fbc695379).
**T-6705 (450 m turn-backs):** worker STOPPED (spinning). Design 3 (notes/T-6705-design3.md, Fable-checked, revised e150bbb9b): one 450 m zone per line, reverses too. Probe: 13 of 727 held-save lines go broken (notes/T-6705-probe-2026-12-16.md). Open ask a-2026-12-16-33: R27 'Trains turn back or reverse only at stops, or at a track end or a train length plus 40 m past a branch within 450 m of their line's stops.' and message 'Trains on this line reverse more than 450 m from any stop.' On her yes: file landing 1 (delete lending, Neon ~45 min) and landing 2 (zone checks + kept round-2 parts + test flips, Neon ~90 min) as tasks, build in a fresh tree from master copying design 3's "keep" list from t6705b, then remove t6705b. a-2026-12-16-31 (end line kept broken) folds into it.
**Up next:** T-4442 (next stage after T-6750: settle timing; check it has a plan), T-6625, T-6491. Plan being written: T-6737. Need plans: T-6269's line slots cut, T-6603's left (one same-method native load of World Sandbox day 73, master vs pre-T-6551, a builder).
**Owed:** NYC figure diff covering T-6570, T-6534, T-6722, T-6710, T-6723, T-6736 plus the 12-15/16 list (T-6610, T-6617, T-6576, T-6537, T-6577, T-6634, T-6640, T-6578, T-6579, T-6672, T-6544, T-6670, T-6666, T-6671, T-6611, T-6668, T-6674, T-6580, T-5951, T-6531). T-6668 still open though its main change landed; close with T-6705.
**To check:** T-6722's flag-clearing note (notes/T-6722.md); the red I6 banner on plain T-6724 scenes (with T-6726). Track rules 107 rows; T8 wants fewer.
**Lessons 12-16:** `agent-tree.mjs hold <t>` opens a merge window FOR <t> (others wait); it does not hold <t> back. perf_bench labels must be lowercase. brief.py takes the first "Production files" block of a multi-landing plan: give the landing's own list, and say the scope to the worker. A launch with --bench-only on a task another agent holds puts the builder on "no task": run builder.py new anyway. finish's WIP step commits untracked build output in trees older than fdfc7dfb2. `finish --left T-x` never with `--task T-x`. Test files never go in --files. A task's plan must be named "Plan: <path>" in its Context. Benchmarks on master are a builder's in a fresh master tree (workers are refused the main tree's tools).
**China packs out on purpose (world data):** a watch "missing: data/packs" line for China is expected.
**Lead, not filed:** I5 drawn-gap banner at load on master: her North America day-640 save, boblovespi day 506. Check against T-6626, T-6593 and held-saves first.
**Trees kept, no agent:** t6705b (T-6705 round 2, design 3's keep list comes from it). t6553 (P1, 300+ behind: fresh worker, or file and remove). t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t5960l, t6720, t6731 are world data's (told 13:10). t6305/t6431/t6438 0 MB non-worktree folders (never delete recursively).
**Standbys:** B used for orch 12's successor (now orch 14); C local_b253af69, D local_7d83234a, E local_ee8b063d, F local_9127cd21 remain. Take the lowest live letter; replacements wait for her own turn.
**Task ids:** next free T-6751 (check TASKS.md and ARCHIVE.md; world data files in the same range).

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
