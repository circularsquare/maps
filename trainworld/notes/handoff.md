# Orchestrator handoff, trainworld

Orchestrator: session 13bd4cb0-30e9-44c1-982b-3f269bffc941, name trainworld orchestrator 13, account 1, since 2026-12-12 13:46
Updated: 2026-12-12 15:25

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Her direction (12-12, DECISIONS.md Track):** beta 0.5.0.1 when more automatic crossover cases work (T-6299, T-6332, T-6323), tonight if ready (her yes to publish). Beta exit conditions (docs/orchestrator.md Scope): no line newly stopped on held community saves; >99% of real world network starts' lines running (T-6330); speed within 20% of 0.4.7; every track tool by tap. Her plan doc: notes/plan-0.5.0.1.md, keep it current. She is out, reachable by remote control: decide what's reversible, don't stall on her. (Evening: she is home.)

**Landed 12-12 by orchestrator 13:** T-6295, T-6331, T-6315 (c573-c575), T-6330 probe notes (left open).

**Running, in landing order (T-6299 first; T-6335 and T-6281 rebase onto it: shared mend_tests.rs, realsave.rs):**
- t6299 T-6299 (Astra): finish refused on a compile error after rebase (T-6315's E32 call to lay_line at stations.rs:1574 lacks the new argument 5); resumed to fix it + full suite. Then land: `agent-tree.mjs finish t6299 "Old saves keep a line running with a v0.4-style turnback at an end where no crossover fits." --task T-6299 --rest T-6337 --outcome "..." --change fix`. Community saves checked: no line newly stopped (Korea 30 to 13, Asahikawa 99 to 97, day-212 22 = 22; Korea load-time test passed). Then reword changelog item (its "every line running" is false), NYC figure diff (also T-6276/6278/6267/6266/6315/6281), 8800 rebuild, then T-6332, T-6323, T-6300, T-6283 L1.
- t6335 T-6335 (Astra): real network starts load at their pack's level: 1,714 of 1,838 lines run (was 9). Code-written review FAIL (artifacts/trainworld/claude-reviews/t6335.md: stamp the level in pipeline/realnet.py's two pack writers); resumed to fix + full checks. Land after T-6299.
- t6281 T-6281 (Astra): done after review fix (r-f0b7b49b: holds kept). Land after T-6299 (rebase), NYC figure diff expected unchanged.
- t6320b (Sonnet builder, orchestrator 13's session): v0472 half of the Belgrade bench (master done: 58-stop line 18 s a click at 0.4 s gaps, 42 s at 1.5 s; half network wait, rest queue behind clickPath). Then land T-6320 and put the fix to her with numbers (likely the survey's E: hold demand's snapshot while Edit stops is open); T-6321 (rows first) worth only ~0.3-6%.

**T-6283 live re-order:** plan notes/T-6283-plan3.md (her answers folded: no re-order hover, near then far pass in the click, dragging and Sort stops removed on normal lines). 3 landings: L1 hop table (~110 min Astra) after T-6299 lands; L2 remove dragging + Sort stops (~90); L3 re-order every edit (~150); L2 and L3 ship together. Open with her: E33 hover wording (a-115; she asked what it means: show her a screenshot of today's stop hover before re-asking). Tree t6283 is dead weight: remove via agent-tree.mjs.

**Her other open points:** E32 on built track (a-107; she finds keeping built crossovers fixed weird; options put to her: move and charge / refuse / leave room; pick move and charge). T-6300's mark: no extra height, quieter than a broken-line alert (plan top). 0.5.0.1 ships as its own beta update with its own changelog (notes/plan-0.5.0.1.md). Her question on why T-6299 had several measuring runs is answered: briefs asking before/after set up a master tree from the start.

**Ready, next slots:** T-6332 (plan + check committed, ~75 min Astra in tree t6332) and T-6323 after T-6299. T-6339 phone box icons (~30 min, --trivial, Opus visual review). T-6337 community saves' stopped lines (diagnosis first). T-6336 after T-6335. T-6263 in Up next. T-6314 (Palmeiras-Barra Funda, diagnosis first): Connor's save artifacts/trainworld/feedback/discord/bug-reports/1581360765879713963-1-trainsworld-sao-paulo-day-925.save.
**Then:** T-6334 rules pass: apply notes/T-6334-proposal.md (no meaning changes) after T-6283/T-6299/T-6315/T-6332 land their rows; check its Unsure list against code; checks/track-rules.mjs. T-6300 (alert + after-show retry) after T-6299; T-6333 (bigger search in that retry) after T-6300. Korea group D (lines 87, 141: saved running, path breaks in a load step, notes/korea-lines-2026-12-12.md): no task yet. T-6324 has a load-time lead (capped existing-track searches).

**Owed by the orchestrator:** one NYC figure diff covering T-6276, T-6278, T-6267, T-6266 (pattern artifacts/trainworld/scratch/fdtrack/run5.sh). T-6310: v0.5 beta changelog entry after her board read (notes/T-6310.md; changelog/next.json uncommitted with that pass). 8800 = 02bfc4648, far behind master: rebuild when something she should test lands (T-6299 + T-6283 are the ones).

**After the tooling freeze (12-14):** T-6302, T-6303, T-6312, T-6297, T-6259; agent_cargo's rerun-note check (see "Only a person knows").

**Release leftovers:** open-source sync for 0.4.x (check export.py won't export master's beta code first); master sync of v0.4.7.3/0.4.7.4 updates.ts + changelog json; push tags v0.4.7.3/v0.4.7.4 (local on tw/t5900).

**Standbys:** B local_6030e730; A local_85f13744 becomes orchestrator 15 (12-12 15:25). Start a replacement on the next turn she begins.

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
