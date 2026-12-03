I couldn't save this to a file because the session is read-only. The orchestrator should save it as `C:\Users\anita\projects\maps\trainworld\notes\retro-2026-12-03.md` and give Anita that path.

# Trainworld process retrospective, 2026-11-29 to 2026-12-03

This is a read-only spot check. I read:
- Anita's messages in Claude sessions e222ad47, ec380b06 and f72cd651.
- Her messages in Antigravity sessions d9caf1b2, b82f6520, 4aee38c7, 15932fa4 and de4f2dd3. I didn't open c3d84d0a.
- The project logs and docs: repeats.md, asks-log.jsonl, orch-messages.jsonl, handoff.md, DECISIONS.md, docs/orchestrator.md, the pathfinding report and notes/T-5410.md.
- The agent folders for the crossover, platform and add-track chains.

sessions.jsonl lists 27 orchestrator sessions in these 5 days. Times are UTC.

## 1. Summary

1. **Track rework was steered bug by bug for three days before anyone stepped back.** Each 8800 report became a task, each task became a patch, and the patches stacked.
   - The step back came on 12-03 with T-5410. Its report traces her six failures to about four splits in the design:
     - a line can count as "valid" without being able to turn around;
     - two route searches with different rules;
     - two stop models;
     - three meanings of "side by side".
   - Her words on 12-03 21:27: "its been like 3 days of work and my red line 4 is still running all the way around a huge loop".
   - `crossovers.rs` now has 5,120 lines and 33 commits since 11-30, the first day it shows in the log.
2. **The setup rewards keeping busy over finishing things.** The agent floor, the Stop hook and a 5-10 task Up next all push the orchestrator to start more work.
   - On 11-29 the hook made the orchestrator start "Tiny figure drift on China load" (T-1633), "Peaks from data the page throws away" and "Mongolia's reach lowered a little" in the middle of the track push.
   - The floor itself changed 6 times in 5 days (5, 4, 3, 4, 3, 4, 3).
   - Orchestrator messages count commits landed (564 since 11-29). They don't say which of her repeated bugs are actually gone.
3. **Testing doesn't match how she plays.**
   - The Rust tests run with auto-crossovers switched off (`wasm.rs:373`, `auto_crossovers: cfg!(not(test))`), so the behaviour she plays is mostly untested.
   - Fix agents report "0 min of game checks".
   - The Claude MCP playtests only tried the easy cases and were retired on 12-03.
   - Her Tallinn save is the only real test, and she is the one running it.
4. **Rules pile up faster than they get pruned, and settings flip within hours.** DECISIONS.md is 543 lines and has entries that contradict each other. The model split, the agent floor and the review rules each changed several times. Every flip means a doc edit, a hook edit and a successor re-reading the history.

## 2. What's working (keep it)

- **The asks log.** Asks are short and come with a recommendation, and she answers fast: on 11-30 between 13:20 and 13:26 she cleared seven. Re-asking in plain words works too: the T-5041 plan was re-asked that way at 19:03 and answered in two minutes.
- **repeats.md with "why the last fix missed".** This is the most honest file in the project. Entries like "Why T-5089 missed: `Stop::Loose` only ran for anchor stations..." are exactly what the next agent needs.
- **The T-5410 report.** It reads the code instead of re-running the game, names the causes, separates certain from likely, and ends with an order for simplifying. It should be the model for every bug that keeps coming back.
- **Her 12-03 additions are the right kind:**
  - the track rule precedence (player act > existing rails stay put > cheapest automatic choice > looks);
  - the "invariant fix" keyword;
  - the 2,000-line landing check (T-5411);
  - the watchdog for stalled orchestrators (T-5308).
- **Continuity.** 27 sessions and a switch between Claude and Gemini orchestrators, with no lost work visible. handoff.md and `handoff.py status` do their job.
- **Landing tools.** One `finish ... --and` run per round, the WASM marker, one worktree per agent. The work landed fast and I saw no sign of a broken master.
- **The feature freeze held for features agents proposed.** After 12-01, rival mode, friends and messages, and park and ride went to P4 or after 0.5 without argument.
- **She is decisive and hands over real decisions.** For example, on 12-03 22:30: "i yield to you to make the decision ultimately. lets do whatever is most elegant". That only works if agents then treat the decision as theirs.

## 3. What orchestrators and workers should do differently

**3.1 Patching instead of stepping back.**
- The rule already exists. trainworld/CLAUDE.md says "fix the cause rather than the case", and repeats.md says a brief for a repeat starts by explaining why the last fix missed. Nobody applied it to whole families of bugs.
- **Exact-stop and turnaround bugs** went through T-5122, T-5199, T-5244 (four stages), T-5348, T-5357 and T-5407.
  - T-5410 then found one cause: clicking a platform on the map runs the simple-mode pipeline, and `run_line_turnbacks_core` rebuilds both runs' exact stop lists from scratch.
  - In the report's words: "Earlier patches each cover one case of this. None removes the cause."
- **Cross-feature drift:** T-4865 (11-30) let double track be drawn up to 20 m apart. Station templates still stop looking at an 8.5 m gap (`LANE_GAP_M`), so a 10 m double refuses an island platform.
  - The setting was added without checking the other code that reads the same geometry.
  - Every track landing should check for this.
- **Rule to adopt:** when a bug family has two entries in repeats.md, the next agent writes a T-5410-style explanation before anyone patches. No third patch on a family without one.

**3.2 Fix and rebase chains.**
- `auto-crossovers-sim` (T-5049) took 15 agent runs between 11-30 23:57 and 12-01 15:32: sim, sim2 to sim4, rebase, resolve, fix to fix7, and level.
  - It went through five save-review rounds (`auto-crossovers-sim-saves.md` to `saves5.md`), and each round found something new.
  - The save level was juggled along the way (`OLD_TURNBACKS` 61 then 63, LEVEL 59 to 64).
  - T-5049 is also the change that made trains reverse only on the same track, which is the root of red line 4's loop.
- `added-plat-blueprint` took 6 runs and `add-track-shift-and-plus` took 5.
- When review keeps finding new problems after two rounds, the design is usually wrong, and one more fix won't settle it.
- **Rule to adopt:** at most 2 fix rounds per tree. Before a third, the orchestrator asks for a short design note or splits the change.

**3.3 Chasing the floor and Up next.**
- On 11-29 the Stop hook said "Only 4 agents run on the board (minimum 5, aim 6-8). Start T-4703 (Mongolia's reach lowered a little)". It then pushed T-4156, T-3160, T-3493, T-2458 and T-1633. Anita, in the same session: "we're kinda heading into not super high prio tasks".
- Between 11-30 23:38 and 12-01 01:16, six big design asks went to her: T-4860, T-4864, T-3979, T-3780, T-5120 and T-5121, about 25 separate choices in all.
- On 12-01, more asks followed: save lineage, friends and messages, rival mode, park and ride, and fare per stop. She declared the feature freeze that day.
- Also on 12-01, during the freeze, the board message feed and drawer were built (T-5167, T-5177, T-5178).
- **Fix:** the floor counts only v0.5 work that is ready to start. When none is ready, the hook stays quiet.

**3.4 Testing on made-up cases.**
- Because auto-crossovers are off in tests, every T-5049 fix report showed passing cargo tests (1,309, then 1,360) while red line 4 kept looping.
- Each fix adds a test for the exact reported shape, for example `t5066_delete_blueprint_track_keeps_built_face0_platform_across_reload`. A test like that confirms the patch, not the rule.
- Her 12-03 12:05: "taht should be something we test for. if we detect it ever happenign with any code path, we should detect that as an error".
- **Fix:** a track landing check built on real saves. Load `tallinn-repro.save` and her other repro saves with auto-crossovers on, and check on every edit path:
  - no existing rail moves;
  - every line is drawn as one continuous path;
  - every line can complete its cycle (out, turn, back, turn).

**3.5 Briefs that the permissions can't support.**
- T-5410 couldn't decode the save "because the shell's permission rules blocked the Python one-liner". Its three open questions are exactly the ones that needed the save.
- Overnight 12-02 to 12-03 the orchestrator sat on a permission prompt for about 8 hours. Her 12:56: "you stalled all night on a permission check".
- The same morning, more agent starts raised prompts ("that spawned a permission check").
- **Fix:** before sending a brief, check that the tree's allowlist covers every command it asks for. The watchdog catches stalls; this check prevents them.

**3.6 Orchestrator weight and messages.**
- Her 12-03 14:45: "are you doing all this yourself? please use subagents...". repeats.md already has the same complaint from 11-25 ("i feel like i have to ask this every 4 orchestrators"). It now happens on the Gemini orchestrators too.
- The 12-01 board messages were 300-500 word lists of task ids and commit hashes. She read them in batches hours later (22:01, 23:00, then 12-02 20:30).
- handoff.md is carrying "CRITICAL ... (preserve verbatim!)" blocks and 8 open repeats waiting for her check on 8800.
- **Fix:** every 8800 rebuild message starts with one line per open repeat, for example "red line 4 loop: not fixed yet" or "station ghost: should be fixed, try X". Commit lists go below that, or nowhere.

**3.7 Asking her again about settled things.**
- 11-30 00:22, tram track over water: "you guys have asked me this like 4 times before". In the same batch, about the Helsinki save: "i already did this a whilea go?".
- "Placed track never moves" has three DECISIONS entries (12-01 and twice on 12-02), and it still broke on 12-03: "as i've said many dozen times". A rule that only exists as prose protects nothing. It needs the test from 3.4.

## 4. What Anita might consider doing differently

- **Standing rules that pull against each other.** On 12-01 DECISIONS gained "v0.5 feature freeze", "workflow speedups are usually P1" and "playtest tools P1", all while the floor and Up next stayed in force. With little v0.5 work ready, the floor wins and the freeze leaks. Say which one wins, for example "during a freeze the floor is off".
- **Settings that flip within hours.**
  - Agent floor: down to 4 on 11-29, 3 on 12-01 (orchestrator), 4 on 12-02, 3 at 04:41 on 12-03, 4 at 13:02, 3 at 21:48.
  - Model split: Gemini for review only (11-27), then Gemini agents for track and a Gemini orchestrator (11-30), then Neon for most track work (12-02), then Opus by default (12-03), then track stays on Neon (12-03 17:13), then Opus for more work (21:40).
  - Each flip makes sense on its own. Together they cost a doc and hook edit each time.
  - A short "current settings" block that changes in one line, with no DECISIONS entry, would make flips cheap.
- **Prune DECISIONS and orchestrator.md.** Superseded entries still sit next to their replacements:
  - 10-28 "No automatic crossovers" next to the 11-30 auto-built crossovers;
  - 11-27 "only save, lost-edit, crash or wrong-money findings are fixed" next to 11-28 "Review findings are fixed when found";
  - 11-28 "Timing runs go to AWS by default" next to 11-30 "AWS is given up";
  - the precedence rule appears twice under Track (lines 27 and 112).

  The file's own header says a later choice replaces the old entry; that isn't happening.
- **Ask for the plain explanation earlier.** There were signals well before the 12-03 step back:
  - the station ghost alignment repeat had 5 claimed fixes by 12-01;
  - her own "the task titles kinda seem like specific fixes to me" (12-03 16:13).

  Asking "explain this system to me in plain words first" at the third claimed fix would have started it sooner.
- **Batches of big track decisions late in the day.** The 11-30 to 12-01 batch had about 25 choices, and she answered all of them by 01:23. The answers were thoughtful, and several changed the recommendation. But nobody could see how the rules would combine:
  - auto-crossovers only when assigning stops;
  - no invisible jumps between tracks;
  - one-way doubles.

  Together these left red line 4 with no way to turn. For track designs it's fair to ask "what does this change about what already works?" before saying yes.
- **Passing ideas become scope during a freeze.** Small asks took agent and landing slots from track work:
  - cross-border fare proration (12-02, "if easy we should do this");
  - the advanced fares cap from 12 to 50;
  - crowding panel pixel tweaks and vertical CJK text;
  - a gray loading dot;
  - the beta opt-in page on 8800.

  Tagging these "idea, not for 0.5", or having the orchestrator ask by default during a freeze, keeps the queue honest.
- **Test against a known 8800 build.** On 12-02 at 18:18 she had been testing an out-of-date 8800 ("my bad"). Starting from the hash in the latest message saves a round trip.
- **Target dates against invariant fixes.** "would be nice to get beta out tonight" (12-03 16:47), with about 10 open P1 track tasks, pushes agents towards quick patches. That's an hour after she asked for invariant fixes. Saying which one matters more when they conflict would help.

## 5. Top 5 changes to make now, most useful first

1. **Finish the step back before any more track patches.** (Orchestrator, with her yes.)
   - Build T-5410's order as designed slices:
     - (a) a line is valid only if it completes its whole cycle;
     - (b) one route search, with crossovers and reversals as costed choices (Option B, which she already handed over);
     - (c) one stop model.
   - The one-line fix for the island refusal (the station gap follows the track spacing setting) can go first.
   - No new track patch tasks until slice (a) lands, except crash, save-loss or wrong-money bugs.
2. **The real-save track check from 3.4.** (Orchestrator files one task; a worker builds it.)
   - Her repro saves, auto-crossovers on, and the three checks on every edit path. Every track landing must pass it.
   - Switch the test default to `auto_crossovers: true` and turn it off only in tests that mean to. This replaces the retired MCP playtests.
3. **Make the floor follow scope.** (Anita decides; the orchestrator changes `MIN_AGENTS`, the Stop hook and docs/orchestrator.md.) During a freeze, the hook counts only v0.5 tasks (track rework, exact stops, pathfinding, release prep). With none ready, it stays quiet, and the Up next minimum drops to whatever is ready.
4. **Cap fix chains at two rounds.** (Orchestrator, docs/orchestrator.md "Running agents".) After two fix or review rounds on one tree, get a short design note or split the change. A third save-review round only for save-loss findings.
5. **One prune pass and a settings block.** (A worker drafts, Anita signs off.)
   - Remove the superseded entries from section 4, and others like them, from DECISIONS.md and orchestrator.md.
   - Move the floor and the model split into a one-line "current settings" block.
   - Make each 8800 message start with the state of her open repeats.

**For Anita (for the orchestrator to pass on)**

Questions
- During the v0.5 freeze, should the agent floor count only v0.5 work, and stay quiet when none is ready? I'd say yes.
- Hold all new track patches until T-5410's slice (a), "a line is valid only if it can turn at both ends", lands? I'd say yes, except crash, save-loss and money bugs.
- Beta tonight or invariant fixes first, when the two conflict? I'd put the invariant fixes first.

VERDICT: PASS (process retrospective; no code diff was under review)
