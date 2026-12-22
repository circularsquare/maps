# Fast agents, review and where the time goes (2026-12-20)

Written by a Fable helper for Anita's two questions on 12-20:

1. Could fast but weaker agents (Helium) be used better, so more runs at once and the results can still be trusted?
2. "It seems like the takeaway is maybe that review is the bottleneck. How might we speed up or improve how we review?"

Read-only work. Nothing was built, tested or changed apart from this file and scratch scripts.

## Short answer

- **Review is not the bottleneck by the clock.** A review starts within a minute of the build report, takes 4 minutes, and is about 5% of a reviewed task's time. The fix round after a review with findings is 11%. Waiting to land plus landing is 33%.
- **Review is what makes the results trustworthy.** 60% of first code reviews ask for changes, and about 4 in 5 of those name a bug a player would meet or a wrong figure. That is roughly 25 real bugs a day stopped before master, from Neon and Astra, the stronger builders.
- **So a faster, weaker builder would not help much.** The first build is 15 minutes of a 51-minute median task. A weaker builder raises the share of builds with a bug, and each review with findings already adds about 25 minutes.
- **What actually caps "more running at once"** is, in order: the landing lane (one at a time, busy 49% of the clock, 15 minutes per sim landing), the orchestrator's own context (a session fills up after about 9 landed tasks), and the Rust compile (two thirds of every test run is compiling, and every sim agent and every landing pays it).
- **Fast agents fit as readers, not writers**: several quick reads of a plan before the build, each from one angle. That is where the published evidence is best too.

## 1. Where the time goes

### What was counted

Every tree landed from 2026-12-16 00:00 UTC to 2026-12-21 03:00 UTC: **441 landings, about 88 a day**. For each one the scripts stitched together its launch rows, worker sessions, reports, review files, close-check files, finish logs and landing row. 418 could be timed from launch to landing. 404 landed before the release hold (taken as 12-20 18:00 UTC onward, where landings per hour drop to 0-2) and 14 during or after it. Six trees that sat parked for over 8 hours (t6806, t6553, t6534, t6570, t6732, t7110, waiting on her or on other work) are left out of the averages, since those six alone are 235 of 708 hours. That leaves **398 trees on normal days**.

### Launch to landed, normal days (398 trees)

Median 51 minutes, mean 71, slowest tenth over 150.

| Part | Share of time | Mean min | Median min | Slowest tenth over |
|---|---|---|---|---|
| First build (launch to first report) | 28% | 19.7 | 15.4 | 38 |
| Reviews running (code, visual, text, draft close check) | 4% | 3.1 | 2.1 | 7 |
| Builder sessions after the first report (fixing findings, closing steps, reruns) | 27% | 19.3 | 7.0 | 56 |
| Diagnosis and helper sessions | 3% | 2.0 | 0 | 0 |
| Nothing running between steps | 7% | 4.9 | 0.5 | 8 |
| Finished, waiting for landing to start | 16% | 11.3 | 2.0 | 28 |
| Landing checks running | 14% | 9.9 | 4.7 | 27 |
| Fixing a refused landing, and gaps between attempts | 3% | 2.1 | 0 | 1 |

(The shares add to slightly over 100% because a review and a builder session sometimes overlap.)

Split by who built it:

| | Trees | Median | Mean | Landing checks, median |
|---|---|---|---|---|
| Neon (mostly sim/) | 173 | 66 min | 80 | 10.0 min |
| Astra (mostly app and tools) | 187 | 34 min | 53 | 1.6 min |
| No code review (tooling, docs, UI-only, small) | 134 | 25 min | 37 | 0.9 min |
| With a code review | 264 | 70 min | 89 | 9.2 min |

### Before launch (thin)

| Part | Trees it could be read for | Median | Mean |
|---|---|---|---|
| Filed to plan started | 110 | about 6 h | 30 h |
| Plan started to plan checked | 203 | 20 min | 24 min |
| Plan ready to launch | 213 | 9 min | 3.6 h |

The wait to be planned is a priority queue, not a jam: tasks wait because other tasks come first. Filing time is only known to the nearest commit of TASKS.md, and only for about half the trees, so treat the first row as rough. Planning plus its check is a steady 20 minutes.

### The 12-20 release hold, kept apart

14 trees landed during or after the hold. For them, waiting to land was **63% of their time** (median 26 minutes, mean 107, slowest over 6 hours), against 16% normally. The landing round that followed, four trees together, took 94 minutes because each sim tree ran the Rust suite on its own and two ran it twice.

### How many run at once, against the maximum

Sampled every 5 minutes over the normal days:

- **Code agents actually writing: mean 2.45, median 2.** Five or more were writing 12% of the time. None were writing 11% of the time. The most ever was 7.
- **Trees open on the board (launched, not yet landed): mean 5.9.** Seven or more 40% of the time.
- The limits are a target of 5 and a maximum of 7 (`TARGET_AGENTS`, `MAX_AGENTS` in tools/tasks.py).

So the board is usually near full, but fewer than half the open trees have a builder working at any moment. The rest are in review, waiting to land or landing. The maximum counts trees, and a tree spends about 45% of its life not being written.

Cores: the cap is 14 of 16 threads. When this was read, 13 were claimed by two Rust builds, one game check and two jobs from other projects. No history of core use is kept, so the only figure is from landings: 30 of 472 landing calls waited for cores, about 89 minutes in all. A Rust build claims 3 cores, so the machine fits about four at once with nothing else running.

### First runs

- **A worker run that fails or is stopped outright is rare**: Neon 9 of 223 build runs (4%), Astra 2 of 252 (under 1%).
- **A relaunch after a failed premise**: 28 relaunch notes on 23 of 418 trees (5.5%). Reading them, about half say no run failed (staged work, a tree removed at a stage landing, held by her). About 14 are real: seven were a test or fixture built wrong (t6477, t6932, t6933, and t6513 four times), seven were a plan whose premise turned out false (t6495, t6603, t6900, t6930, t7106, t7239, t6176b).
- **The first report says "done" on 45% of trees** (188 of 418). 28% stop on purpose for the review. By keyword in the report's last line, 27 trees (6%) reported a test still failing and 19 a check still to run. The usual tree has two builder sessions (172 trees), not one (136); 97 trees had three or more.

### The landing lane

472 landing calls on normal days:

- 388 landed something: median 5 minutes, mean 9.1, slowest tenth over 24.
- **84 landed nothing (18%)**, costing 8.4 hours. Most common causes: a rebase conflict (10), held saves failing (10), a typecheck or test error after the rebase, files edited in the tree after a copy.
- 441 of the 472 calls were for a single tree. The round form (`--and`) was used 31 times.
- **A landing was running 49% of the clock** (55.9 of 114 hours).
- **A sim landing takes 15 minutes** (median of 140 one-tree landings that ran the Rust suite; mean 17.1). A landing with no Rust run takes 1.2 minutes (225 landings).
- **241 full Rust runs inside landings**, 7.5 minutes each at the median, 31.6 hours in all. 25 single landings ran the suite twice because master's sim/ moved between the first run and the lock.
- 117 WASM rebuilds inside landings, 4 minutes each, 8 hours in all.
- Inside a Rust run (174 single-suite runs): about 60 s of compile checks, 180 s or more compiling the test program, then the tests. **Two thirds of each run is over before the first test starts.** The build profile is already tuned (T-5463, T-5738), so the remaining lever is the size of the one crate.

The wait to land (mean 11.3 minutes) is about what one-at-a-time landing at 49% busy should give by the textbook queue formula (about 10.7 minutes with these service times). That is a formula, not a measurement, but it means the wait is the lane, not slow reactions. It also means the lane is the first wall: at twice today's sim volume it would be busy nearly all the time and the wait would grow without limit.

### The orchestrator

From the handoff commit messages, the trainworld orchestrator handed over at the 500k mark **9 times on 12-19 and 9 times on 12-20**, so a session lasts about 2.5 hours and carries about 9 to 10 landed trees. Every report, review verdict and landing passes through its context. More agents fill it faster. I did not measure what share of that context is routine tree traffic; that is the thinnest figure here that a recommendation leans on.

### Which figures are solid, which are thin

- **Solid**: landing counts, landing durations, Rust run times and counts, review durations, verdict lines, worker run endings, handovers per day. These are read straight from logs and file times.
- **Fair**: the phase split per tree. It joins six kinds of record by tree name and time. 23 of 441 trees could not be timed. Review start is taken from when the brief or diff was written, known for 231 of 295 code reviews.
- **Thin**: waits before launch; cores (no history); the orchestrator's cost per tree; anything about Helium (one finished run, T-7273, 11 minutes, when this was read).

## 2. Is review the bottleneck?

### By the clock: no

For the 231 code reviews whose start is known:

| Step | Median | Mean | Slowest tenth over |
|---|---|---|---|
| Build report to review starting | 0.4 min | 1.3 | 0.9 |
| The review itself | 4.0 min | 4.2 | 6.6 |
| Review answer to the fix starting (findings only) | 0.3 min | 3.4 | 4.3 |
| The fix session after findings | 13.8 min | 19.0 | 44 |

For the 264 reviewed trees, as shares of their launch-to-landed time:

| | Share | Mean per tree |
|---|---|---|
| Waiting for a review to start | 1.3% | 1.2 min |
| Reviews running | 4.2% | 3.7 min |
| Waiting for the fix to start | 2.0% | 1.7 min |
| Fix sessions after findings | 11.0% | 9.8 min |
| **Review and its fix round together** | **18.5%** | **16.4 min** |
| Finished, waiting for landing | 16.6% | 14.8 min |
| Landing, first attempt to landed | 16.1% | 14.4 min |
| **Waiting to land and landing together** | **32.7%** | **29.2 min** |

What a review outcome does to the whole task (median launch to landed): no review 25 minutes, review passes 52, "fix first" 77, "fail or redo" 83. So a review that passes costs little, and one with findings adds about 25 minutes. That 25 minutes is the price of the bug, not of the review.

Reviewed trees are slower mainly because they are the bigger, harder tasks (first build 17 minutes against 10, and they are the ones that run the Rust suite at landing).

### What reviews catch

261 first code reviews on normal days (two thirds of trees get one):

- **40% pass** (105)
- **39% "fix first"** (101)
- **21% "fail" or "redo simpler"** (55)

Of the 156 that asked for changes, I read the verdict and findings of a random 60 (59 usable) and sorted each by its most serious finding:

| What the review caught | Of 59 | Share |
|---|---|---|
| A bug a player would meet: wrong behaviour, wrong look, wrong message, a crash | 38 | 64% |
| Lost data, wrong figures or money, or a player's own choice overwritten | 8 | 14% |
| The code was right and a test or fixture was wrong | 4 | 7% |
| Code organisation only: redo simpler, a rule written twice, docs, a wrong comment | 6 | 10% |
| Missed places only (stale translation keys left in 16 files) | 1 | 2% |
| A bug in a tool | 1 | 2% |
| Nothing worth a fix round | 1 | 2% |

About 9 of the 38 player-visible bugs are also "missed places" by nature: one place was changed and its twin was not (the hover and the click disagree, the placer and the finder pick different tracks, the picker uses a different width than the drawing).

Examples, in the reviewers' words shortened: adding a track to a built piece with a blueprint node panics (t6703); a dragged-out line vanishes while the edit is pending (T-6897); moved trains keep their old hour's riders and fares (T-7151); closing an open line drops the start station's platform pick (t6486); a fill overwrites a side the player chose (T-7152); a refund goes negative in a mixed held group (T-6566); a clean-up tool would delete fresh empty folders under a live Rust build (T-7271).

Scaled to all first reviews: about 40% find nothing, about 38% find a player-visible bug, about 8% find lost data or wrong figures, about 6% are organisation only, about 4% are a wrong test. At 55 first reviews a day that is **about 25 real bugs a day caught before master**.

Two cautions. I sorted by what the reviewer wrote and did not check findings against the code, so false alarms are not counted (a fix session followed most reviews with findings, which suggests builders mostly agreed). And "fail" is partly the reviewer's habit: Opus said fail or redo on 38 of 99 reviews, Neon on 11 of 82, and Opus reviews Neon's sim work, which is the harder work.

The close check at the end earns its place too: 30 of 177 draft checks (17%) and 26 of 335 landing checks (8%) said "not done". One caught an edit that had become 4.1 times slower (T-6603, T-6722); one caught a save that did not keep the owned monorail cars (T-4485).

### Do different kinds of change deserve different reviews?

They already get them: tooling, docs, UI-only and text-only changes skip the code review, and those 134 trees land in 25 minutes at the median. Among the reviewed ones, the first-review pass rate differs a lot:

| | Reviews | Pass | Fix first | Fail or redo |
|---|---|---|---|---|
| Refactor | 41 | 63% | 27% | 10% |
| Delete | 10 | 50% | 40% | 10% |
| Fix | 141 | 37% | 43% | 20% |
| Feature | 55 | 31% | 33% | 36% |
| 30 changed lines or fewer | 26 | 65% | 27% | 8% |
| 31 to 100 lines | 76 | 53% | 30% | 17% |
| 101 to 300 lines | 99 | 32% | 43% | 24% |
| Over 300 lines | 60 | 27% | 47% | 27% |
| Built by Astra | 114 | 47% | 43% | 10% |
| Built by Neon | 122 | 30% | 37% | 33% |
| Astra refactors | 20 | 75% | 25% | 0% |

Reading of it:

- **Small changes and refactors**: about 1 in 3 still gets a finding, and the review costs 4 minutes. Dropping it would save very little time and let those through. Keep it.
- **Features and big changes**: fewer than 1 in 3 pass. Here the review is not too heavy; it is too late. **72 of the 156 reviews with findings (46%) flag a plan-level miss** (the reviewer's "PLAN CHANGE" mark): a case the plan never considered, found only after the code was written. That is the part worth moving earlier.

### What a check could catch instead

- **Already checkable, not checked before the review** (about 4 of the 59, 7%): a missing or stale translation key (the check `checks/i18n.mjs` exists but is not in the worker's gate file or the landing checks, as far as a search of those two files shows); unrelated game-data files riding along in a worker's diff (t6563, and t7292's diff carried about 5,400 such lines); tests deleted where the plan said to change them (t7162).
- **Checkable with a test that says "these two must agree"** (about 9 of 59, 15%): hover against click, placer against finder, picker against drawing. The code-health tasks that fold two copies into one (T-7055, T-7057, T-7059) remove this kind at the root, which is better than a check.
- **A wrong test with right code** (7%): no check tells these apart; a reader has to. This is a good job for a cheap fast reader.
- **Everything else** (about 70%): edge cases found by reading, such as a two-lap ring, a train moved across midnight, a second load in the same tab, a station with a player-set side. The Rust suite, the held saves and the daily random-edit run do not reach these today, and I would not expect a new check to.

### So how to improve review

1. Leave its speed alone. Four minutes with under a minute of waiting is not worth work.
2. Catch plan-level misses before the build (change 3 below).
3. Put the three mechanical kinds into the worker's gate (change 4 below).
4. Keep folding twin copies of a rule; each fold retires a kind of finding.
5. Not yet: a cheaper reviewer in place of Neon or Opus. Published tests put model reviewers at roughly half their comments being false alarms, and each false alarm here would cost a 14-minute fix session. If she wants to try one, run it in shadow beside the real review on 20 trees first and count what it finds and what it invents.

## 3. What others report

Sources are mostly single-author posts and vendor pages; the few papers are named. Ten searches.

- **Many attempts, a test picks the winner.** The careful version is the CodeMonkeys paper: many candidate patches, generated tests vote, a model picks among the top few. Write-ups of tools that do this say gains flatten at 3 to 5 attempts and that choosing the winner is the hard part, harder than producing attempts. Cost is N times the tokens; time is the slowest attempt plus the judging. ([CodeMonkeys](https://arxiv.org/html/2501.14723v1), [a tool's notes on best-of-N](https://bernstein.readthedocs.io/en/latest/concepts/best-of-n/), [a post on judging](https://baeseokjae.github.io/posts/best-of-n-coding-agents-with-llm-as-verifier/))
- **Parallel helpers under one lead agent.** A 2026 study found they raised hidden-test pass rates by only 1 to 5 points at up to 3.8 times the cost, and that one sentence telling a single agent to check its work recovered most of the gain. They help when an agent stops checking too early or a long session stops improving. ([paper](https://arxiv.org/abs/2611.33893))
- **A strong model with cheap helpers, measured by one developer.** On two real tasks the split cost 16% to 40% more and took longer than the strong model alone, because the strong model still had to read and check everything the cheap ones wrote. ([post](https://flaviocopes.com/one-model-for-everything/))
- **Cheap agents that search instead of write.** The best measured result: a small model that only explores the repository and hands back file and line ranges raised solve rates by up to 5.5 points while cutting the main agent's tokens by up to 60%. The common advice is to keep edits on the strong model and give small models work whose output is short and easy to check. ([FastContext paper](https://arxiv.org/html/2606.14066))
- **A strong model plans, a cheaper one types the edits.** Aider measured this in 2024: 85% for the pair against 84% for the strong model alone, so about even on quality and cheaper. ([Aider's write-up](https://aider.chat/2024/09/26/architect.html))
- **Cheap first, stronger on a failed test.** Papers report 10% to 80% cost savings depending on the setup; none measures elapsed time on real repositories. ([model cascading](https://arxiv.org/abs/2405.15842v2), [strong and weak models together](https://arxiv.org/html/2505.20182v1))
- **A week of five agents on a 51,000-line Rust project** (the closest account to this setup): 47 tasks done, 8 failed and reassigned, 12 merges blocked by the test gate (3 serious), 4 merge conflicts. With 3 builders it was comfortable; with 5, conflicts rose and the author spent more time watching for stuck agents. The author's conclusion was that the codebase, not the tooling, was the limit. ([post](https://dev.to/battyterm/what-i-learned-supervising-5-ai-agents-on-a-real-project-cl8))
- **Clean merges that break master.** Two agents in separate trees, both passing their own tests, merged without conflict and broke the total on master. Separate trees keep files apart, not shared assumptions. ([post](https://flaviocopes.com/parallel-agent-conflicts/))
- **Merge queues that batch.** Vendors' own figures: 20 changes a day at 30 minutes of tests each is 10 hours of testing one by one and 2.5 hours in batches of four; a failed batch is split and retested. The cost is that a batch passes or fails together, and commits inside a batch are not each tested. ([Mergify](https://mergify.com/learn/merge-queue/batching), [Trunk](https://docs.trunk.io/merge-queue/batching), [Graphite](https://graphite.com/blog/merge-queue-batching))
- **Review as the limit elsewhere.** Summaries of a working paper on 655 firms say pull requests per worker rose 36% a year after adopting coding agents while time to merge rose by about two days. I did not open the paper itself. Vendor surveys say the same in louder numbers. Those are human reviewers; here the reviewer is a model and takes 4 minutes. ([one summary](https://dzone.com/articles/ai-code-review-bottlenecks))
- **Model reviewers.** One vendor's test on known bugs found cheap models reach 75% to 86% of the best models' score at a tenth to a thirtieth of the cost, with about half of all comments wrong for every model. ([benchmark](https://factory.ai/news/code-review-benchmark), [SWR-Bench](https://arxiv.org/pdf/2509.01494))
- **Tests the agent wrote for itself.** A paper that strengthened a public benchmark's tests rejected about a fifth of the patches that had passed, and the top agent's score fell from 79% to 62%. Other work finds agent-written tests often assert too little. The advice is tests the agent cannot edit. Trainworld already has this rule (a worker stops before changing a test's expected result) and review still caught four wrong tests in 59. ([SWE-ABS paper](https://arxiv.org/abs/2603.00520), [a practitioner's list of the ways agents weaken tests](https://www.vincentschmalbach.com/how-to-stop-a-coding-agent-from-weakening-or-faking-tests-to-make-them-pass/), [paper on agent patches and tests](https://arxiv.org/pdf/2611.34875))

What carries over: weaker models pay off where the output is short and a check or a stronger reader can judge it quickly; more builders stop helping at about 3 to 5 because of shared code and merging; picking a winner needs a judge you trust, and for most of this game's code no such judge exists.

## 4. What this codebase can prove without a reader

| Proof | What it shows | What it misses |
|---|---|---|
| TypeScript typecheck (5 to 15 s) | Names, shapes, a rename or move done everywhere | Behaviour |
| Rust suite (about 1,230 track tests, about 1,580 with demand; 7 to 10 min on 3 cores) | The cases someone wrote a test for | The edge cases reviews keep finding: 60% of builds that compile and pass their own tests still get findings |
| Held saves (40 saves, about 1,850 running lines with pinned routes) | Old saves load to the same routes | Edits after load, the look |
| Seeded random-edit checks (incremental strokes, labels, state rows, station complexes) | State worked out step by step matches a full rebuild | Whether the rebuild itself is right |
| Daily random-edit run on AWS (`edit_fuzz`) | No panics on NYC | Wrong but quiet results |
| NYC figure diff at landing | Total trips and the lines that move most | Small cases the NYC save doesn't have |
| Counts (lines deleted, a search that must return nothing, the Deletes block) | A delete or fold happened | Nothing important for those tasks |
| Translation key check | Keys present in every language | Wording |
| Screenshots | Nothing by themselves; someone has to look | |

**Proves itself, so a light check or none is enough** (and mostly already gets none): tools and checks outside world data, docs, translations, renames and moves, deleting code nothing calls. In TASKS.md that is most of the checks line (30 open), code-health and cleanup (16), parts of small-fixes (21).

**Does not prove itself**: track rules and routing (track-rework, track-simplify, passing-tracks), edit speed (38 open tasks; a benchmark gives a number but single runs are noisy and a speedup can quietly change figures), demand and money, saves, anything where the look is the result (map-look, track-drawing), and world data, where a plausible wrong join survives.

**What would have to exist first to trust more**:

- For drawing refactors that claim "nothing looks different": a picture comparison between master and the tree over the zoom sweep that fails on any changed pixel. Today the before and after sheets are compared by eye.
- For edits that claim "same behaviour as master": the same recorded edit script run on both builds and compared. The held saves do this for loading only.
- For both: the judge has to be trusted before any "many attempts, pick the winner" scheme makes sense, and each sim attempt costs a 3-core Rust run.

## 5. Recommended changes, in order of value

### 1. One Rust run per landing round

Today each sim tree runs the Rust suite on its own inside its landing, and again if master's sim/ moved first. Land ready sim trees as a round: rebase them in order, run the suite once on the last, land all.

- **Saves**: 241 full runs in under five days, 31.6 hours on 3 cores. With rounds of about three and a retry in halves when a round fails, about 150 fewer runs, roughly 4 hours a day of 3 cores. The lane goes from 49% busy to about 30%, and the wait to land from 11 minutes to about 5 by the queue formula: 6 to 8 minutes off a 71-minute mean, about 10%. The larger point is room: today's lane fills at about twice the current sim volume.
- **Cost**: a change inside the landing tool, whose round form exists but still tests each tree separately. One planned task, reviewed, since it is the tool that writes master.
- **What could go wrong**: one bad tree fails the round and the split costs extra runs. A commit in the middle of a round is not tested on its own (each tree was tested alone before the rebase, and the tip of the round is tested). Publish checks are untouched, so the live game sees the same tests as now.
- **Trial**: three days. Full Rust runs per landed sim tree, now about 1.2, should fall under 0.6, and the lane's busy share under 35%, with no more "landed nothing" calls than today's 18%.

### 2. Routine steps run without the orchestrator; it sees the exceptions

The middle of a task is already fixed by the landing rules: on "code written" start the review; on a plain pass or "fix" verdict with no plan-change mark, resume the builder with the findings file; on "done" with a passing draft close check, queue the tree for the next landing round. A small script can do those. Plan changes, "redo simpler", refusals, anything for Anita and anything unexpected go to the orchestrator as now.

- **Saves**: orchestrator sessions fill up every 2.5 hours at 9 to 10 landed trees each, 9 handovers a day. If routine traffic is half of that, a session carries twice the trees, which is what "more running at once" needs. It also trims the 4.9 minutes of nothing-running between steps.
- **Cost**: tooling to write and keep. It is thin on evidence: the share of orchestrator context that is routine was not measured.
- **What could go wrong**: the script acts on a verdict it misread. Limit it to the exact verdict forms and stop on anything else. It is more machinery, which she dislikes; the trade is that it removes orchestrator steps and adds no rule.
- **Trial**: first measure one orchestrator session and go on only if routine tree steps are over a third of its context. Then app (Astra) trees only for two days. Landed trees per orchestrator session should go from about 9.5 to 14 or more.

### 3. Helium as a reader of plans, before the build

For sim plans, start three quick reads beside the existing plan check, each with one question: what happens on undo and redo; what happens to an old save and a second load; which other places read or draw what this plan moves (hover, click, panel, picker). At most three findings each, sent to the planner, never to the orchestrator.

- **Saves**: 46% of reviews with findings flag a plan-level miss, and a review with findings adds about 25 minutes plus, for sim, another Rust run. Catching a third of those earlier is about 24 trees in five days, about 2 hours a day of builder time. Small on average (about 2 minutes per reviewed tree); it matters most for the "redo simpler" cases, which become design rounds.
- **Cost**: three reads of about 2 minutes per plan, in parallel, on the fast model. One more step in planning.
- **What could go wrong**: noise that sends planners after non-problems. The cap of three findings and the planner's right to ignore them limit it. If the number below doesn't move, delete the step.
- **Trial**: 20 sim plans. The share of first reviews carrying a plan-change mark, 30% now (77 of 261), should fall under 20%.

### 4. Three mechanical checks in the worker's gate

Run the existing translation key check when translation files change; refuse game-data files in a worker's diff; list any test the diff deletes in the worker's report.

- **Saves**: about 7% of reviews with findings, roughly two fix rounds a day at 14 to 19 minutes each, and reviewer attention for the real bugs.
- **Cost**: a small change to one gate file.
- **What could go wrong**: a false refusal on a legitimate data change; give it the same escape the other gates have.
- **Trial**: one week. These three kinds should stop appearing in review findings.

### What to keep as it is

- **The code review** where it runs today. It finds a real bug in nearly half of builds in 4 minutes.
- **The exemptions** (tooling, docs, UI-only, text-only). They already give the fast path: 25 minutes at the median.
- **The close check**, the plan check, diagnosis before a rerun, held saves at landing.
- **The Helium builder trial exactly as she set it on 12-20** (small, well-defined, provable tasks, with an Opus review). Judge it by its first-review pass rate and sessions per task against Astra on the same kinds (Astra refactors pass 75% first time), not by speed. On these tasks the build is about 7 of 13 minutes, so a builder twice as fast saves 3 to 5 minutes a task.
- **Not recommended now**: many attempts with a test picking the winner. For sim work each attempt costs a 3-core Rust run and the tests are not a judge that review trusts; for look, the judge is an eye.

### If one thing changed that isn't on the list

The Rust crate is one unit of about 160,000 lines of game code plus its tests, and two thirds of every test run is compiling it. Every sim agent, every fix round and every landing waits on that. Splitting it so a change recompiles less would speed up all three at once. I could not measure the gain without building, published accounts give advice rather than numbers, and it is a large refactor, so it is named here and not recommended.

## What I'm unsure of

- Whether the review findings are all true. They are counted from the reviewers' own words on a sample of 59.
- How much of the orchestrator's context is routine tree traffic (change 2 rests on it).
- Core use over time. Only a snapshot and the landing waits exist.
- The queue estimate for the wait to land. It fits the measured 11 minutes, which is encouraging, not proof.
- Neon against Astra. Neon gets the harder sim work and the stricter reviewer, so the pass rates do not compare the models.
- Helium itself. One finished run.

## Sources

Records (all under `C:\Users\anita\projects\maps\`):

- [landings.jsonl](landings.jsonl), [launches.jsonl](launches.jsonl), [agent-tokens.jsonl](agent-tokens.jsonl), [agent-reports/read/](agent-reports/read/), [handoff-log.md](handoff-log.md)
- Worker runs: `artifacts/trainworld/gemini/agents/*/state.json`, `artifacts/trainworld/codex/agents/*/state.json`
- Reviews: [artifacts/trainworld/review/](../../artifacts/trainworld/review/), [artifacts/trainworld/claude-reviews/](../../artifacts/trainworld/claude-reviews/), [artifacts/trainworld/gemini/](../../artifacts/trainworld/gemini/), and `notes/T-*-review.md`
- Landing logs: `artifacts/trainworld/finish-*.log`
- Handovers: commit messages on `trainworld/notes/handoff.md`
- Rules read: [CLAUDE.md](../CLAUDE.md), [docs/orchestrator.md](../docs/orchestrator.md), [docs/orchestrator/agents.md](../docs/orchestrator/agents.md), [docs/orchestrator/landing.md](../docs/orchestrator/landing.md), [docs/code-map.md](../docs/code-map.md), [TASKS.md](../TASKS.md)
- An earlier look at the workflow: [workflow-fable-2026-12-09.md](../../artifacts/trainworld/review/workflow-fable-2026-12-09.md)

Scripts and their output, in [artifacts/trainworld/scratch/fast-agents/](../../artifacts/trainworld/scratch/fast-agents/): `timeline.py` (joins the records per tree, writes `trees.json`), `analyze.py` to `analyze5.py` (the tables; outputs in the matching `.out` files), `rust_split.py` (compile against test time), `hours.py` (landings per hour, for the hold), `peek_reviews.py` (review findings). The 60 sampled reviews are listed in `analyze4.out` from the line starting "==== 60".

Web pages are linked in section 3.
