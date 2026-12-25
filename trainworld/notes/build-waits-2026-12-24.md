# Where builders' waiting goes, and what to do about it (2026-12-24)

Sources: builders' background outputs (159 test runs today with one start each), 34 run records left in living trees
(`agent-cargo-runs.jsonl`), 101 `finish-*.log`, 81 `guard.log`. Progress lines come once a minute, so sums from them are up to
half a minute a run low.
## 1. The wait, split
| Today | runs | waiting for cores | compile check first | compiling and linking | running tests |
|---|---|---|---|---|---|
| Builders' test runs, minutes in all | 159 | 133 (11%) | 105 (9%) | 770 (66%) | 166 (14%) |
| Landings' full suites, minutes in all | 20 | 7 | 28 | 89 | 70 |

- 45 of the 159 waited for cores at all. Compiles over a minute: median 5 min, 4 to 5 all day and night, 7 from 18:00 (worst 21 to 29).
- All builders' hours, from guard.log: filtered tests 15.1 h (150 runs), game probes 9.7, compile check 5.5, WASM 4.2, edit-work 1.8.
## 2. Why compiling takes 5 minutes
1. **The incremental build reuses none of its machine code.** `[profile.agent]` sets `codegen-units = 16`. rustc makes the units by
   merging the 360-odd modules by size into 16, so any edit shifts the merge. In all 16 pairs of consecutive builds in six
   living trees, **0 of 16 units were reused** and only 2 to 5 kept their name. So a one-line edit re-optimises 198,000 lines. T-5738
   compared 16 with 256 units on a 22-file edit only (275 s both); a small edit was never measured.
2. **One crate**: `sim/` is 258,000 lines, 198,000 in `track/`, 72,000 of those test files. A filtered run compiles every test. Checking types and
   listing what to compile runs on one thread, so more cores don't shorten it.
3. **The machine is oversubscribed in the evening.** 8 real cores (16 logical), cap 14, all 16 at 100% at 20:48. Builds run below normal on
   3 pinned logical cores; unpinned work shares them: the world run's 4 processes, two hover counts and a script at normal priority,
   compile checks (which claim nothing), the game. One build got 67 CPU seconds in its first 6 minutes.
4. **The compile check repeats the front half** of the build that follows it: 105 min today, for 28 compile errors in 684 runs since 12-22.
5. Not the cause: the linker (lld, seconds), a cold tree (the seed copy took 11 s in T-5463), disk (queue 0). The WASM build shares nothing with the
   tests (another target); the check shares nothing either. Antivirus is on and was not measured.
6. **The core queue has no order.** Whoever asks when cores come free gets them. A game check waited 19 minutes for 2 cores while builds that
   came later started.
## 3. Trial of fix A (scratch copy, own target folders, 3 claimed cores, below normal, 20:39 to 21:18)
| Build | 16 units, now | 4096 units |
|---|---|---|
| Cold: wall / CPU seconds | 1085 / 723 | 626 / 700 |
| Edit of c409ef0c9 (2 files, 100 lines): wall / CPU | **392 / 596** | **238 / 278** |
| Units reused after that edit | not read here; 0 in the living trees | 704 of 728 |

One edit, one run each, on a busy machine: trust the CPU column (53% less) over the wall (39% less), and the cold walls not at all. The 24 redone units
are still 35 of 97 MB: three hold the crate's Vec, iterator and drop code (11.5, 5.2, 4.7 MB) and any edit may touch them.
**Not done: the 9-file edit, the full suite under both settings, and so the check that test results and test time are the same.** Fix A must not
land before that. The driver (`drive2.py`, log `logs/trial.out`, in this session's scratchpad `bw/`) was still on those steps at 21:18.
## 4. Fixes, best first
| Fix | Saves | How often a day | What it could break |
|---|---|---|---|
| A. Stop merging units: `codegen-units = 4096` in `[profile.agent]` | about 40% of an edit's build, 154 of 392 s; on today's 770 min of compiling about 5 h | about 145 builds, plus full suites; WASM not tried | agent builds only (`release` and `wasm` don't inherit it, so the shipped game is unchanged). Tests may run slower: not measured. Rebuild the seed once |
| B. World run at idle priority while builds run; hover counts and compile checks claimed and pinned | the same type check took 275 s at 20:47 and 54 s at 20:58 | every evening build | the world run is slower in the evening |
| C. Builder rebases just before its full suite | the landing's rerun, median 11 min, when master's `sim/` hasn't moved since | 20 of 40 landings reran today | nothing: the landing already skips only when the tested `sim/` is the landed one |
| D. No separate compile check before a filtered run | 0.7 min a run | about 150 | a typing mistake shows after the wait for cores, about a minute in (28 in 684 runs). The full `check` before a report stays |
| E. Split `t3651_passing_tracks_click_order_never_matters` into its six cases | 1 to 3 min in the 10 of 24 suites where it ran on alone at the end | about 55 full suites | nothing: same cases and orders, on three threads instead of one |
| F. Serve the core queue in order of arrival (`cores.py`) | the 19-minute waits | evenings | nothing |
- Fewer builds with more cores each: not tried. The front half of a build uses one core, so more cores help only the second half.
- Not now: splitting the crate or moving the tests out. `track/` is one tangle of private calls, days of work. Opt-level 0: tests ran six times slower (T-5738).
## 5. Every check on a track change
Minutes are today's medians (worst in brackets), waits included. "Caught" is since 12-22 unless said.
| Check | Builder | Landing | Run twice? | What it caught |
|---|---|---|---|---|
| Gates (with track rules) | 0.3 | 0.3 (2.2) | yes, seconds | 2 track-rule stops |
| Typecheck | 0.2 | 0.1 (0.3) | yes, seconds | 2 type errors |
| Compile check | 0.8 to 2 (6) | 1.3, inside the suite | yes | 28 compile errors |
| **Full Rust suite** | **10 (26)** | **11 (25)**, or 0 when `sim/` is what the builder tested (20 of 40) | **yes** | builder: 17 of 117 runs failed. Landing: 0 of 100 reruns since 12-21, 5 of 411 in all logs, last on 12-20 |
| **WASM build** | **3 (19)** | **4 (9)** in the tree, then **3 (8)** in the main tree | **up to three times** | nothing itself; the typecheck, game runs and counts need it |
| Held saves | 0.3 (20) | 0 when loading didn't change, else 1.3 (5) | yes | 2 landings stopped (T-7404, T-7462) |
| edit-work, typical save | 0.5 | not run | no | busy-stop hover +34% (T-7618), planned stop +26% (T-7631) |
| **edit-work, big save** | **3 quiet, 9 to 14 evenings; 10 to 30 with the new steps** | not run | no | busy-stop +47% (T-7589), +21% (T-7631) |
| Game run | 0.5 a probe (8) | not run | no | not counted |
| Wiki build | not run | 0.1 | no | 1 stop |
| Close check (Neon) | not run | not timed | no | 10 landings refused |
The demand figure diff is run by hand by the orchestrator, not by finish, though CLAUDE.md says "the landing runs it".
Over 2 minutes, and how each gets quicker:
- **Full suite**: A and E for its length, C for the rerun. Keep both runs: the builder's fails one time in seven, and the landing's guards against
  two changes that pass alone and fail together.
- **WASM**: A may help (same profile, not tried). A landing already reuses its own tree's build for the main tree; C lets it reuse the builder's too.
- **edit-work, big save**: section 6.
## 6. edit-work.mjs on the big save, back to about 3 minutes
It did 1,641 billion instructions for T-7735's tree; 1,307 of them are the 12 waypoint steps. The other 69 steps are 333 (2.8 min on a quiet
machine). Each place runs the same search twice, once for the hover and once for the click: 95 and 99, 380 and 447, 118 and 121.
1. On the big save, count the click only (it contains the hover's search). The typical save keeps all 12 steps; they cost it seconds.
2. Run the longest line (447) only when the tree changes the route search (`track/net/aims.rs`, `cycle.rs`) or with a `--long` flag.
3. Run the waypoint steps in a second child beside the main steps, and keep master's counts in a file (they don't change for the same build
   and save): two processes at a time, as now. That is 333 billion beside about 230: about 3 min quiet, by arithmetic, not run. What it stops telling: a change in the hover's own code around
the search, on the big save only.
