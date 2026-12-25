# Where builders' waiting goes, and what to do about it (2026-12-24)
## Ready to land: 1. agents' Rust builds reuse unchanged code
`sim/Cargo.toml`, `[profile.agent]`, line 131: `codegen-units = 16` becomes the two lines
```
# Above the crate's unit count (about 730), so rustc merges none: merged into 16, every edit reshuffled them and nothing was reused.
codegen-units = 4096
```
and in the T-5738 comment above `lto`, "re-optimises all 16" becomes "re-optimises every unit". Nothing else changes.
- **Measured** (section 3): two real edits rebuild in 47% and 45% of the processor time; the track suite gives the same result test by test and
  costs no more to run; a build's peak memory is no higher; the track test build's disk use is the same (1.40 against 1.44 GB).
- **Not measured, so the builder checks it:** 3 track tests (t7237b, t7313, t7314) that need T-007-real-nyc.save, absent from my copy, so they
  failed alike under both settings; the demand suite, results and time (`test --full` runs it by itself, since Cargo.toml changed);
  the demand WASM; that the game runs on a WASM built this way (I timed the build and never loaded it).
- **The seed must be rebuilt once.** The setting is part of cargo's key, so the first build after it, in the seed and in every living tree, is a
  full one (about 700 CPU seconds for the track tests alone). `warm-seed` starts from a copy of the old seed, so the old setting's files (up to
  8 GB) would travel into every new tree. Empty `.tw-trees/_seed/target` first, then `agent_cargo.py warm-seed`. Living trees that rebase onto it
  keep their old files beside the new ones: delete `sim/target/agent` there first, or let the tree close. 78 GB is free, the guard is 60.
## Ready to build: 2. edit-work.mjs on the big save (the arithmetic is measured, the change is not run)
Of 1,641 billion instructions, 1,307 are the 12 waypoint steps; the other 69 steps are 333. Hover and click run the same search (95 and 99, 380 and
447, 118 and 121). Clicks only, without the longest line: about 565 billion, 3.5 to 4.5 min on a quiet machine. The typical save keeps every step.
- `checks/lib/edit-steps.mjs`, the loop over `busy-waypoint`, `long-waypoint`, `loop-waypoint` (line 423): skip `long-waypoint` when
  `playerSave.longest === false`; pass `playerSave.hovers === false ? null : a => a.via_path(...via)` as `trial`'s hover (it already takes none).
  Say both in the comment above `runCity`.
- `checks/edit-work.mjs`: `compareOn` works out `longest`: true on the typical save, and on the big one when
  `git diff --name-only master -- trainworld/sim/src/track/net/aims.rs trainworld/sim/src/track/net/cycle.rs` in the tree names a file. It passes it
  to both `--child` calls (line 339; line 252 checks the argument count). `runChildMode` puts `hovers: save !== 'big'` and `longest` in `playerSave`.
  The report says when the longest line was left out.
- `docs/code-map.md` line 540: 81 steps on the typical save, 75 on the big one (78 with the longest line). CLAUDE.md's "2-3 minutes" to match.
- What it stops telling: a change in the hover's own code around the search, on the big save only. For less than 3.5 min, run the waypoint steps in a
  second child and keep master's counts in a file.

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
## 3. Trial of the setting (scratch copy, own target folders, 3 claimed cores, below normal, 20:39 to 21:59)
Wall seconds / CPU seconds. The machine was full all evening, so judge by CPU. One run each.
| Step | 16 units, now | 4096 units |
|---|---|---|
| Cold build of the track tests | 1085 / 723 | 626 / 700 |
| Edit 1, c409ef0c9 (2 files, 100 lines) | 392 / 596 | 238 / 278 |
| Edit 2, b43f4e9a3 (9 files, 360 lines) | 301 / 529 | 132 / 239 |
| Track suite, 1,476 tests, run only | 831 / 334 | 267 / 306 |
| Its result | 1,431 pass, 42 ignored, 3 fail for the missing save | the same, test by test |
| Most memory rustc reported | 4.0 GB | 3.8 GB |
| Disk, two sessions kept | 1.44 GB | 1.40 GB |
| Track WASM, cold | 268 / 357 | 442 / 383 |
| Track WASM, edit 2 taken back out | 139 / 274 | 72 / 141 |

After edit 1, 704 of 728 units were reused. The 24 redone are still 35 of 97 MB: three hold the crate's Vec, iterator and drop code (11.5, 5.2 and
4.7 MB) and most edits touch them, so this is near the floor without splitting the crate.
## 4. Fixes, best first
| Fix | Saves | How often a day | What it could break |
|---|---|---|---|
| A. The setting above | about half of an edit's build; on today's 770 min of compiling, 5 to 6 h | about 145 builds, plus full suites | agent builds only: `release` and `wasm` don't inherit it, so the shipped game is unchanged |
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
- **WASM**: A (half the processor time on an edit, section 3). A landing already reuses its own tree's build for the main tree; C lets it reuse the builder's too.
- **edit-work, big save**: change 2 above.
