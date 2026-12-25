# Every check we have: drop, speed up, run less, keep (2026-12-24)

Anita, 12-24: "we should also look at all the checks we have and whether we should drop them or make them faster". Nothing was changed.
Every drop is hers to decide. Rust build times, the full Rust suite's own speed and edit-work.mjs belong to T-7775 and
notes/build-waits-2026-12-24.md (not written yet when this was).

**Read**: all landing logs `finish-*.log` from 12-08 to 12-24 20:30 (times from 12-19); reviews and close checks from 12-17; the nightly's
`standing/runs.jsonl` (12-21 to 12-24); `load-invariants/runs.jsonl` (12-05 to 12-24); 291 builders' command logs from 12-20; agent transcripts
of the last 5 days for messages of the source gates; ARCHIVE, notes, release-timings. "No catch" means none in these.
A "day" is a working day: 12-19, 20, 21, 22 and 24 (12-23 was nearly idle). About 39 simulation, 22 app, 4 pipeline and 10 other landings a day.
Minutes a day add up every agent's wait, and several wait at once, so they are not hours of the clock.

## What one change spends on checks (median, minutes)

| | Track change now | after | Interface change now | after |
|---|---|---|---|---|
| In its tree: full Rust suite once (9), or typecheck and a game look (5, the budget table's figure) | 9 | 9 | 5 | 5 |
| Source gates, about 2 runs in the tree and 1-2 at landing | 1.5 | 0.4 | 1 | 0.3 |
| Two quick Helium reads, then the main review | 3 + 7 | 7 | none | none |
| Second look after fixes (about half need one), or an app change's review | 4 | 4 | 4 | 4 |
| Close check | 1 | 1 | 1 | 1 |
| Landing: full Rust suite again, now a compile check | 9.5 | 2.5 | none | none |
| Landing: held saves, typecheck, wiki pages | 1 | 1 | 0.3 | 0.3 |
| **Total** | **36** | **25** | **11** | **10.5** |

Not in the table: the filtered Rust tests while coding (median 5 runs a builder at about 5 minutes, nearly all of it compiling: build-waits),
the figure comparison (typical save about 1 minute after its build, big save never timed), queues for cores. A change to looks only has no code review.

## A. Drop (hers to decide), by minutes saved a day

1. **The "changed outside your launch's files" reminder inside gates.mjs** (T-6087). Tells a builder which files its launch didn't list. Never blocks.
   8 of the gates' 22 s, at about 200 runs a day: **about 25 min/day**. If wrong, a player hits nothing: the review reads the whole diff.
2. **Test paperwork in gates.mjs**: every new test outside track carries a comment naming a doc heading (T-6808); a track rule's row names at most five tests and
   every new track test is in one (T-6768); a doc section stays under 150 lines. They judge how tests and docs are filed, not whether the game works.
   Messages found in 19, 34 + 8 and 8 agents' transcripts in 5 days (upper bounds, quotes included). At a guessed 2 minutes each,
   **up to 25 min/day**. If wrong, a player hits nothing; the test suite grows faster. The cap of five comes from her answer of 12-16
   (a-2026-12-16-51), made to shrink the suite. I would drop the comment and the section length, and keep the row rule.
3. **Dead files**: `nation-people.mjs` (prints a table to paste), `runner_fixes.py`: no doc, tool or check calls them. No time.

## B. Make faster, by minutes saved a day

1. **The two quick Helium reads of finished simulation code** (leftovers; places missed). Median 3 min before the 7 min main review, 108 times in four days.
   Run them beside the main review and send both lists together: **about 80 min/day** of waiting, a small change in close_check.py. The review then no longer judges their findings.
   The trial (notes/T-7323.md) was for 10 changes and is past it: 2 of the first 10 were sent back, inside its limit of 3, then all 5 of the next. They found
   at least one fault the main review had missed (T-7316: deleting a line made other lines' trains jump). So keep them, or drop them for the same 80 min.
2. **gates.mjs**, the rest of it: 22 s on an idle core on two open trees, 17 s median and 53 s at the slow end in landings. A profile shows 21.9 of 22.4 s
   waiting for child processes: doc_lint 7.7 s, and git started again for each gate and file. Read the old versions once and share them, and
   run doc_lint on the changed docs only: about 22 to 6 s with A1. **About 25 min/day** more. Small. My estimate, not built.
3. **The nightly's slowest checks.** The run took 77 minutes on 12-23 and 80 on 12-24. It stops at 90, and its own doc says over 60 means cut the slowest.
   `t2793-figure-dips` (riders or money falling to nothing for a moment after an edit) and `t3734-load-gap` (what is on screen while another game loads) hit
   the 15 minute limit on 12-24 and passed on a second try. Cut each to its shortest case: 15-25 machine minutes a night, my guess. Nobody waits, but the
   next slow night leaves checks unrun.
4. **The smoke** takes 10-11 minutes, not the 3 its doc says (10, 10 and 11 min the last three nights). Two waits are most of it: a new game loading (286 s) and New York's trips
   (471 s), on 3 cores. Only a publish waits for it. Correct the doc; give it more cores before a publish.

## C. Run less often

1. **The full Rust suite at every landing** (1,300-1,400 tests of track, trips, money and saves), after the builder already passed it. 148 real runs in the landings that went through in the 5 days,
   median 9.4 min, **about 380 min/day**. Another 46 landings skipped it because the same code had passed.
   Caught: 3 failing runs beside 65 passing ones on 12-19 and 12-20 (T-7176 with T-7110, T-7165, T-7106), none beside 83 since 12-21; 12 failing since 12-10.
   I didn't check whether those builders had run the whole suite first.
   **Proposal**: when the builder's full run passed and only master moved, the landing does the compile check that grouped landings already use (about 2.3 min), and the suite
   runs on master every 2 hours while Rust code lands, filing a failure as an urgent task. Saves **about 210 min/day of waiting**, costs about 70 machine minutes. Medium.
   If wrong: a broken rule sits on master for up to 2 hours, so on 8800 if it is built then, and new trees start with a failing test. Players are covered: the release runs the suite and all 40
   saves and blocks on either. Held saves and the figure comparison still run at each landing that needs them now.
2. **load-invariants after every 8800 build**: a game file downloaded twice, or trips calculated twice, on load (a slower start). 3-4 a day at about 7 min on 3 cores.
   Failed 8 of 69 runs: 7 in its first three days, for the fault it was built for, and one on 12-19 (12 packs fetched twice in Tokyo). Once a night, after B3 makes room:
   **about 18 machine min/day**, nobody waits. If wrong, a slower load is known the next morning, still before a release.

## D. Keep as is

- **Source gates that match text** (2,000 lines, windows on her screen, shapes, file swaps, navigation, track writes, CSS, `## Deletes`): 8. Milliseconds each. The file
  swap one stopped 4 agents and the track write one up to 5 in 5 days; no real catch found for windows, shapes, navigation or CSS.
- **Held saves** (players' real saves keep their lines and rails after loading): 59 of 194 simulation landings, median 29 s, 3 min at the slow end. It stopped 27 landing attempts on 16
  trees since 12-15 (some were then approved), among them lines 230 m to 2.5 km off their old route (T-7404, T-7462). The most valuable check we have.
- **Reviews**: 154 of 266 since 12-21 asked for fixes. **Close check**: 1.2 min; refused 32 of 434 finished tasks since 12-17, such as a deleted track join (T-7286)
  and a privacy page left out of date (T-7649).
- **Typecheck** 5 s; **ruff** under 1 s; **wiki pages** 8 s; **pipeline tests** 2.2 min, 4 landings a day (11 failures since 12-10, 8 of them one test on seven trees on 12-15).
- **Figure comparison** at simulation landings (no line's riders move without a reason), and `edit-work` on the typical save, as decided tonight.
- **The nightly's other 57 of 60 checks**, 18 of them for our own landing tools (3 min together). In its first nights: two real faults (trains jumping off a line when its first stop is
  removed, T-7536; track drawing by touch stopping after one stretch, T-7528), a few left unclear, and at least six checks that had gone stale.
  It was cut from 163 checks on 12-22, and only one night has run since the repairs. Look again in two weeks.
- **Release checks** (publish.md): suite 8-9 min, 40 saves 14-15 (its doc says 10), smoke 10-11, memory leak run 1, speed and memory runs 2 on typical and over 8 on big, real network
  starts 4, riders in changed countries 30 when it applies. They run a few times a month and are the last stop before players.
- **By itself**: the board watch's 12 looks (each minute, reads files), nightly backup, scratch sweep, session hooks. No time found in logs for the hooks, which start 2-4 small Python
  programs at each agent command. I tried to time one and the AWS guard refused my command because its text held the words "aws guard", so I stopped.
- **Kept to run by hand**: 11 (city, account and landing tool checks; list in docs/code-map.md).

## Checks nobody runs (found on the way)

- **64 app unit test files**: no landing, nightly or release runs them. I ran 42 (289 s on one core): 41 pass and `game/rowDot.test.ts` (the crowding dots) fails on master
  with "location is not defined". They also rotted unseen before 12-14 (T-6582). Nightly, about 7 min as they are, once B3 makes room. Or delete them.
- **42 test files in tools/ and 6 in board/**: only a builder who changes a tool runs them. Not timed.
- **The three account save checks** (`t988-cloud`, `t2614-cloud-fail`, `t3395-saves`) guard saves on players' accounts. They need a local server, and the 12-22 night skipped them.
  Nothing says when they run. Tie them to a server deploy or a change to accounts.
- **`loadfail.mjs`** (a cut-off download at the start tries again; from her North America save): 1 min, nothing runs it. Nightly, or drop.
- **The fortnightly code health review**, next due 12-27, is filed by the orchestrator watchdog, and that Windows task is disabled (last ran 12-20). It won't be filed unless someone runs `recurring.py --file`.

## Order I would do it in

C1, then B1, then gates.mjs (A1 and B2 together), then B3 with the app tests taking the freed time. Total: about 340 minutes a day less waiting, 210 of them from C1.
Timings used here: 1 core, about 7 minutes. The core claim I made for them lapsed at once, so they ran unclaimed.
