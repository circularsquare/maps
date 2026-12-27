# Plan: 0.5.2.1, a small update before 0.6 (T-7946)

Written 12-26 by reading; nothing was built or run. Anita, 12-26: "we might wanna do anothe rlittle hotfix before 06. for stuff like this "minus" thing, and some
other minor things we've worked on since 0.5.2", then "absolutely no rush ... it can be whenever". It never holds up 0.6 work. Publishing needs her own yes.
Live: 0.5.2, ef1135a2e, freeze 20261225-120044 (kept).

## The way: a release branch from master's ae2a843f6, built on 0.5.2's freeze

ae2a843f6 (T-7750) is the last commit with app or sim changes before T-7694. The base is fixed, so the branch can be cut whenever prep starts and 0.6 can land on master
meanwhile. Anything wanted after it is picked onto the branch.

- **Everything between ef1135a2e and ae2a843f6 can ship**: 13 commits change app or sim code, plus one rows sync. Checked by file list, commit text and task notes; only the rows, train and track tables, drawing code, buttons and save parts were read as diffs, so the release review still reads the rest.
- **No new mode is open to players there.** The only mode code is how monorail track is drawn, and no tool lays monorail. Track prices, speeds and curves are 0.5.2's.
  So T-7694 isn't needed. It hides nothing that shows today; it adds the switch the coming modes sit behind.
- **T-7694 stays out**: a player would see nothing from it, and it changes how the save lists, the account and three workers start. T-7866 comes after it.
- **Old freeze, not 20261226-170549.** The new one has the same 4,944 rows, with one field added (`near_open`) and one gone (`dep`). The game reads neither, no figure differs,
  compared row by row; the 4,944 market files changed too (not opened; the fill only adds fields, T-7797.md). Players gain nothing, and on the old freeze the zones picture, moved.md and riders_check stay as told for 0.5.2.
- **Saves**: 60 save-level files on both sides, saveFile.ts unchanged. 0.5.2 can read a save made in 0.5.2.1.

Why not ef1135a2e with picks: each commit was tried with a dry-run `patch` on copies. Most apply alone; three need another first (T-7941 needs T-7924, T-7922 needs T-7919,
T-7692 needs T-7777). It saves no check, since T-7906 and T-7750 change the sim, so the full Rust run and held saves are owed either way. It would ship a mix nobody has run.
Why not master's tip later: it will hold T-7694, T-7866 and then the trips switch.

## The list

| Task, commit | What the player sees | |
|---|---|---|
| T-7906 4aaff363e | Making one track of a two-track station one way no longer breaks its lines (worked in 0.5.1.1, broken in 0.5.2) | in, the main reason to publish; c002 |
| T-7943 a8fb8f9d6 | The - and + for tracks are small, touching and centered on the arrows | in, her ask |
| T-7922 826f778bd | The station tool always says how many trips are near, or that they are being calculated, also at a city border | in; c004 |
| T-7921 759c9d687 | A new line no longer says it has no route before its trains are worked out | in; c001 |
| T-7919 step 1 48a0e8fca | Bubbles get estimated colors sooner while a save opens (typical save 43 s, was 63) | in; c003 |
| T-7750 ae2a843f6 | Track set to both ways stays so when an automatic crossover beside it goes | in; c005 |
| T-7777 L2 b2f1054fb | Pointing at a stop trains can't reach is quick on very long lines | in; no line, 0.5.2's list had the first half |
| T-7924, T-7941 8f1d2e01f, 77d2e1452 | A busway being drawn has one dashed middle, not two wires; its dashes stay put when zooming and fade when far out | in; no line |
| T-7757, T-7692, T-7813, T-7903 | Nothing (old saves open with less work; two clean-ups; a hook for our checks) | in |
| Rows 5f26574df | Nothing | out, the old freeze's rows go back |
| T-7948 | On a touch screen the small - and + are easy to hit | **wait for it**: without it T-7943 makes them 14 px targets on phones |
| T-7945 | A terrain error shows and city bars run while a save loads | don't wait; pick it if it is on master when prep starts (tags only, no file shared with T-7694) |
| T-7918 | Bubbles for cities beside the view, and Traffic widths, during a load | out: opens more city copies during a load, so it needs its own memory look |
| T-7727 L2 | A waypoint trains can't reach goes in and breaks the line | out: new behavior, a new string in 15 languages, edit counts still owed |
| T-7866 | Buses with far-apart stops get faster | out: moves riders and money on bus lines |
| T-7950, T-7951 | The ramp and crossover fault in Anita's Edinburgh save | out: planned, not built, changes how track is cut |
| T-7694, T-7790 and the rest of the trips switch | 0.6 | out |

No in-game string is new up to ae2a843f6. **c001's quote marks are not broken in the file**: next.json holds correct curly quotes (bytes E2 80 9C and E2 80 9D), committed
and working copy alike, and `changelog.py list` prints them right. The "?" must come from whatever printed it with a character set that lacks them; which command is not known.
Published lines use straight quotes, so reword it: `a new line no longer flashes "No route between these stops" before its trains are worked out`.
One line to add for T-7943, for her OK: `the buttons for adding and removing a track are smaller and centered`.

## Checks, in order (0.5.1.1's list, on the release tree)

1. **Cut** a release tree at ae2a843f6; pick T-7948 (and T-7945 if in). Put the old freeze's game json back: `run_commit.py sync ... --root <tree>/trainworld --freeze 20261225-120044 --force`,
   then the checkout publish.md gives (Release prep, 3). Build the tree's WASM.
2. **At the same time**: the full Rust run in the tree (about 8 min); held saves with `--new <the tree's track WASM>` (about 10 min; expect only Polska line 24, the accepted one);
   the release review of ef1135a2e to the branch, one pass, with release-findings.md; the changelog review, then her edits and OK. Main's WASM will be past T-7694 by then, so don't use it.
3. One fix round. Translate the changelog lines (15 languages), `i18n.mjs --stale`, typecheck, gates, `changelog.py publish --version v0.5.2.1` on the branch.
4. **Final build** on 20261225-120044 (`freeze.py build` converts the real starts: expect 41 starts, 1,832 of 1,838 lines). Save level the same number as 0.5.2's build.
5. On that build: smoke from the release tree (6 to 11 min), then `perf_bench run <dist> --leaks` (65 s), `perf_bench run` on both judging saves for bytes and memory (T-7757 and T-7919 touch
   loading), then `compare v0.5.2 <dist>` on the typical save. The timed compare runs alone; smoke and a translation read can overlap.
6. A short agent try: make one track of a two-track station one way; the same on a save that 0.5.2 broke this way (T-7906 says it mends on load, by reading only); a busway at three zooms;
   the station tool at a city border; a phone-sized page with the - and +.
7. `deploy.py --dry-run --version v0.5.2.1`. Then her yes, upload, website push, `--verify --page`, open-source copy. 0.5.1.1 took 25 min from yes to live.

Not needed: riders_check, moved.md, new zones picture (same freeze), a server deploy (nothing here needs one), the side-by-side first edit on the big save (nothing here should slow
edits; `edit-work.mjs --saves big` against 0.5.2 counts it in 4 min).

## For Anita

- **OK on text**: the six changelog lines and her start-menu line, on the board. The branch gets its own list there, as 0.5.1.1 had, so lines from later landings don't mix in.
- **Try**, on the release build served from 8800 under its own name with `?published=1`: the - and + (on her phone too), a one-way track at a two-track station, opening a big save.
- **One look on a phone at a map with track**: T-7924 and T-7941 change the drawing code all track goes through, and some phones have been picky there (T-7670).

## Merging back

Right after `--verify`, in a tree, as 0.5.2 was (250fc89a4). **Take master's side for every game json file.** The branch put the old rows back, so a plain merge would silently
remove `near_open` from master, and the trips switch (F, border_fit.py) needs it. Check with `git diff master -- trainworld/app/src/game/market-rows.json`: empty. Picked commits keep master's version.
Then hide the shipped lines in master's next.json, take the branch's list off the board, clear release-findings.md, add a row to release-timings.md, and move the "kept" mark only once 0.6's freeze is chosen.
