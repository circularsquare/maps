# T-8743: each release keeps what its error lines need

Planned 2027-01-01 on master 0bdfc21e2. Nothing built, no game run, no code changed.
**[measured]** on files here, **[read]** in code, **[guess]**.

## Found on the way: Manila's error can be read today

The old bundles are not gone: the website's git history has the JS of every published version, betas included. The Manila report
says `at Wb (.../beta/assets/StartLogo-BiU5mLhn.js:701:27399)`. That file is in website commit `7f59b5c`, and the place is
`staged` in `map/rendererStrokes.ts`, its last line but one: `out.set(get(...), (items[q] - g0) * per)` [measured].
So an item of the slot layout gave more values than the slots being written had room for. `staged` is called by `slotted` (a whole
layout or an edit's patch) and by the copies' carry (`rendererStrokes.ts:706`); the report has one frame, so which of them is not known.
**T-8733 should have this before it is built.**

It took reading minified code by eye. The maps make it one command.

## Model

**Invariant: every release build leaves a folder named by its build id, holding its scripts and their maps, and no map is ever in the build itself.**

- The build id is what a failure count (`v`) and a problem report (`version`) already carry, so a line finds its folder with no table.
- Nothing simpler: maps left in the build folder would be published with it (`deploy.py` copies the whole folder), and would go with it after the
  next release but one (`traps.md`). Manila's line was read four releases later. Building again when needed is not exact ("0.6" below).

**Uncaught errors** become one more kind in `crashCount.ts`, as `demandRecovered` is: a signal and one effect.

One landing. T-8733 and T-8732 also add to `crashCount.ts`: see "Beside T-8733".

## Sizes

| | MB a release |
|---|---:|
| Maps as Vite writes them (47 files) [measured on a speed-test build of today] | 40.6 |
| The same without the copy of the source text, which git has | about 10.5 |
| The scripts they belong to | 19.7 |
| **Kept per release** | **about 30** |

**Keep the newest 15 builds: about 450 MB**, 1% of the 44 GB free. There were 13 published builds from 12-11 to 01-01, so 15 is about a month at that pace, longer at a calmer one.

## Changes

1. **`pipeline/freeze.py`**
   - `build`: a release build (not `--check`) passes Vite `--sourcemap hidden`, as `perf_bench.mjs` does. Hidden means no script names its map. Workers get maps too [measured].
   - New `keep_maps(out, commit, store)`, called after Vite and before `frozen.json` is written: for each map in `assets/`, writes it without its source text, and its script, to
     `artifacts/trainworld/release-maps/<build id>/assets/`; removes it from the build; writes `release.json` (commit, freeze, time). Then removes the oldest folders past 15, by build id, only those with a `release.json`.
     `artifacts/` is outside git and outside the open-source copy [read: `export.py` INCLUDE].
2. **`tools/deploy.py#preflight`**: a build with any `.map` file is a problem, so it isn't published. It covers a speed-test build handed to `--dist`, and a build that stopped halfway.
3. **New `tools/error_line.mjs`**: `node trainworld/tools/error_line.mjs <version or build id> "<line>"`.
   - Version: a build id, or a release name through `feedback-inbox/builds.json`; of two builds with one name it takes the newest and says so. No maps: it says which versions have them, and that the script itself is in the website's git history.
   - A line with positions (`File-hash.js:line:column`, as Chrome, Firefox and Safari write them): each becomes file, line, function and that line of source, from `git show <commit>:...`.
     `createSourceMapper` (`bench_gate.mjs`) gives file and line. The function is the innermost named one around the place, found with acorn (already in `app/node_modules`), its name mapped back.
   - A counted line (`in StartLogo Wb < Ib`): the functions of those names in that script, each with file and line. If a name fits several, all are listed.
   - Tried on today's speed-test build: `StartLogo` reads in 0.3 s, positions land on the right lines, 491 of its 531 function names are unique.
4. **`game/crashCount.ts`**
   - New signal `pageFailed` and its effect, kind "page error", so at most one a page load like the others.
   - New `thrownLine(what, err)`: `page error in StartLogo Wb < Ib < index Qn: RangeError: offset is out of bounds`. The first three named functions of our own scripts, the script's name where it changes, without hash, address or position.
     The places come first, since lines are cut at 120 characters. Only the message goes through `failureLine`, which would eat names such as `t$1`.
5. **`game/diagnostics.ts#notePageError`**: sets `pageFailed` for the first error that is ours, by `ownError` (`loading.ts`), so an extension's or "ResizeObserver loop" isn't counted. It gets the event's file name too.
   It is the one place all three sources pass: errors, rejected promises and a panel that fails to draw (`Inspector.tsx`, which is T-8295's unexplained "panel cannot be shown").
   The problem report's own line stays as it is: it has the full position.

## Within the privacy page

`privacy.html` "Failure counts" promises: when the game fails, the version, phone or computer, and one line about the error, with numbers, file paths and anything in quotes taken out.
An uncaught error is a failure of the game, and the line has no number, path or quote: script and function names are ours and say nothing about the player. So no new promise and no change to the page.
No message the game itself throws holds a name a player typed [read: every `throw new Error` with a value in it].
**The exact position would be numbers, so it is not sent.** A count leads to the function; a problem report leads to the line.

## The server

**No change, no deploy.** `POST /trainworld/crash` takes any line to 120 characters (`trainworld_crashes.go`), and twstats lists it. It keeps 300 different lines a day; the rest count as "other".

## Can 0.6 still get its maps?

**Very likely yes; the run decides.** The live build is `mydbk250`. Its tree `.tw-trees/rel06` is still on 4728fa1f8, clean, and its two WASM files are byte for byte the published ones [measured]. Freeze 20261231-152131 is
on disk, and Vite hasn't changed since (one package, acorn, was added today). What differs is the build id, made from the clock, which is inside the scripts and so in their file names.

The orchestrator, once this has landed and the computer has room (workers may not run `freeze.py build`), about 15 minutes, no new disk (packs are links):
1. A small preload file in scratch that answers `vite.config.ts`'s clock question with `mydbk250`'s time, passed by `NODE_OPTIONS`.
2. Master's `freeze.py build 20261231-152131 --tree .tw-trees/rel06 --out <scratch>/again/dist`.
3. Compare every `.js` with `publish/v0.6-page/dist/assets`. **All the same: the maps are 0.6's, keep them. Any different: delete the folder**, and 0.6 is read by eye as above.

**Keep the tree `rel06` until then**: without it the WASM has to be compiled again. This is also the test of step 1 on a real build.

## Beside T-8733

- T-8733 adds `strokesMended`, this adds `pageFailed`: two signals, two effects, no shared line. Whichever lands second merges by hand in a minute.
- An error `setNetwork` catches and mends is counted by T-8733. If the second try throws too, it is uncaught and also counted here, with its functions. That is wanted.
- T-8733 plans to keep the name of the step it is in (`guard`, `widths`, ...) so the count says where it stopped. `thrownLine` says the function instead, with nothing to keep up to date.
  **If this lands first, T-8733 should use it and drop the step names.** T-8733 is P1 and shouldn't wait for it.
- T-8732 changes the "model" line only.

## Readers of what changes (master, 01-01)

| Thing | Readers | Owner |
|---|---|---|
| `notePageError` | diagnostics.ts:25, :26; ui/inspector/Inspector.tsx:53 | diagnostics.ts |
| `ownError` | ui/LoadingScreen.tsx:205; crashCount.test.ts:220-230 | loading.ts |
| `failureLine` | crashCount.ts; workers/crowdRefusal.test.ts:39; crashCount.test.ts | crashCount.ts |
| `startCrashCount` | account.ts:699 | crashCount.ts |
| `createSourceMapper` | diag_report.mjs:49; fps_bench.mjs:412; bench_gate.test.mjs:279, :340 | bench_gate.mjs, not edited |
| `freeze.build` | freeze.py `main`; test_freeze_app.py:88 | freeze.py |

## Tests

- `crashCount.test.ts`: `thrownLine` for a Chrome, a Firefox and a Safari stack; numbers and quotes gone from the message, names with digits kept; through `notePageError`, our error is sent once, a second is not, an extension's is not.
  If `diagnostics.ts` can't be imported in Node, set the signal and test `ownError` beside it. Comment cites docs/architecture.md "App, map and basemap".
- New `tools/error_line.test.mjs`: a small made-up script and map (copy the builder in `bench_gate.test.mjs`): a position, a chain of names, a name that fits two functions, an unknown version.
- `test_freeze_app.py`: `keep_maps` on a made-up build: maps gone from it, folder has both files and no source text, the 16th oldest goes, a folder without `release.json` stays.
- `test_deploy_beta.py`: a build with a map is refused.

**Budget: "App logic" without its game run.** Nothing on the page looks or works differently, and the test goes through the same function the page's listeners call. No benchmarks. No new standing check.

**Done:** `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app src/game/crashCount.test.ts`; `node --test trainworld/tools/error_line.test.mjs`;
`venv/Scripts/python.exe trainworld/pipeline/test_freeze_app.py`; `venv/Scripts/python.exe trainworld/tools/test_deploy_beta.py`; `node trainworld/checks/gates.mjs --change feature`. All allowed for a Claude worker.

## Docs

`docs/code-map.md`: the new tool, and the release line. `docs/architecture.md`: the sentence asking for a separate build with maps becomes "pass `--dist artifacts/trainworld/release-maps/<build id>`" for a release; one sentence on page errors by the failure counts.
`docs/orchestrator/player-reports.md`: one line, an error line in a report goes through `error_line.mjs`.

## Production files

- trainworld/pipeline/freeze.py
- trainworld/pipeline/test_freeze_app.py
- trainworld/tools/deploy.py
- trainworld/tools/test_deploy_beta.py
- trainworld/tools/error_line.mjs (new)
- trainworld/tools/error_line.test.mjs (new)
- trainworld/app/src/game/crashCount.ts#pageFailed#thrownLine#startCrashCount (`pageFailed`, `thrownLine` new)
- trainworld/app/src/game/diagnostics.ts#notePageError
- trainworld/app/src/game/crashCount.test.ts
- trainworld/docs/code-map.md
- trainworld/docs/architecture.md
- trainworld/docs/orchestrator/player-reports.md

`freeze.py` is changed in the trees gap178, regionsmap, shares and round179: a merge in `build` is possible.

## Deletes

No code. The instruction to make a separate build with maps to read a release's slow frames goes from `docs/architecture.md`.

## What the player will see

Nothing. No text, no changelog item.

**Not asked for:** nothing built. Later, only if a count can't be placed by its functions: send the position too, with a sentence added to the privacy page (Anita's yes).

Edit time: untouched. Derived state: none. Track rules: 0 rows added, 0 removed. Goals: none further away.

**Builder and time:** Claude Sonnet (Gemini workers may not run the new command). About 220 added lines, **70-80 minutes**; T-7172, the last change of this kind to the counts, took 30 from launch to landing for 80 lines. Then the 0.6 run, 15.

**Not checked:** how much longer a release build takes with maps.

VERDICT: simplest
