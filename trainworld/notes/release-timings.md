# Release timings: what publishing actually took

Read this before giving Anita a publish estimate (her 12-13: "deploying updates takes longer than your estimates").
Estimate from these rows, not from each step's ideal time; add a row after every publish.

## 0.5.1, the beta merge (12-23, orchestrator 15)

**From her yes (22:22) to live for everyone (22:50): 28 min**: upload 15 min (23,887 files, most of it packing), push
22:39, new build served 22:41, the old page out of the cache 22:50 (it is kept for 10 minutes, so `--verify --page`
fails on "the page carries this version" until then).
- From the first freeze (14:28) to her yes: 8 hours, for two faults found by timing players' saves (T-7589, T-7598), each a
  rebuild, a smoke and a dry upload (about 80 min a round).

## Beta 0.5.0.6 (12-22, orchestrator 16)

**From her yes (14:56) to live (15:20): about 25 min**, with one text change after it (the start-menu line). Read from the logs' times.
The first build was at 01:41, but the final one is from 15:06: a start failure in privacy browsers was fixed at 05:43, and the menu line changed at 14:59.

| Step | Took | Note |
|---|---|---|
| Final build, leak check | 15:00 to 15:09 | after the menu line in every language |
| Dry run, smoke | to 15:16 | side by side |
| Deploy, verify | 15:17 to 15:20 | one false failure in `--verify` (T-7475) |
| Merge back, open-source copy | 15:42 to 15:50 | after her reboot. Master already had every code fix, so the merge took master's side of each code conflict |

## Beta 0.5.0.5 (12-20, orchestrators 18 to 21)

**From the cut (about 20:00) to live (21:27): about 1 h 30**, with her yes at about 20:45. The bench rerun and its diagnosis ran inside that time.

| Step | Took | Note |
|---|---|---|
| Held saves, full Rust tests | done by 20:04 | started at the cut, side by side |
| Release reviews (three areas), changelog passes | done by 20:38 | |
| Two reach tool fixes from the review, with their own review | about 20 min | on the release branch (T-7303) |
| Translations, 15 languages | about 15 min | T-7304, committed 20:59 |
| Bench on three saves, then 0.5.0.4 again | 20:39 to 21:10 | it read slower than another day's record; the old build rerun the same night read the same (T-7306) |
| freeze.py build, deploy dry run | done by 21:04 | |
| deploy.py pack and upload | about 20 min, done 21:24 | new data prefix 2026-12-20 |
| Website push, Pages | 21:25 to 21:27 | |
| Merge back, open-source sync | 10 min | next.json was the only conflict: keep master's trimmed copy |

## Beta 0.5.0.4 (12-19, orchestrator 8)

**From her deploy yes (about 09:05) to live (about 09:40): about 35 min**, with the changelog and translations after the yes.

| Step | Took | Note |
|---|---|---|
| Changelog onto the release branch (master's copy, next-release items hidden, publish) | 5 min | `changelog.py batch` won't hide an item she edited: hide those one by one with the tree's `changelog.py hide` |
| Translations, 61 keys x 15 languages (Neon) | 10 min | |
| freeze.py build | 1 min | 66 s with absolute paths; make the --out folder first (PowerShell's redirect fails on a missing folder) |
| deploy.py pack and upload (4 cores) | 15 min | new data prefix 2026-12-19 |
| Website push, Pages, --verify --page | 5 min | entry script check fails on its own parsing a third time; checked by hand with curl |
| Merge back | 5 min | the branch's next.json rename conflicts with master's next.json: keep the branch's v0.5.0.4.json, restore master's trimmed next.json |

## Beta 0.5.0.3 (12-15, orchestrator 8)

**From her yes (about 08:55) to live (about 09:30): about 35 min**, with translations after the yes and two failed builds.

| Step | Took | Note |
|---|---|---|
| Changelog onto the release branch (master's reviewed wording copied over, line, publish) | 5 min | the board's reviews live on master; the branch had the raw wording |
| Translations, 19 keys x 15 languages (Neon) | 15 min | two permission refusals answered mid-run; fixed for next time by T-6635 |
| freeze.py build | 2 failed + diagnosis 5 min + 2 min | relative --tree/--out paths break it silently (T-6637); use absolute paths |
| deploy.py, website half only | 1 min | same freeze as 0.5.0.2: `--data-prefix 2026-12-14 --skip-data` reuses its R2 packs, no upload |
| Website push, Pages, --verify --page | 4 min | the entry script check fails on its own parsing again; checked by hand |

## Beta 0.5.0.2 (12-14, orchestrators 13 and 14)

**From her yes (about 14:33) to live (15:00): about 27 min, with nothing to change after the yes.** I had said 45.

| Step | Took | Note |
|---|---|---|
| freeze.py build | 2 min | |
| Dry run, and the fixed smoke test | 6 min | 13 of 13 |
| Waiting for cores | 2 min | a landing and a worker held them |
| deploy.py pack and upload (3 cores) | 14 min | |
| Website push, Pages, --verify --page | 3 min | --verify's entry script line fails on its own parsing; checked by hand |

## Beta 0.5.0.1 (12-12 evening to 12-13, orchestrator 19)

Her "good to go" on 8800 ~19:45 -> release prep -> her text OK and yes ~22:55 -> live on the beta page ~00:38.
**From her yes to live: about 1 h 45 min. I had said 01:00-01:30 at 23:58, and "about an hour" was what she expected.**

| Step | Took | Ideal (what I'd have guessed) | Why longer |
|---|---|---|---|
| Release prep before her yes (saves review, changelog split, 8800 rebuild, smoke, 3-save perf_bench, Osaka check) | 19:48-22:05, 2 h 15 | ~1 h | A release blocker found by the Osaka check (T-6336 stall): diagnosis 25 min, revert, WASM + 8800 rebuild, recheck |
| Her text changes (one string, both changelog entries published, beta flags) via an Astra worker | 22:58-23:10, ~15 min incl. landing | 5 min | Orchestrators can't edit game text; the publish step tried to delete a file the worker can't touch, one resume |
| Translations of the new keys, 15 languages (Neon) | 23:13-23:55, ~40 min incl. landing | 20 min | 239 changelog keys plus interface keys |
| 8800 rebuild at the release commit | ~15 min, then a second one | 0 | The kept freeze no longer matched master (world data shipped Ecuador at 23:02); rebuild on the new freeze. Fixed for next time by release branches (DECISIONS 12-13) |
| Smoke | skipped (her call; it had passed twice on the same code) | 6 min | |
| freeze.py build | 2 min | 15-25 min | faster than the old guess |
| deploy.py dry run | 1 min | 5 min | |
| deploy.py upload (pack + R2, 4 cores) | ~15 min (00:13-00:28) | 10-30 min | |
| Website push, Pages, --verify --page | ~6 min | 10 min | |

Rules of thumb from this one:
- From her yes to live, with text changes to make after the yes: **about 2 hours**. With no changes after the yes: about 45 min (build, dry run, upload, push, verify).
- Every text change after her yes costs a worker run and a landing, 15-40 min each; ask for the text OK early, before the benchmarks, so it overlaps.
- Translations take ~40 min when a whole changelog is new; start them as soon as the changelog wording is OK'd.

**Hotfix 0.5.1.1 (12-24):** her yes 12:55, live 13:20: about 25 min (upload 10, website push and Pages 2, then about 6 for Cloudflare's old copy of the page to run out, 10-minute cache). The final build and its checks were done before the ask, and all texts were OK'd before it.

**0.5.2 (12-26):** branch cut 13:00, final build 14:03, rebuilt for the privacy page's date 15:11, upload 15:11 to 15:23, website push 15:24, live 15:35.

**Hotfix 0.5.2.1 (12-27):** her yes 17:31, live and verified 17:36: 5 min, since no data went up (`--skip-data --data-prefix v0.5.2`); push 17:33, Pages 2 min 20 s. The final build and its checks were done before the ask. Branch to final build: 14:35 to 16:45.

**0.6 (01-01):** branch cut 12:35, build 12:56 to 13:11 (the converter compiled from scratch on a full computer), smoke 5 min, her yes 13:06, server 13:07, upload 13:16 to 13:31 (packing 10, sending 4), page rebuilt and smoked again beside it because Friends was held back (13:20 to 13:29, no time lost), website push 13:32, live and verified 13:35: 29 min after the yes. The page was rewritten with `--skip-data` after putting the website's `trainsworld/` back to its last commit, so the files of the version before it stayed.
