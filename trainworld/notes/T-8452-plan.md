# T-8452 plan: a cloud builder's full test run counts at the landing

**Now.** `tools/master_tests.py` keeps one record, sim/ hash to what failed. Two sources write a pass: `agent_cargo.py test --full`
here and GitHub's workflow. A cloud builder ran the full suite on the exact commit (12-30, 1,824 passed), and `finish` ran it here
again: 20 minutes on 2 cores, at a time when 14 of 14 were taken.

**Rule.** A full run by a cloud builder on a pushed commit counts for a landing and for an 8800 build. It doesn't count for a release:
`deploy.py` still wants a run here or on GitHub, since the cloud's pass is what a session told us, not something we can look up.

## Steps
1. `master_tests.py cloud <commit> --passed <n> --without-demand <n> --failed 0 --rust <version> --session <id>`, for the orchestrator only
   (`twpaths.worker_run()` refuses, as in `record`). It refuses unless: the commit is on a `claude/` branch of origin (after a fetch),
   its workflow file and sim/ toolchain file, if there is one, are master's, `--failed` is 0, the Rust version is the workflow's, and
   both counts are at least the last pass's minus 30 (a run of a few tests can't pass for a full one). It takes the sim/ hash from the
   commit itself.
2. The record: a pass stays `[]`. A cloud pass goes in its own part of the same file (`cloud`: hash to commit, counts, session, time),
   read by the same `_results`. A later run here or on GitHub writes `[]` as today and wins; a failure here on that sim/ wins too.
3. `passed(sim)` and `status()` count both. `refusal(commit, tree, release=False)`: `deploy.py` passes `release=True`, which leaves
   the cloud part out and says so in its message.
4. One line in `docs/orchestrator/landing.md` beside GitHub's run, one in `notes/cloud-builders.md` (the cloud runs the workflow's
   Rust version and gives these figures in its closing message), and the entry in `docs/code-map.md`.

**Tests** (extend `tools/test_master_tests.py`): a pass from the cloud is green for a landing and refused for a release; each refusal of
step 1; a failure here beats the cloud's pass. No game, no cores.

## Production files
- `trainworld/tools/master_tests.py`
- `trainworld/tools/test_master_tests.py`
- `trainworld/tools/deploy.py`
- `trainworld/docs/orchestrator/landing.md`
- `trainworld/notes/cloud-builders.md`
- `trainworld/docs/code-map.md`
