# T-8452 plan: a cloud builder's full test run counts at the landing

**Call made mid-build, 12-30 12:01 (orchestrator, answering t8452's question 1):** Keep the settled model: --release leaves out cloud builders' runs only; a run here or on GitHub counts as today. My wording was too narrow. Question: "The decision says a release needs a run on this computer, but the approved plan and check explicitly accept local or GitHub passes, stored identically as []. Should I keep that settled model with --release excluding cloud only (recommended, preserves existing GitHub behavior), or require local only and change the stored model?"

**Call made mid-build, 12-30 12:17 (orchestrator, to t8452):** Stop before going further, the plan's premise has a hole. Many Rust tests need a player's save and do 'let Some(..) = load_fixture_save(..) else { return }': without the file they count as passed. Cloud builders and GitHub don't have those saves. Today cloud A passed 1,444/1,823 on sim/ 10cb5226b, and the full run here fails on t7118_her_warsaw_joints_heal_on_load. So a cloud pass may only count together with a pass of the save tests here. Find out: how many tests skip that way, whether GitHub's runs have the same hole, and the smallest honest rule, for example one helper all of them load through that prints 'skipped, no save', a filter that runs just those here (how long does that take?), and a cloud run recorded as 'without saves' until that filter has passed on the same sim/. Report that as a question or 'Code written' with what you have; don't finish the old plan.

**Call made mid-build, 12-30 12:22 (orchestrator, to t8452):** Confirmed for your question: GitHub has the same hole. T-8370's full run there passed this morning, and t7118_her_warsaw_joints_heal_on_load fails on it here, because that test needs a file in artifacts/trainworld/saves.

**Now.** `tools/master_tests.py` keeps one record, sim/ hash to what failed. Two sources write a pass: `agent_cargo.py test --full`
here and GitHub's workflow. A cloud builder ran the full suite on the exact commit (12-30, 1,824 passed), and `finish` ran it here
again: 20 minutes on 2 cores, at a time when 14 of 14 were taken.

**Rule.** A full run by a cloud builder on a pushed commit counts for a landing and for an 8800 build. It doesn't count for a release:
`deploy.py` still wants a run here or on GitHub, since the cloud's pass is what a session told us, not something we can look up.

## Steps
1. `master_tests.py cloud <commit> --passed <n> --without-demand <n> --failed 0 --rust <version> --session <id>`, for the orchestrator only
   (in a worker run it stops with a message and exit code 2; `record` stays silent as today). It refuses unless: the commit is on a `claude/` branch of origin (after a fetch),
   its workflow file and sim/ toolchain file, if there is one, are master's, `--failed` is 0, the Rust version is the workflow's, and
   both counts reach a floor kept as two constants beside the command (1,750 with demand, 1,400 without: today's are 1,823 and 1,444;
   a run of a few tests can't pass for a full one). It takes the sim/ hash from the
   commit itself.
2. The record: a pass stays `[]`. A cloud pass goes in its own part of the same file (`cloud`: hash to commit, counts, session, time),
   read by the same `_results`. A later run here or on GitHub writes `[]` as today and wins; a failure here on that sim/ wins too. `record` writes no empty `cloud` key (`chain.test.mjs` compares the whole file).
3. `passed(sim, release=False)` and `status(..., release=False)` count both; `release=True` leaves the cloud part out.
   `refusal(commit, tree, release=False)`: `deploy.py` passes `release=True`, and its message names the command that clears it,
   `agent_cargo.py test --full --release`. That new flag makes the early exit in `agent_cargo.py` ask `passed(sim, release=True)`;
   without it a cloud pass would end the run at once and a release could never get its own. `--force` keeps its meaning.
4. One line in `docs/orchestrator/landing.md` beside GitHub's run, one in `notes/cloud-builders.md` (the cloud runs the workflow's
   Rust version and gives these figures in its closing message), and the entry in `docs/code-map.md`.

**Tests** (extend `tools/test_master_tests.py`): a pass from the cloud is green for a landing and refused for a release; each refusal of
step 1; a failure here beats the cloud's pass; `--full --release` runs on a sim/ that only the cloud passed. No game, no cores.

## Production files
- `trainworld/tools/master_tests.py`
- `trainworld/tools/test_master_tests.py`
- `trainworld/tools/deploy.py`
- `trainworld/tools/agent_cargo.py`
- `trainworld/tools/test_agent_cargo.py`
- `trainworld/docs/orchestrator/landing.md`
- `trainworld/notes/cloud-builders.md`
- `trainworld/docs/code-map.md`
