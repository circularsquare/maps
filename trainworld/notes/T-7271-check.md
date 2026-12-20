I've finished the review. The one-helper age model is the right shape, but as written it would barely shrink `_seed/target`, the biggest store (15.9 GB). Three fixes, all inside the same helper:

VERDICT: simplest
- One age helper run daily from `watch.py` is the model round 1 asked for. The plan drops the keep-2 count, the lock and the `agent-tree.mjs`/`agent_cargo.py` edits. The fixes below are corrections to that helper, not a different model.

edit time ok
- Tooling only, nothing in `sim/` or `app/`. It runs once a day inside `tick`, which `serve.py` runs one at a time with a 1800 s timeout (`serve.py:842`).

derived state: none
- `due["prune"]` is a schedule time, the same pattern as `due["park"]` (`board/watch.py:520`).

visible: as asked

limits: ok
- No fixed speed or memory number, no track rows, no penalty or test removed.

gaps:
1. **Folder mtimes make dead Rust hashes look fresh, so the seed never shrinks.**
   - Plan line 24 counts "any file/dir mtime".
   - Every seed copy creates new folders: robocopy runs without `/DCOPY:T` (`agent_cargo.py:413` and `:1451`), and `_link_seed_files` calls `os.makedirs` (`agent_cargo.py:349`). Each copy also adds files into those folders, which updates their mtime.
   - A dead `trainworld_sim-<hash>` folder copied seed to tree to seed (`keepSeed`, `agent-tree.mjs:238`) or seed to staging (`warm_seed`) therefore looks a few hours old in every generation. Those carried-over hashes are exactly what T-7269 found growing from 2.9 to 15.9 GB.
   - Fix: count file mtimes only. Robocopy keeps file times by default, `copy2` keeps them, and a hard link shares them.
2. **With file times, a hash the seed still needs can age out, because a copy leaves no mark.**
   - The seed is never built in place. Its live hash is only fresh if the build that made it was recent. A tree that builds only WASM keeps the seed's old native-hash files (hard-linked, `agent_cargo.py:328`), and `keepSeed` then makes that tree's target the new seed.
   - After 3 days the seed loses the sim crate's incremental data. That is 2.6 of its 2.9 GB (`agent-tree.mjs:118`). `seedFresh` still says fresh (`agent-tree.mjs:143`), so nothing refreshes it, and every new tree builds cold.
   - This is a flaw in my own round-1 claim: "a hash any build still uses has a fresh mtime" holds for trees, not for the seed.
   - Fix: group `incremental/<name>` across all targets (seed, main `sim/target`, every tree). Every tree gets the same hash name (`agent-tree.mjs:117`). The newest file in any copy decides, and the name is deleted from every target together. This is the same grouping the plan already does for `.db`/`-wal`/`-shm`.
   - Cost to accept and state: after 3 days with no Rust build anywhere, the seed's incremental data goes. The first build after that pays the 1-3 minute re-warm.
3. **Pruning the seed while a copy is reading it.**
   - `seed_target` and `warm_seed` copy from `_seed/target` under a reader marker plus `seed.lock` (`agent_cargo.py:395`, `:1444`). The prune takes neither.
   - A file that vanishes mid-copy counts as a failed copy (`agent_cargo.py:359-360`). The build then prints "building from nothing" even though most of the copy landed.
   - Plausible: robocopy's default retry (`/R:1000000 /W:30`, no `/R` given at `:413`) may stall that tree's first build. Meanwhile the live reader marker makes `keepSeed` give up after 30 s.
   - Fix: prune `_seed/target` only while holding `seed.lock` with no live readers, reusing the `agent_cargo.py` lock and reader helpers. Otherwise skip the seed for that pass.
4. **Dry run.**
   - `main` prints one summary line (plan line 27), so the stop rule's "zero memory/antigravity/junction paths" can't be checked. Dry run should list each path, with skipped ones and the reason.
   - `ROOT` is worked out from the file's own location (`disk.py:19`), so in a tree the dry run looks for `.tw-trees/<tree>/.tw-trees/_seed` and never exercises the Rust half. Default `maps_root` to `twpaths.maps()`.
5. **Tests.** The write guard lets a test process delete inside the temp folder (`twpaths.py:223`). A test that leaves `temp=None` would prune the real `%TEMP%\claude`. Every `test_disk` call must pass `home`, `temp` and `maps_root`.
6. **Readers table.** It is missing `checks/token_usage.py:5-7`, which reads `<config>/projects/<proj>/<session>.jsonl` in `.claude` and `.claude-2`. Losing those rows after 7 days is the same accepted loss; list it.
7. **On the edge.** `due["prune"]` is only saved at the end of `tick` (`watch.py:554`). A prune killed by the 1800 s timeout would re-run every minute. The day-one backlog is cleared by hand, so a normal day's run is small. Fine if that manual run happens first.

goal P1 still untrue: the `{goal:P1}` tag is the priority mistyped as a goal; this plan does not touch edit wait. Held by nobody.
goals: none further away

**Delete checks**
- pre-T5548: none of the plan's paths reach `trainworld/data/`. PASS
- Memory folders under `.claude*/projects`: skipped case-insensitively, a `<proj>` folder is removed only when empty, and `MEMORY/` is tested. PASS
- Folder holding a junction: a full `has_reparse` walk runs before each delete (plan line 18). It matches `T-4088-tools/delete.py:3-13`, which checks a folder's entries before `os.walk` goes into them, and the whole entry is skipped. PASS
- Worktrees: only the contents of `incremental/` folders inside `target/` are deleted. No tree folder, `app/node_modules` or `data` junction is touched, and nothing goes around `agent-tree.mjs`. PASS
- Paused orchestrators (isochrone, trackdepth, transituniversalis) lose transcripts older than 7 days. Their `handoff.md` files keep their state. The plan already says to tell Anita. PASS

Fixes required before build: gaps 1-5. Gap 6 is a table line.

CHECK: PASS WITH FIXES
