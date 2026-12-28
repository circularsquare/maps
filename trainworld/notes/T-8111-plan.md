# T-8111: a build waiting for its folder holds no cores

**Call made mid-build, 12-28 03:51 (orchestrator, to t8111):** Review: PASS, no blocking findings. One sentence to correct in agent_cargo.py's docstring, lines 41-42: check 'claims no cores and so never waits for them' becomes 'claims no cores, but can wait for a build that has its folder'. Nothing else; run ruff and the unit tests once, report in three lines, Fate: done. It lands only after world data's night run, on my word.

Found 12-28 01:22: T-7795's `test write_track_specs` (00:48) waited 35 minutes for its own tree's build folder, which its own
`figures --next --player big --rounds 3` (00:40) had, and held 2 of 14 cores. It looked stuck: the waiting line names nobody.

Decided (for the brief; one Helium task; T-7795 changes 14 lines of agent_cargo.py too, so rebase over it):
- `main()`: take the build folder first, then claim cores, for every command that does both, landing builds too. `wait_s` keeps
  meaning the whole wait before the build.
- No deadlock: check that no run that already holds cores starts a second agent_cargo run inside.
- The waiting line says which of the two it is (this tree's folder, or every folder), and names the command and pid that has this
  tree's folder, from a small file written beside the lock. Reading it never blocks or fails the wait.
- One test for the order in test_agent_cargo.py. Trees run their own copies of the file, so nothing may need all copies to be new.

From the check (notes/T-8111-check.md, passes with these):
- The order is in `_execute()`, not `main()`. `asked` is taken before `build_folder()`, so `wait_s` covers both waits; `log_run`'s docstring says so.
- The holder's file is believed only while its pid lives (`_pid_alive(pid, mtime)`), and is cleared at a clean end: a killed run or an old copy of the script leaves it behind.
- Four tests in test_agent_cargo.py assert the old order and change with it (named in the check). `_take_folder` still gives None when the folder is busy.
- Old and new copies side by side can hold each other up in the world pool until its 30 minutes run out. So it lands after world data's night (12-29 morning), never before.
- Verified with `venv/Scripts/python.exe -m unittest trainworld/tools/test_agent_cargo.py` and ruff on both files.

## Production files

- `trainworld/tools/agent_cargo.py`
- `trainworld/tools/test_agent_cargo.py`
