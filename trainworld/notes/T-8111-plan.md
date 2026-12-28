# T-8111: a build waiting for its folder holds no cores

Found 12-28 01:22: T-7795's `test write_track_specs` (00:48) waited 35 minutes for its own tree's build folder, which its own
`figures --next --player big --rounds 3` (00:40) had, and held 2 of 14 cores. It looked stuck: the waiting line names nobody.

Decided (for the brief; one Helium task, starts once T-7795 has landed, which changes agent_cargo.py):
- `main()`: take the build folder first, then claim cores, for every command that does both, landing builds too. `wait_s` keeps
  meaning the whole wait before the build.
- No deadlock: check that no run that already holds cores starts a second agent_cargo run inside.
- The waiting line says which of the two it is (this tree's folder, or every folder), and names the command and pid that has this
  tree's folder, from a small file written beside the lock. Reading it never blocks or fails the wait.
- One test for the order in test_agent_cargo.py. Trees run their own copies of the file, so nothing may need all copies to be new.

## Production files

- `trainworld/tools/agent_cargo.py`
- `trainworld/tools/test_agent_cargo.py`
