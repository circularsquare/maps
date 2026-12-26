# maps — notes for agents

## Where rules live

A project's rules live once, in its own CLAUDE.md or docs. When a rule changes, change it there and delete the
copies (handoff, memory); a memory file links to the project file rather than restating it. Don't write down what
is better looked up in code or a ledger (core caps, ports, file lists).

## AWS

Anita's own account only (CLI profile `anita-own`), for trainworld's timing runs. **Read `trainworld/docs/aws.md`
before any `aws` command**; create and destroy only through `trainworld/tools/aws/bench.py`. A hook
(`trainworld/tools/aws/guard.py`) refuses raw AWS calls that change anything, and anything aimed at the friend's account,
which is retired (2026-11-24).

## Serving maps locally

Anita views every map through one server, `python serve.py` at this root (http://localhost:8800/). It is the way to
serve a map, for her and for your own screenshots; don't start another server for a page she will look at.

    python serve.py list
    python serve.py add <name> <folder with index.html> "a few words"
    python serve.py remove <name>
    python serve.py hide <name>      # still served, off the front page (twnotes, which the board reads); show undoes it

- Register a map when you start real work on one that is not listed; remove one only when she says. Use the
  commands, not a hand edit (they lock the file). No restart needed.
- Pages use relative URLs (`data/x.pmtiles`), since each is served under `/<name>/`.
- Older per-map servers (noritetsu on 8767) still run for existing tooling; add no new ones.

## Sharing CPU cores

`cores.py` at the root is the shared core ledger for every session. The cap is whatever `python cores.py list` says;
it is set with `python cores.py cap <n>`, never written into a doc.

- **A long job** (more than 2 cores) asks first: `python cores.py claim <n> <name> --pid <pid> "what it is"`. It waits
  until the computer has room, then prints how many workers to use. All jobs share the job cores. After its first minute
  a claim holds nothing back. Trainworld's Playwright checks claim for themselves.
- **Release when done**: `python cores.py release <name>`. A claim whose pid died is dropped on the next call. A detached
  job must pass `--pid`. A timing run goes through `trainworld/tools/ops/bench_hold.ps1`, which gets cores to itself.

## Orchestrator sessions

Projects run by an orchestrator (trainworld, isochrone, noritetsu) keep its live state in `<project>/notes/handoff.md`: `/takeover <project>` starts one,
`/handoff` keeps the file current and covers winding down. Hooks (`.claude/hooks/orchestrator.py`) give each session its id, note a long context,
and stop a taken-over session starting new agents (an `in-flight:` description gets through).

## Compact instructions

If a session compacts, keep: task ids, agent names and ids still running, PIDs, log paths and restart commands, what
is uncommitted and whose, and Anita's latest asks in her words. An orchestrator re-reads its `notes/handoff.md`
and its project's `docs/orchestrator.md` after compacting.
