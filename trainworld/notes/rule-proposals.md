# Rule proposals

Rule changes proposed by agents, reviews and orchestrators (not ones Anita asked for outright, which are made at once). One heading per day; Anita accepts or strikes the day's list in one go, and the orchestrator applies what she accepts and deletes the day. docs/orchestrator.md "Her standing calls".

## 2026-12-08
- ACCEPTED by her ~21:40 ("okay fine"), after first striking it ~21:15; building as T-5886. (maps-96, after T-5833 needed a third run; launch printed RECONSIDER WORKFLOW) `tasks.py launch` refuses a code task whose plan has no passing other-model check (no bare "VERDICT: simplest" line in notes/T-x-check.md), the same test `upnext add` already makes. T-5833's first run launched on a plan that was never checked; both later failures traced to the same unchecked premise (a partly built line's return as a position range). A tooling change of a few lines during the freeze; it closes a gap that cost two runs today.
