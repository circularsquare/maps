# T-6546: what changed in the orchestrator's rules

For a second agent to check against the old files: `git show ad1f271ac:trainworld/docs/orchestrator.md` ("main" below) and
`git show ad1f271ac:trainworld/docs/orchestrator-ref.md` ("ref", deleted). Quotes, dates and stories went to `notes/rule-history.md`,
last section. Anything not listed here was only shortened or moved.

## Where each part went

| Old | New |
|---|---|
| main: Current settings, Your own context, Choosing what to start, Her standing calls, At takeover start, World data | `docs/orchestrator.md`, same names |
| main: audit before landing, the "Code written" review, Complexity at landing; ref: Landing and commits | `docs/orchestrator/landing.md` |
| main: Plan before launch, Worker permissions; ref: Running agents, both parts | `docs/orchestrator/agents.md` |
| main: Scope and track, all but Up next (stays) and 8800 rebuilds (`publish.md`) | `docs/orchestrator/track.md` |
| main: Two standbys always, Nothing of hers gets lost, Your own cycling (a short pointer stays) | `docs/orchestrator/handover.md` |
| main: Lost accounts; ref: Player reports and requests, Tools | `docs/orchestrator/player-reports.md` |
| ref: Task-filing rules, Bookkeeping, asks and the board | `docs/orchestrator/tasks.md` |
| ref: Traps, Disk | `docs/orchestrator/traps.md` |
| ref: 8800, smoke and release prep; Publishing and servers | `docs/orchestrator/publish.md` |

## Substance changed by Anita (12-14), not by this task

- "No new v0.5 features" and "Until they hold, no new track feature starts" -> "0.5.0.3 includes features, not only fixes: the ones in
  `notes/plan-0.5.0.3.md`, along with the remaining filed bugs". The beta exit conditions are unchanged. `track.md` "Scope".

## Substance changed by this task

- The launch line: "copy `--files` from the plan's production files by hand" -> `brief.py` fills it in, and the same line starts the worker if the
  launch succeeded. `agents.md` "Starting one".

## Merged

- Up next: main's paragraph and ref's bullet -> one bullet. `docs/orchestrator.md` "Trainworld orchestrator only".
- Ack filed, settled from her words, what each filed task is, the model at every start: four calls -> "In the same message as the act".
  `docs/orchestrator.md` "Telling her".
- Demand goes to world data: its own paragraph, now pointing at the hand-over route given just above it. `docs/orchestrator.md` "World data".
- "Keep several tasks running at once" moved from the standing calls to "Choosing what to start".
- "One ID = one landing" and "No catch-all tasks" -> rule 1. `tasks.md`. The twelve filing rules are eleven, in a new order.
- The plan check's question 4b is now 5, and 5 is now 6. Question 2, which `brief.py` reads, keeps its number and wording. `agents.md`.
- How to message or resume a running worker, said in three places -> "While it runs". `agents.md`.
- 8800: "rebuild when she asks, or 6 hours after the last", "once after a round of landings" and "never held behind browser checks" -> one bullet
  holding all three. `publish.md`.

## Dropped

- "Until close_check.py's `reviewers_for` follows this ..., its automatic pick still asks Opus first on Astra work": the code follows it since
  4aeb9b78f (12-14).
- "`--help` has the limits" (Diagnosis before rerun): trainworld/CLAUDE.md bans `--help`.
- "`handoff.py status` lists every unhandled action" (Pending board actions): a fact about the command.

## Contradict each other or look dead (all kept; the orchestrator or Anita decides)

1. `track.md` lane: "a structural track task runs alone" against "up to three structural stages may run together".
2. `publish.md`: "once after a round of landings" against "only when she asks or 6 hours after the last".
3. `landing.md` "push a couple of times a session" against `docs/orchestrator.md` "push once 50 commits are unpushed".
4. `track.md`: the lane's "today" list (T-5490, T-5472, T-5537, T-5501, T-5486) may be out of date.
5. `docs/orchestrator.md`: the tooling freeze ran "until 12-14", which is today; notes/handoff.md already calls it over.
6. `agents.md`: log your advisor calls, though app sessions have no advisor; "her messenger" is a claude2 terminal tab from before the app.
7. `tasks.md`: "post-release ideas are P3 with `{after:0.5}`" predates the 0.5 betas.
8. `landing.md`: the close check is Neon, with Opus when Neon fails; the settings say Opus on Neon builds. They agree only for tasks that had a
   "Code written" review.
