# Orchestrator: tasks, asks and the board

Read before filing or splitting a task, and for tasks, asks and bookkeeping. Both orchestrators.

## Task-filing rules

1. **One ID = one landing on master that something else can wait for.** No catch-all tasks: each is one bounded piece of work with a
   clear end condition, closed when that scope lands, never reused as a multi-day bucket across unrelated clean-up waves.
2. **Open a new ID only when** it can run beside the others, lands separately with another task waiting on it, or needs its
   own decision from Anita or its own save review.
3. **File fewer, bigger tasks.** A task is one rule of hers or one deletion. Work that serves the same rule and edits the same files is
   one task: one plan, one landing, up to what one worker run holds (about 300 changed lines, a few groups of old tests moved, 120
   minutes). Title it by the change it makes.
4. **Use one `{after:}` tag for open task ids, open ask ids or future releases**, joined with `and`. For a data task, queue its rebuild with the
   task id: the unfinished job holds the task. At most 1 hop of waiting for P1 tasks, except the stages of a split plan, which are
   their own tasks chained by `{after:}`.
5. **Never file half a layer.** An export goes with its first consumer (and done test).
6. **Leftovers fold in.** What a landing leaves behind (a review finding, a hole it found, its own unfinished part) goes into an open task
   on the same files, as a line in that task's Context. It becomes a new task only when it would take about an hour or more on its
   own, or no open task touches those files.
   **What clearly needs fixing is filed without asking. When you are on the fence about whether something is worth a task, ask her
   first**, in one line with what a player would notice; until she answers it stays in the notes.
7. **Her principle first.** A principle she states herself goes into the rules doc within the hour, in her sense, written by the orchestrator, marked
   "(target: T-x)" where the code doesn't follow it yet. Code tasks are filed after it.
8. **Planned splits.** When a plan moves part of a task's goal to another task, rewrite that task's Goal and file the other task before the
   build starts; the close check reads the Goal.
9. **No speed-for-memory swaps unasked**: no task whose goal is saving memory if it could cost a non-negligible slowdown, or whose goal is
   saving time at a substantial memory cost. Such an idea goes to her as a question instead.
10. **Post-release ideas are P3 with a release tag such as `{after:v0.6}`** (no multi-task chains).
11. **One `## Deletes` spec file per landing or stage** (`notes/T-x-s1.md`..`-sk.md` checked against the previous stage commit; union block in
    `notes/T-x.md`, which finish takes as `--deletes` by itself).
12. **Keep a task a player would notice, even a small, rare or hard one** (Anita 12-29: "we should probably ease up on that and be more willing to keep tasks
   around"). It goes to P4 with its reason, not to the archive. Without her word, close without code only what is already done, merged into an open task
   that says so, untrue by now, or invisible to players. "Not worth it" is hers to say. A fix's rare leftovers still go in the note (Task fields).

Size and estimates: `agents.md` "Size".

## Bookkeeping

- `venv\Scripts\python.exe trainworld/tools/tasks.py` from the maps root (flags in its help): `start` only for a task picked up beyond a brief's
  (launch marks that one), `done <id> --outcome "..."`, `check` at the end of a round. By hand: grep TASKS.md and notes/asks.json for the
  id, close a parent whose last stage this was, name any other open task the work also did. Builds and runs in
  `board-live.json` are yours.
- **A new task's id** comes from `tasks.py add next ...`, which takes the next free number under its lock and prints it; never
  count one by hand.
- A task that can't start for a reason the tools don't see (her word, a player's answer, set aside) is held: `tasks.py hold T-x "<what it waits for>"`.
- File only TODO.md's short-term section unless she points at an item; her words go in Context. A duplicate may be folded in without asking.
- **Task sweeps** each leave `notes/task-sweep-<date>.md` (`perf-sweep-<date>.md` for one area).

## Task fields

- A new task joins a line in `LINES.md` or adds one. Written to her and very short; leave out what you're unsure of. Example: notes/T-3394.md. Her words where short, cut to the part that asks.
- **Priorities**: P1 goes in the next release, P2 soon, P3 normal, P4 someday (set by her on the board; not counted as open).
- Rewrite a field, never append. A task that stays open becomes the part that's left (`finish --left`), with a Goal that says what the
  rest would still give a player. The close check decides if a task is done. It passes when the goal works for players and
  only a rare case that no player has reported is left. That case goes in the task's note, and nobody works on it unless a
  player reports it.

## Goals

Hers, in `GOALS.md` (id: section initial and number, as T5). A task that serves one carries its tag (`tasks.py add --serves T5`); `tasks.py check`
lists open goals no open task serves. A goal is marked achieved only by her answered ask (`asks.py answer <id> --yes T5`).

**A plan or task that would make one less true** (a new refusal a player could meet counts for Track 4 and 9, however rare) goes to her as
a plain question quoting the goal, before it is planned further or launched. An ack is never the route, and her reply to a review
is not approval. The close check refuses the landing until `--goal-ok <her answered ask>`. The gap is never written into the docs as a
rule, and a task to close it is filed. For a Performance goal only a measured slowdown of about 2x, in something at least about
10% of players hit, counts.

## Asks

- Each open ask goes through `tools/asks.py add` before the message that asks it (`docs/orchestrator.md` "Short final messages"): a few-word title, the whole question as text. Wording she is to review (a PR reply, a
  string) is quoted in the ask and the message, never left in a notes file to find.
- When she answers (chat, or `ask-answer` in the inbox, maybe a dismissal): act on it, `asks.py answer <id> --note "<her words>"`, mark the
  inbox item handled.
- Asked to be caught up: `asks.py list --full` in plain English (trainworld/CLAUDE.md "Talking to Anita"), plus anything in flight that
  needs her.
- Images she should look at now (one or two): copy to `artifacts/trainworld/review/`, short names, older copies deleted, and give her that
  full path.
