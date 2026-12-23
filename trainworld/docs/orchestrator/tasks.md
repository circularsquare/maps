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
4. **Use one `{after:}` tag for open task ids, open ask ids or future releases.** Join items with `and`.
   A task dependency lands on master by itself. For a data task, queue its rebuild with the task id.
   The unfinished job holds the task automatically. Max 1 hop of waiting for P1 tasks; a longer chain is one task with
   stages. Exception: the stages of a split plan are their own tasks chained by `{after:}`, since tries are counted per task and each
   stage is one landing.
5. **Never file half a layer.** An export goes with its first consumer (and done test).
6. **Leftovers fold in.** What a landing leaves behind (a review finding, a hole it found, its own unfinished part) goes into an open task
   on the same files, as a line in that task's Context. It becomes a new task only when it would take about an hour or more on its
   own, or no open task touches those files.
   **What clearly needs fixing is filed without asking. When you are on the fence about whether something is worth a task, ask her first**
   (her 12-22), in one line with what a player would notice; until she answers it stays in the notes.
7. **Her principle first.** A principle she states goes into the rules doc within the hour, written by the orchestrator, marked
   "(target: T-x)" where the code doesn't follow it yet. Code tasks are filed after it.
8. **Planned splits.** When a plan moves part of a task's goal to another task, rewrite that task's Goal and file the other task before the
   build starts; the close check reads the Goal.
9. **No speed-for-memory swaps unasked**: no task whose goal is saving memory if it could cost a non-negligible slowdown, or whose goal is
   saving time at a substantial memory cost. Such an idea goes to her as a question instead.
10. **Post-release ideas are P3 with a release tag such as `{after:v0.6}`** (no multi-task chains).
11. **One `## Deletes` spec file per landing or stage** (`notes/T-x-s1.md`..`-sk.md` checked against the previous stage commit; union block in
    `notes/T-x.md`, which finish takes as `--deletes` by itself).

Size and estimates: `agents.md` "Size".

## Bookkeeping

- `venv\Scripts\python.exe trainworld/tools/tasks.py` from the maps root, `check` at the end of a round. By hand: trainworld/CLAUDE.md
  "Done", plus grepping notes/asks.json for the id. Builds and runs in `board-live.json` are yours.
- A task stays held while its tree exists: an idle line naming a task whose run ended long ago points at a leftover tree.
- File only TODO.md's short-term section unless she points at an item; her words go in Context. A task duplicating another may be folded
  in without asking.
- **Task sweeps** each leave `notes/task-sweep-<date>.md` (`perf-sweep-<date>.md` for one area).

## Asks

- Each open ask goes through `tools/asks.py add` before the message that asks it (`docs/orchestrator.md` "Short final messages"): a few-word title, the whole question as text. Wording she is to review (a PR reply, a
  string) is quoted in the ask and the message, never left in a notes file to find.
- When she answers (chat, or `ask-answer` in the inbox, maybe a dismissal): act on it, `asks.py answer <id> --note "<her words>"`, mark the
  inbox item handled.
- Asked to be caught up: `asks.py list --full` in plain English (trainworld/CLAUDE.md "Asks and summaries"), plus anything in flight that
  needs her.
- Images she should look at now (one or two): copy to `artifacts/trainworld/review/`, short names, older copies deleted, and give her that
  full path.
