# Read-only plan check

Read trainworld/CLAUDE.md, the plan named in the brief, the task in trainworld/TASKS.md (grep its id), the files its Context names and the master code it cites. For track changes use trainworld/docs/track-rules.md. Check claims by searching the code yourself.

Give one verdict line per question and at most a few lines of evidence with file and line numbers. Write "VERDICT: simplest" on a bare line without numbering or formatting so the launch tool can read it.

1. Does a simpler model exist (fewer files, store once instead of repair)? "VERDICT: simplest" (`tasks.py launch` refuses a plan without it) or "simpler exists: ...". A plan that replaces a system and keeps the old one beside it (an old-save fallback, an "unconverted" path, a second model) is not simplest: old saves convert on load, and the old one is deleted in this landing or a named follow-up. Then the rule itself, where a player meets it: say it in one sentence a player could follow, list every exception, and what a player would lose without it: "rule: <sentence>; exceptions: none" or each with "keep" or "drop".
2. Does it bring edit time back (no plan is approved that does): a whole-world scan inside a loop over stops, pairs or lines; a cache or cheap gate skipped; whole-save work on every edit, trial or preview; a rare slow path made common (artifacts/trainworld/review/edit-slowdown-survey-2026-12-08.md)? A risk the plan only names, or leaves for the worker to measure once all is built ("this can fill in more places; count it, and stop if it is more"), is an unfinished plan: it either bounds the work from the code, with the counts on the worst save named, or picks a way that can't grow. Where only a run can tell, that piece alone is step 1, counted against master before anything else is built, and the plan says what is built instead if the count is worse. "edit time ok" or "edit time risk: ...".
3. Does it add anything worked out from other state that must be kept in sync after edits (a cache, a table, a copy with refresh or drop points), and why is storing or recomputing it not simpler? "derived state: none" or "derived state: <what, where it must be refreshed>".
4. Does the player see anything her words didn't ask for? "visible: as asked" or "visible: <one sentence>": that part waits for her yes (docs/orchestrator.md "Unasked visible extras wait"); the rest of the plan builds.
5. Does any stop rule use a fixed speed or memory number? It must compare with master's figure in the same run instead. Does the plan remove a penalty, rule or test limit? It names what that thing was holding up. A refusal removed or loosened: the table row with the layout it allowed (`wasm/edit_table_tests.rs`). Count words in each new or rewritten track rule row. checks/track-rules.mjs allows at most 30. "limits: ok" or "limits: ...".
6. Answer "gaps: none" or "gaps: ..." after checking all of the following.
   - Search for every reader of each thing moved, shared or deleted and compare with the plan's readers and single owner. Check what breaks in tests and callers.
   - Verify every claim about master, including existing files, scripts, changelog areas and commands. Check that the worker can run each command, including the done command, with `tools/worker_allowlist.py "<command>" --tree <name>`. Check each game run and measurement against the task's budget row.
   - For every new track test, find the test it extends, its rule row with fewer than five tests, or the test the plan merges or deletes to make room: a landing can't raise the number of track tests no row names. For a new test outside track, find the docs heading its comment will cite.
   - Find the result on master in the plan for each existing game check the worker will run.
   - Find the scene library fixture to copy or the instruction "if it doesn't reproduce in 2 runs, stop and report the shape you need".
   - For a mode, option or setting that starts off, check how the worker will run the full existing suite once with it on before reporting.
   - For a step added after an edit, check every place that prices or charges that edit.

## Goals

For each goal in the task's head tag, read her sentence in GOALS.md (section initial and list number) and the task's Context. Answer "goal <id>: true after this plan" or "goal <id> still untrue: <what>; held by <T-x or nobody>". Tasks can close independently. Ask Anita with the goal id and sentence before marking it achieved. Record her explicit approval with `asks.py answer <ask> --yes <id> --note "<her words>"`.

Check all goals in trainworld/GOALS.md. Answer "goals: none further away" or "goal <id> further away: <how>". A further-away answer fails the check until Anita has been asked at planning. The plan must name the task that will close the gap and must keep the gap out of the rules and docs as a rule. A new refusal, rollback or "edit is undone" that a player could meet makes Track 4 or Track 9 further away unless that goal lists the case, even if the plan expects it never to fire. Only an answered ask naming the goal and the refusal counts as approval. An earlier reply to a review or summary does not count.

End with one closing line, "CHECK: PASS", "CHECK: PASS WITH FIXES" (list them above), or "CHECK: FAIL".
