# T-6681 plan

**Call made mid-build, 12-15 19:05 (orchestrator, answering t6681's question 2; replaces the invariants in the 19:01
call below, which misstated master):** no change to any named-kind behaviour; this task only deletes. resets() and
select() stay exactly as master has them: build and rebuild keep built and gated rows, solve skips the claim check,
intact parked packs are kept, build resets shipped rows as before. Old tests are rewritten to assert what the named kinds
do on master; cases that only covered a deleted mode are deleted. (The text recorded under 19:03 below is the
worker_allowlist.py instruction, sent at the same moment; it was not the answer to question 2.) The rest of 19:01 holds:
country overlap including shipped rows is fine.

**Call made mid-build, 12-15 19:03 (orchestrator, answering t6681's question 2):** Orchestrator: leave trainworld/tools/worker_allowlist.py out of your change (put it back as master has it). Another tree is changing that file. The chain.py entry in REFUSED_SCRIPTS stays for now; refusing a script that no longer exists is harmless, and I'll remove it after both land. Name it in your report. Question: "The pre-edit named resets() explicitly preserves built and gated for both rebuild and build, and select() for solve skips the claim check. Your answer asks for rebuild to reset built and gated unless rebuilt_for the task, and solve to refuse claimed. I would implement your answer, keep intact parked packs for all tasks, and keep build reset of shipped as before. Confirm these changes to current named behavior?"

**Call made mid-build, 12-15 19:01 (orchestrator, answering t6681's question 1):** Orchestrator: OK, where the assertion only exercised a deleted mode or flag (the old run's forced reset, join's retry tuples and its second solve case, the port check outside the gate). Keep these invariants asserted through the new kinds, by setup: rebuild T-x on a named built, gated or shipped row resets it unless it is already rebuilt_for T-x; build reuses a row that is already built; a row claimed by a live batch is refused by every kind; a parked row keeps its pack. Country overlap including shipped rows is fine, since rebuild takes shipped rows. In your report list each changed expectation, old to new, and which deleted mode it covered. Question: "For obsolete-only assertions I propose replacing forced reset of built/gated or intact parked rows with named reuse, accepting gated and refusing claimed rows, testing solve success as bool instead of legacy retry tuples and deleting the second solve case, testing busy port at gate only, and checking country overlap includes shipped rows. Keep all remaining assertions by setup. OK, or keep any legacy expectation?"

