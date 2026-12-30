# T-8488: the switch to Metro is offered once per old save

**Call made mid-build, 12-30 17:28 (orchestrator, to t8488):** T-8482 (tree t8482) also changes ToolNotes.tsx and lands before you. Go on as you are, keep your change in that file to the one branch, and expect one rebase after it lands; the landing agent does it if you have reported by then.

**Call made mid-build, 12-30 17:46 (orchestrator, to t8488):** Opus's review: C:\Users\anita\projects\maps\artifacts\trainworld\review\t8488-T-8488-final-20261230174352621744-opus.md (FIX 1, 2). Check both in the code, then mend them. 1: queryClock now turns every failed query into null, and other panels then ask again every 10 s (useClockQuery.ts), and quotes.ts, stretchLoad.ts and stopMarkers.ts change too. No other query's failure or retry may change: take the .then(...) out of queryClock, export FAILED_QUERY beside SKIPPED_QUERY and test for it in ToolNotes.tsx, so everyone else gets the same empty list as before. Look through the other readers that compare with SKIPPED_QUERY or by identity, and through copyAnswer, so that none sees a difference. 2: make the worker's starting state typesAsked true (clockState.ts) and take out line 420 with its comment in clock.worker.ts; every opened save writes it from its header (clockSaveOpen.ts:422), check that for every way a save opens; keep clockSaveOpen.ts:462. The tree is rebased onto today's master with your work committed as WIP: don't rebase. Then typecheck, the three app tests, gates, and one short game run: an old save with a candidate still gets the offer once, and a start with no save doesn't. Force one failed query in that run if it is cheap with your probe (not with a code change), else say it wasn't run. No player text. Update notes/T-8488.md.

Anita, 12-30: "we should make sure conversion of train lines to metro is only suggested once on conversion of pre 0.6 save".

**Now (read, not run):** a save without `typesAsked` gets the question. Yes, No and Close all store the flag at once. When the first opening finds
no line to list, `ToolNotes.tsx` returns early and stores nothing, so the next opening asks again, about lines the player has built since.

**Rule:** the first opening in 0.6 that can ask settles it, whether it found lines or not.

## Steps
1. `ToolNotes.tsx`, the branch where both lists are empty: also tell the clock worker the question is settled.
2. That silent case sets `cs.typesAsked` and the save's dirty mark, without the immediate `autosave()` the answered case does: opening an old save and
   doing nothing must not write over the slot sooner than today. Give the existing `typesAsked` message a field for it, no second message.
3. An unanswered question (tab closed with it open) still comes back at the next opening: that is right, leave it.
4. A failed query (null) is not an empty list: it must not settle anything. Check that the two are told apart.
5. By reading, name every way a game can start (new game, sandbox, real network, copy, shared save, import) and whether the flag is set or kept. A game started
   in 0.6 without it is the same fault: set it where new games get theirs. A pre-0.6 file imported again asks again: right.

## Check
Typecheck and gates; one game run on an old save with no candidates: open, let it save, build a line with stops close together as Train, reload, no
question. And an old save with candidates: No, reload, no question. No new text, no changelog (0.6 isn't out).

## Production files
- `trainworld/app/src/ui/ToolNotes.tsx#ToolNotes`
- `trainworld/app/src/workers/clockClient.ts#markTypesAsked`
- `trainworld/app/src/workers/clock.worker.ts`
