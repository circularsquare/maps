# T-8488: the switch to Metro is offered once per old save

**Call made mid-build, 12-30 17:28 (orchestrator, to t8488):** T-8482 (tree t8482) also changes ToolNotes.tsx and lands before you. Go on as you are, keep your change in that file to the one branch, and expect one rebase after it lands; the landing agent does it if you have reported by then.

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
