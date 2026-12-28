# T-7600: where domestic long trips and holiday places stand (2026-12-28, 10:15)

For a session that starts fresh after Anita's login switch. It replaces the hand-over of 12-24 (in git: `git log -- trainworld/notes/T-7600-handover.md`); most of what that one listed as open has been built. You need no chat history.

**Nothing is open with Anita from this session, and nothing of it is running or uncommitted.** The planning work is finished; a new planning session is needed only if one of the later items below is taken up.

## Done, all on master, out with 0.6

- **Domestic long trips** (T-7600): the new rule everywhere, no number set per country. Code b9808a32b, rows 1996bff4d (12-27). Anita accepted the city pairs on 12-26.
- **Holiday places** (T-6846): from hotel rooms above the country's usual, plus a hand list at 70% strength, domestic and abroad (her words: "ok. maybe lets try 70% list for both domestic and international?", "yeah, seems fine").
- **Holidays as their own purpose, in yellow** (T-7842).
- **Holiday visitors arrive at the hotels inside a zone** (T-7840): notes/T-7840.md says where it is in the code and how it differs from the plan.
- **The 1.2 for domestic long trips** (T-8086): the code is on master (804cc96eb), with `domestic_multiplier` in `pipeline/longhaul.json` still at 1.

## Waiting on others

- **World data sets that multiplier to 1.2 in its run the night of 12-28**: steps in `notes/handoff-world.md`, "Tonight", point 8. Why it can't be applied twice to trips abroad, and what must stay equal in the rows: `T-7600-plan.md`, "The last step".
  Afterwards New modes should hear that domestic long trips rose by a fifth (trainworld orchestrator 15 said it would tell them).

## Known and left as it is

- **Far trips too low** (T-6712, P4, after 0.6): New York - Miami and the like get about half their real trips, and 300-500 km gets too many. Cause, what was tried and the best trial: `T-7600-bands.md`.
  Anita, 12-27: "yeah maybe later. its a known issue i guess. but it seems not that extremely off." No figure in that note has the 1.2 in it.
- **Nearby trips between islands ignore the sea** (T-7965, P3, after 0.6): Honolulu - Hawaii County about 4 times real. End of `T-7600-list.md`.
- **After a change to how often a line runs, long trips keep their old riders** until the quiet full calculation, 2 minutes after the last edit and only while the game runs (or "Recalculate trips while paused" is on). On purpose, for speed.
  Asked and answered 11-27: "no, if its correct after the full refresh, its fine" (T-4569, `DECISIONS.md`, `T-4564.md`). It came up again on 12-28 from T-8122: Tokyo - Osaka from every 30 to every 10 minutes kept 67,006 riders, a fresh game gives 73,456. No task.
- **Fitting the two levels again** is still a scratch script, not a pipeline tool: `artifacts/trainworld/scratch/t7600/s3/final/refit.py` and `refit2.py`. On the switch's rows it moved them by -1.7% and +0.6%, so they were left (`T-7600-joint.md`, step 5). Run it again only after a big change to zones or people.

## Which file to read for what

| Question | File in trainworld/notes/ |
|---|---|
| The model on one page, and what the words mean | `T-7600-model.md` |
| The build plan, and the 1.2 | `T-7600-plan.md` |
| Holiday places: rule, strength, figures | `T-7600-holidays.md`; the hand list `T-7600-list.md` |
| City pairs against real | `T-7600-pairs.md` |
| Trips by distance against real | `T-7600-bands.md` |
| Income by region | `T-7600-income.md` |
| What Anita decided, in her words | the table at the top of `T-7600.md` (later rows win) |
| The order the switch was done in (history) | `T-7600-joint.md`, `switch-landing.md` |

`T-7600-state.md` and the `-check`, `-draws`, `-h3a` and `-h3b` files are records only. What is true now is in `docs/regional.md`.

## Rules for this work

- The planning session builds nothing. It edits and commits only `T-7600*.md` by explicit path and never pushes; scripts and outputs go in `artifacts/trainworld/scratch/t7600/` (2.1 GB, the evidence behind the notes).
- **The 1.2 comes after everything.** It is never an input to a fit, a plan or a comparison with real figures (hers, 12-24 and 12-27).
- With her: say "domestic", never "at home"; few plain words; a small table or one place she knows before a rule. "Ok" to a question isn't agreement to a plan. Don't suggest a fresh session for length.
- Web requests never carry her name, email or the project's name. A data file is downloaded only on her OK.
