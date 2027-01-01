# T-8303: one-way platform lines are rebuilt only by edits near them

January 1. **Counted first, as asked. Recommendation: close it, no code.** Neither player's save has many such lines, and the rebuild costs nearly nothing.

**The claim, from the code: true.** `back_watch` (`sim/src/track/net/paths.rs:600`) lists, on every edit anywhere, each rail line that stops at a platform serving one way
(`line_beside`), as long as the network has any one-way track at all. Those lines are checked and rebuilt even when the edit is far away. `wasm/scope_tests.rs:330` expects this today.

**Counted** on master's track model (sim tree ea968375c), one edit 200 km from every line: new double track laid, undone, laid again
(`artifacts/trainworld/scratch/t8633p/probe.mjs`, `typical.json`, `big.json`; the counts are from the third, when nothing is being read for the first time).

| | typical | big |
|---|---|---|
| lines | 50 | 336 |
| lines the far edit rebuilds | **0** | **3** (ids 97, 102, 103) |
| of those, lines whose rows really changed | 0 | 0 |
| instructions for the whole edit | 11.9 million | 26.4 million |
| time for the whole edit, in the slower counting build | 3 ms | 8 ms |

- That is the edit in the track model alone, with everything it does, not only these three lines. `edit-work` has an ordinary edit near the busiest track, with the page's reads,
  at 23 million (typical) and 280 million (big). So even if the three lines were the whole far edit, they would be under a tenth of an ordinary one on the big save.
- The page doesn't read the three lines again: their rows come out the same and are left out.
- I did not check that all three are in the list because of a one-way platform. If some are there for another reason, the number for this task is lower still.
- `back_watch` itself walks every line on every edit, whatever the platforms are: about 4.6 million instructions on big (with `keeps_back_over`), 2.5 million or more on typical, where it
  also looks through all the track for a one-way piece and seems to find none. This task would not remove that. It is under 2% of an ordinary edit on the big save and about a tenth on the
  typical one, where that is a millisecond or so. I would not file a task for it.

**What a player sees:** nothing. Whole edits take 0.1 to 0.3 s (the 12-27 note), and this is a few ms of it at most.

**The rule, if it were built:** an edit rebuilds a line stopping at a one-way platform only when it touches a piece or station near that stop.
- **Smallest change:** in `back_watch`, test each such line's one-way stops against the edit's pieces and their surroundings.
- **Why not:** what "near" has to cover is the hard part. An edit can add or take away a stand-in stop or a partner track some way off (`way_beside`, `pick_ops`). Missing one leaves a line with
  an old route and no sign of it until it is next edited. That is a quiet, wrong result in exchange for a few ms.

**Old saves:** not touched.

**Reopen when** a save turns up where a far edit rebuilds dozens of lines (an all-tram network on one-way streets would be the kind). The probe above answers it in under a minute per save.

**January 1:** nothing to land.

## Production files

None: no change is proposed.
