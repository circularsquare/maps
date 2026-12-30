**Fault (small)**
1. **A line whose runs don't join keeps the spare** (`sim/src/track/wasm/turns.rs`, about :1214). `lay_used` returns early, dropping nothing, when `round_trip_s` is None. The new call in `lay_lit_turns` runs first in `lay_line` (about :1142), before `lay_input` closes the line. The later `lit_turns` finds nothing missing, so nothing drops the spare.
   - **Who hits it:** a line broken elsewhere, with a platform needing the place past a joint, when a load repairs it (`mend_one` via `try_turns`, about :1095) or a Terminal is turned on (`relay_broken`'s else branch, about :1281). On constructed track the spare is built and stays, since cleanup takes only blueprints. This should be rare.
   - **Fix:** wrap those two whole `lay_line` calls in `lay_used`, as `lay_edit` does, so the spare is judged once the line runs. Recount the load repair, because this also lets it drop its own cycle crossovers.

**Answers**
- **(1) First review:** point 1 is mended: only a platform lacking exactly one way counts, only that direction's crossover, and the 450 m runs from the platform in both laying and the reason. Point 2 is mended for the offer, and for Terminal and load repair on lines that run; the fault above is the rest.
- **(2) Wrong drops:** none found. Only crossovers laid since that call's own mark can go, so built, hand-laid and earlier lines' ones are safe. With several lines at one Terminal, each is finished before the next, which lays what it lacks. If a platform loses a way or the trip grows over 20 s, the first laying goes back.
- **(3) Offer:** count, drawing and price all come from the list left after the drop, and accepting lays that same list. The new test checks all three.
- **(3) Terminal turned on directly:** no mismatch. A constructed station pays the flat upgrade price however many crossovers are laid, a blueprint one is free to edit, and the hover does a dry run of the same code.

I ran nothing, `git show` included: I used the diffs plus nearby code in master and `.tw-trees/stack132`, so "about" lines are worked out from the diff.
VERDICT: FIX 1
