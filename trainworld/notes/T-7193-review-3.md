I only read the code; nothing was run. Paths are under `.tw-trees/t7193/trainworld/`; `passing.rs` is in `sim/src/track/`.

**Fixes, worst first**
1. **A slower line can move onto the express's platform and stay there** (`passing.rs:276-283`, `:294`, `:309`). `free` only asks whether the fastest stop is automatic, not whether it has a way in.
   - If the express is outside and the local inside, the local goes out first. If the express's search then fails (over 100 m longer, or another of its stops would shift), both stand on the passing track and the inner one is empty.
   - Player sees: after an edit or opening an old save, an express that used to pass the local is stuck behind it. Later edits repeat the same failed search. The old order (fastest in first) couldn't do this. The note's "Left" admits it; no held save shows it.
   - Mend: after the last round, put a slower stop moved in round one back where the fastest still stands outside. That result is stable.
2. **With three or more platforms one way, the result depends on where the express was first placed** (`:301-304`). Only the outer platform and the one beside it are checked.
   - If the express and a line that turns there share the third platform, `taken` is false and the express isn't on `outer`, so nothing moves. Placed on the outer platform, the same express would go to the middle one, clear of them.
   - Player sees: at a six-track station, the express queues behind turning trains with a platform free. The docs (`track-and-service.md:1176`) say it takes the platform beside the passing track.
   - Mend: also move a fastest stop whose own platform a slower line still uses.
3. **A line that calls twice from the same side is judged by its first call** (`:259`, `:280`). A line reversing here partway arrives from the same side on both runs.
   - If the first call is outside and the second inside, the second is never sent out. `:301` does read both calls, so it counts as "can't leave" and the express is sent out to share with the first call.
   - The retry can create this state itself, since one landed target is enough (`:348-350`). `free` has the same gap for a pinned second call of the express.
   - Mend: test all of the line's stops on that side, as `:304` does.
4. **R117 contradicts the code** (`docs/track-rules.md:143`), and that file wins over the others. It still says the fastest never uses the passing track. Add "unless a slower line can't leave the track inside".

**Checked, no fault found**
- **Settling:** I found no back-and-forth swap. Each search reads the network as it was before the sort, and a repeat sees the same blocked lines. The load sort runs once per old save.
- **Order of lines and stations:** no effect within one sort; only starting platforms matter (fix 2).
- **Three speeds, equal lines:** all but the fastest go out. Equally fast lines get the same target, and stay put if every line ties. If the slowest can't leave, the middle line and the express share the passing track, as at Medina, which the note accepts.
- **Ending lines, one way track, exact lines, circles:** no fault beyond fix 3. With no second platform that way, a fastest line already outside keeps the slower ones in.
- **Picked platforms, lists, waypoints:** never moved (`:102`, `:323`), and pins and lists are restored (`:345`). A list with both platforms blocks nobody, as the docs say.
- **Losing its way or trains:** a move needs a full route past the same stations within 100 m of the original, over both rounds. Trains are lost only through fixes 1-3.
- **Wiki, code comment:** both match the code; the wiki leaves out the rarer reasons, which is fine.

**Not blocking**
- **Work:** at most four searches per line per edit, but a slower line with no way out now fails two on every edit or preview touching its station. The old code skipped them when the express was held outside. The note gives no edit count since this change, so run `edit-work.mjs` on both saves before landing.
- **Leftovers:** none in the code. In `passloop_tests.rs:421`, `inner_terminal_platforms_must_be_free_to_swap` lost its list scene; what remains nearly repeats `:133-141`. Rename or drop it.

VERDICT: FIX 4
