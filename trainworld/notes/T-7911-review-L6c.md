All three points of FIX 3 are mended at the cause. The code change touches only those three places, and the rest is the matching notes, two new tests and one reordered test call.

I read the two diffs, plus the main checkout for the code around them. My reviewer rules are read-only, so I ran no `git show` and no tests. I haven't confirmed that the branch matches the diff files or that the tests pass. Line numbers starting `m6.diff` are in `t7911-m6.diff`; the others are the main checkout.

**1. `alone_crossovers` without the distance filter: right** (`m6.diff:2076-2090`)
- **Platform added and taken off:** the function reads the platforms listed now. With one left, `count_ones() > 1` skips the end. With several left, only crossovers on their own routes stay, so the removed platform's crossover goes.
- **Line deleted:** only live lines are asked (`turns.rs:434`), and a line being left out is excluded (`turns.rs:1724`). A deleted line keeps nothing.
- **Automatic crossovers on:** it returns empty at once, so nothing extra is kept.
- **Farther out or at the other end:** these are now kept, because the whole route is read. The lines asked are still those within 2 km of the crossover.
- **Small leftover, no fix needed:** this needs automatic crossovers off.
  - Player's path: delete line B while line A has several platforms at a Terminal. A's quickest route on one of them alone goes over B's unbuilt crossover.
  - The crossover stays, and leaving A's Edit stops builds and charges for it if its track is built.
  - That follows the documented rule, since A would use it on that platform. It could already happen near the end; now it can also happen farther out.

**2. "Broken before the click": right** (`m6.diff:1112-1118`)
- **On click:** the flag is read after `plan_click`, which commits nothing, and before `commit_line`. A failed attempt inside the commit can't change it.
- **On hover:** it runs the same code. Each hover is its own dry run, and the broken flags are put back afterwards (`edits.rs:1606-1612`), so one hovered platform can't affect the next.
- **No trains yet:** the flag comes from `check_line` (`validate.rs:643-654`), which looks at stops, path and platforms, never trains.
- **Planned line:** `path_runs` (`validate.rs:681`) doesn't ask for built track, so a sound planned line counts as running and gets the "no room" message. A line with no route isn't a `Light` edit (`platforms.rs:1525`), so it keeps the general message.
- **Broken and also short of room:** it gets the general message, which the notes say.

**3. The skip in `finalize_line_crossovers`: safe** (`m6.diff:1070-1075`)
- **Keeping:** the skip comes after the cleanup, which asks `alone_crossovers` for itself. It can't cause a removal or prevent one.
- **Building:** the loop below only takes crossovers that pass `is_blueprint_turnback`. Those must be in `placed_turnbacks` (`crossovers.rs:207-214`), which is where `candidates` comes from. The skip therefore drops only what the loop would have ignored.
- **After the cleanup:** `candidates` is read before it, but each one is checked again afterwards, so removed crossovers fall out.
- **Cost:** an unbuilt automatic crossover elsewhere on the map still sets off the searches. The notes say so, and it is what the review asked for.

**4. Tests: real**
- **`a_crossover_bought_at_the_other_end_stays`** (`m6.diff:2180`): the crossovers at W are over 4 km from E, outside the old filter. It checks they survive each exit, then takes the other three platforms off without an offer. It also checks that an exit with nothing left to build does no search, which covers the skip.
- **`a_line_broken_elsewhere_gets_no_word_of_room`** (`m6.diff:2213`): it first checks that the line is broken and still has its old route. It then tests hover and click, with automatic crossovers on and off. The older no-room test still covers the opposite case.
- **`t7226`:** it now runs first inside `t7227`, so an earlier failure can't hide it. No check was loosened.
- **Not covered:** no test has a line without trains or a planned line for point 2. I checked those only by reading the code.

**Simpler model: on the edge, as before.** Treating accepted crossovers as the player's own would remove `alone_crossovers`. It would also change what the player sees, so it stays the track lead's call. These fixes add no new stage or repair step.

VERDICT: PASS
