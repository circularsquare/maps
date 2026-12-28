# T-8190: an exception to a refusal lets through only its own case (track lead, 12-28)

Anita, 12-28: "we should never be stopping refusing by just like overriding all refusals. thats ridiculous."
`T-8190-list.md` (Neon, reading only) names 12 exceptions in the track sim that let through more than their case. This is how they are taken on. **Not a build plan yet: the count comes first.** [R] read by me, [N] Neon's reading, not checked.

## The rule for every one of them
An exception takes away one fault, the one it was made for, at its place and height. Never for a whole piece, never because a piece shares a joint, and track being constructed keeps no fault its blueprint had.

## Step 1: one scan that knows no exceptions (read only, a script, nothing lands)
Going through 12 exceptions one at a time asks twelve times "does this happen?". The drawn result answers it once. Over Anita's save, the 41 held saves and the 18 newer real games, constructed and blueprint apart, list:
- **A. Height:** rails of two pieces that cross less than a level apart, not on one level. (T-8186 adds this one to the held saves' check: use it.) Measured where the rails cross; list apart those that are fine at the center lines, since ordinary crossings are judged there. Exceptions 1, 7, 8, 12.
- **B. Room between tracks:** rails of two pieces on one level closer than 3.5 m (4 m is the least the game lays) for more than 20 m, where they neither cross nor meet at a joint within the length two tracks need to part. Exceptions 3, 6, 8, 9, 10, 12.
- **C. Track in a platform:** a rail on the platform's level inside its strip, not one of the station's own tracks. Exceptions 3, 4, 5, 8.
- **D. Curves:** a drawn rail tighter than its type's least radius by more than 1%, spreads included. Exceptions 6, 11. (R108 keeps old tight curves: list those apart.)
- **E. Faults waiting in blueprints:** every issue `validate` reports on a blueprint piece or station, by kind. Exception 2.
For each finding: save, place, the two pieces, the figure, whether a line runs there, and which exception let it through, found by asking that function. Counts per letter and per exception first, then the five worst of each. No pictures unless a letter has findings: then one of its worst.
**Then draw the shapes of 3, 4 and 7 once each** (Neon gives them: a branch that curves back beside its own piece's platform; a siding past a platform at an angle; a tight loop back over its own stem), at most 2 runs each. A saved game shows only what players did so far.

## Step 2: what I do with it
- **2, Construct [R]:** `new_faults` keeps a constructed fault out only for `Issue::Geom`; T-8186 adds crossings. If E is small, every kind follows: Construct refuses what drawing refuses. If blueprints in real games hold many (an old game under a newer water map), I ask first what a player is told.
- **2, place:** a second crossing or water fault on a piece that already has one is excused, since only the pieces are compared [R]. Small, goes with it.
- **3 [R]:** `clearance_neighbor` skips every piece that shares either joint, along its whole length. Its case is the stretch where the two part.
- **4, 5, 7:** by count and the drawn shapes.
- **6, 8 to 12:** only what the scan finds. An exception with no finding and no easy shape is written down as looked at and closed, not tightened: each tightening can refuse track players have today.
- What is built stays and keeps running. A tightened refusal meets only new edits, and its text says which rule it is.

One landing per place in the code, each with a test of the case the exception is for (still accepted) and its neighbor (refused).
