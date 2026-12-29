# T-7791, second review (Neon, 12-29), of cba4e8eae

Seven of the eight points are settled, two of them by a good decision against (no sim question per move; no guess which train waits). Check each point
below against the code, fix the real ones on `claude/t-7791`, each with a test.

1. **Rings and snaps die after every drag** (point 6 not settled). `renderer.netVersion` is a plain field, so the chart isn't drawn again when the new network is
   put in; `together` stays false. While paused the network waits as well. And `askSingles` depends only on `w.version`: on a state with new rows only it reads
   the old answer and marks it as new. After a drop, rings and snaps must come back by themselves, playing and paused.
2. **A longer line's train is missing.** The window for other lines is widened by this line's own longest run only. A train of a longer line that left before that is
   left out: no ring, and a dragged train can snap into it. Widen by each other line's own longest run.
3. **Weekend and weekday taken for two kinds** when the line runs the same trains on both (`daily.hasWeekend` not looked at): snaps across Friday or Sunday midnight are
   refused for nothing.
4. **First hover on each train** goes over all trains of all lines and works out the shared places again. Keep the places per pair of lines while the world and window stay.
