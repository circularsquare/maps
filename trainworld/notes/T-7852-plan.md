# T-7852 plan: PAUSED, not finished, not checked

Paused 12-25: Anita is wondering whether trains coming back by themselves (T-7739) was worth doing, so it may come out instead.
What follows is where the design stood, from reading only. Nothing was built or run for it. The fault itself: notes/T-7852.md.

## The rule it was heading for
**Lines waiting for room get it once you are done editing: Edit stops is closed and you haven't edited or drawn anything for 10 seconds.**
No edit raises a waiting line itself, whether from Edit stops, a panel, deleted track or Construct. One later step raises them.

- **Why not the game clock:** with the game running it moves on at once, so track deleted and redrawn isn't covered. Paused, it never comes.
- **Why not the next edit:** the last edit of a session would never give its room back.
- **10 seconds is a guess.** Nothing was measured.

## How
- `services_settle` stops calling `raise_waiting`. It keeps `Begun::waiting` (the limits from before the edit, read today already) in one place on `TrackWorld`, the lowest limit per line since the last
  raise. Lowest, not oldest: a line cut deeper by one edit and freed a little by the next must still rise.
- A line that no longer waits is dropped from that list.
- The clock worker's once-a-second `tick` runs the raise when nothing is queued or owed. It needs to know that Edit stops is open.
- **Saves:** the raise runs before any save (`settleOwedNow`, which both save paths call), so a loaded game and one that kept running agree and nothing new is saved. The autosave waits for the raise,
  up to the three periods it already allows. The autosave right after Construct has to wait too.
- **Undo:** the raise joins the last undo step, by amending its `Rates` as `owed_worked` does (for a run of quick clicks, the run's first entry with `out` worked out again, and `local` off). One undo then
  gives every line what it had. An edit undone before its raise needs a mark on the redo step, or a redo would never raise.
- **Money:** no edit would raise anyone, so `came_back`, `cars_asked`, `without_returns` and the extra purchase in `settle_with` could go. The raise buys the cars.

## Left uncovered
- A stop left off for minutes with Edit stops open: the autosave forces the raise in the end.
- Redrawing that starts more than 10 seconds after the delete.
- The older cause in notes/T-7852.md (the last train of a line set by count).

## Not worked out
How the raised lines reach the page from `tick`, which T-7727 and T-7847 functions it needs, the changed t7739 tests, the production files, the time.
