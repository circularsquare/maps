# T-5786 plan: track rework cards stay put

Rule: a card's place is stored once and changes only when its prerequisites do. Finishing a task never moves a card.

Simplest model: `board/build.py` keeps `board/track-layout.json` (gitignored, beside data.json): id -> `{row, col,
after}`. The page draws what is stored and works nothing out. Cost: one landing.

- A task's prerequisites = the open track tasks its `{after:}` names, plus stored ones no longer open anywhere
  (finished: `tasks.py done` strips their ids from the tags, so they are remembered here).
- An open task keeps its place while those equal the stored ones and it is still below all of them (lower is later:
  a task under a moved prerequisite follows it down). Otherwise, or when new, it takes the free cell nearest its
  lowest prerequisite's column, in the first row below its prerequisites with room, in a grid 7 columns wide.
- Entries are never removed or rewritten for done tasks: they are drawn grey in place with their stored arrows.
- One grid for everything, so the separate "no prerequisites" band goes (a wrapped band re-flows when a card leaves
  it). First placement: tasks with no arrows, then chains by depth.
- Done tasks with no stored place: a band at the bottom.
- Rows have a fixed height, so a card losing its tag line doesn't shift the rows under it.

Callers and siblings:
- `data.json` `track` (`track_view` in build.py): only reader is `board-track.js`.
- `trackModel`, `trackCard`, `doneCard`, `renderTrack`, `drawTrackArrows`, `TRACK_DEPS`: only board-track.js;
  board.js calls `renderTrack`.
- `.tv-*` CSS: board.css only.
- build.py runners: serve.py rebuild, `tasks.refresh_board` (both with no flags), test_build_live.py (`--out` in a
  temp root, so the layout lands there).
