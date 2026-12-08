# T-5782 plan: track rework view on the board

Simplest model: one more board tab (`#track`), drawn from data.json. Every place on it is worked out from the task
graph alone (lines, `{after:}` tags, ids), never from state, so a task stays where it was between loads; state only
colours the card.

Rule: a task's row is its dependency depth (longest chain of open track tasks above it, so lower is later); a chain
(tasks linked by arrows) keeps its own columns, a task continuing straight down its deepest prerequisite's column;
tasks with no arrows stack in one column per line, by priority then id.

## Data (build.py, one small addition)

`data.json` gets `track`: `{lines, since, planned, done}`.
- `lines`: `track-rework`, `track-simplify` (the one list; the page reads it from here).
- `planned`: open track tasks with a fresh plan, from `tasks.plan_problem` (imported, no copy of the rule).
- `done`: ARCHIVE.md entries on those lines closed on or after 2026-12-07 (the split plan), oldest first:
  id, pri, line, title, day, outcome. Parsed with build.py's own `parse_tasks`.

Everything else is already in data.json: open tasks with `after`, `status`, `agent`, `runs`/`hours`, `fields.context`
(the "About N min" estimate is read from it), `upnext`, `live.agents` (`started` for how long it has run).

## Page

- `board/board-track.js`: `renderTrack()`; header (counts, estimate total, legend, Status report button), a
  wrapped band of done cards (past, at the top), then the graph grid with an SVG arrow layer under the cards.
- Cards reuse `taskCard` (board.js) with the state's colour, plus planned / estimate / running time.
- `index.html`: a "Track rework" tab in the view switch and `#track` section. The old top-right "Track rework" button
  (opens notes/track-rework-status-report.md) moves into the view as "Status report", so there is one entry point.
- `render()`, `hashNow`/`applyHash` (`#track`), `showView`; `goTask`/`openPanel` keep the track view open under
  the task panel instead of switching to the board.

## Callers and siblings checked

- `view` readers: board.js `render`, `openPanel`; board-text.js `hashNow`, `applyHash`, `goTask`, `renderPanel`
  callers; board-requests.js `showView`; board-boot.js tab wiring and poll.
- `TRACK_REWORK_NOTE`: board.js (const, `renderTop`), board-boot.js (button), board-text.js (notes title).
- `plan_problem` callers: tasks.py `upnext add`, watch.py `refill_line`, the new build.py use.
