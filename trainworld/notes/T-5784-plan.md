# T-5784 plan

Rule: wherever startable or queued tasks are listed, the one with the most open tasks waiting on it (through `{after:}`
tags, directly or down a chain) comes first; ties keep the order they had.

- `tasks.waiting_counts(heads)` counts; `tasks.chain_first(ids, heads)` orders. Computed on read, nothing stored, so a
  `done` or a new `{after:}` needs no step. Any open id a tag names counts, as the board's arrows do.
- Readers of the queue (`board-live.json` "upnext"), all through `chain_first`: `upnext list` and `add --at`,
  `start_candidates` (watch start line), board Up next column (`build.py`), `handoff.py` status, `task_tree.py`.
- Unqueued ready tasks (`others` in `start_candidates`): same order, so "plan needed" follows.
- `watch.refill_line`: name whatever belongs in the first `UPNEXT_MIN` places and is not queued. Today's "fill up to
  4" is the all-ties case; without this a full Up next never mentions an unplanned head of a longer chain.
- Unaffected (membership or count only): `drop_upnext`, `upnext short`, `active_upnext_short`, `board.js` and
  `board-track.js` (they draw `DATA.upnext` as given). The Track rework tab places cards by chain size and depth,
  not by this count, so it stays.
