# Community save stuck at 0% on 8800 (her 12-11 ~22:00, diagnostics (24))

- **Build**: 8800, build mxjso05x (built 12-11 21:27 at master 8e8898d4, channel live = no `?beta`). Includes T-6179.
- **Save**: community save "A realistic united korea" (Seoul start, 46 zones, 51 market packs). Not in Downloads; the
  diagnostics say "save in file: none".
- **Where it is**: not hung, crawling. The clock worker's last step, 1 s before the download, 522 s after the pick:
  "passing tracks one at a time 169 of 559". Zones and market packs were all open by 21 s; the demand pool sat idle
  (no pass, 0/4) waiting for the network. No error, no worker restart; memory fine (w0 225 MB, page heap 142 MB).
- **Why the bar says 0%**: the card's bar only moves once trip passes start, and they wait for the clock worker's
  network. Every second of the track model's load shows as "Loading 0%". So both: the bar never moves, and the work
  under it is very slow. On live v0.4.7.2 this step does not exist, so the same save reaches "Calculating trips" fast.
- **Cause**: `lay_old_passing` (sim/src/track/passing.rs, T-3972, 12-01, not in v0.4.7.2) lays passing tracks for
  every station saved with the old passing bit. T-6179 made that one batch edit, but when the batch breaks a line that
  ran, the stations on the broken lines (or, if the second batch breaks too, every station taken) go through
  `lay_one_passing` one by one, each a whole-network `apply_rerouted` plus a strict check of every line (and a second
  `apply_rerouted` to undo when refused). Here that is 559 stations at about 2-3 s each in WASM: roughly 20-28 min
  for this step alone, then the mend of old lines and the reload after it.
- **Not known without the save**: whether the first or the second batch failed, and which line(s) the batch broke
  that one station at a time does not. T-6179's notes suspect the cycle search cap (`CYCLE_SETTLE_MAX`) on a big
  cut-up network, its follow-up (c), never filed.
- **Live players**: cannot hit it on v0.4.7.2. Anyone opening a big 0.4 save with passing tracks at many stations in
  the beta can (community saves are 0.4 saves).
- **Known?** Same step as T-6179 (closed), but its fast path was the only one measured: the one-at-a-time fallback
  was never taken on day-324. New task. T-6209/T-6210 (reload, first derive) are separate.
- **Fix ideas, smallest first**: (1) suspects only lose the bit, no passing tracks (the doc rule already allows "only
  the bit goes"); minutes, but can drop most of a network's passing tracks. (2) bisect the suspects: lay each half as
  one batch, split only a half that breaks; about log2(559) ~ 10 levels, so tens of edits instead of 559; about 45-60
  min plus a test on this save. (3) find why the batch breaks a line one-by-one keeps (needs the save). Separately,
  the card could show the track load's own steps so a long load isn't a flat 0%.
- **Needed**: the save file (from the community view, export) to confirm which batch failed and to time a fix.
