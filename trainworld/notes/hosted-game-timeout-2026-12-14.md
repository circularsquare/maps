# Hosted game timeout after the 12-13 reboot (t6441s, ch-drawings)

What the 90 s waits on: `gemini_agent.open_game` starts `checks/dev-nowatch.mjs`, polls until Vite answers (that passed),
then `play.mjs start nyc`, whose `checks/lib/play.mjs openIn()` does `page.goto(url, { timeout: 90000 })` with Playwright's
default `waitUntil: "load"`: the window load event, which fires only once every module in main.ts's static import graph
has been fetched from Vite. The 300 s / --timeout 150 ready wait comes after it.

Observed (logs: %TEMP%\tw-play\6109.log, 6196.log; run folders' vite.log, runner.txt):
- Vite up in 1-2 s; t6441's dep pre-bundle ran 23:59:18-24 and wrote a complete cache (22 files); ch-drawing reused its
  22:41 cache. No Vite error.
- Chrome launched, pinned 8 processes to one core each (14 and 15, below-normal priority), navigated; after 90 s the page
  answered `evaluate` but `window.tw` was unset and there was no page error: no module had run yet, nothing had failed.
- Trees intact: node_modules and data junctions, both WASM modules present; distinct ports, profiles and Vite caches.
- t6457 (new tree) on the same machine at 00:08 opened nyc in 21.6 s; its tree's files had just been written, so warm.
- The machine at 23:59: booted 23:51:46; Windows Update made a restore point at 23:58:57 and installed Store apps through
  00:09; the world queue restarted (rq-t4876-gra claimed 6 cores at 23:59:13); two hosted games booted at once.
- Not new: the same goto timeout hit t6367 (12-12 23:44, 23:50) and t6345 (12-13 01:02), no reboot, while other runs on
  the same trees loaded in 25 s. So the 90 s load wait is a recurring edge, not a broken tree.

Cause (likely, not proven): the module load was starved, not broken. The first Vites after boot served cold files of
trees made before the reboot (Vite at very-low IO priority), to a Chrome squeezed onto one below-normal core, during
post-boot update installs. Ruled out: env/PATH (Vite and Chrome both started), port or profile clash, profile lock
(fresh temp profile per run), missing WASM or node_modules, stale Vite cache. The trees' app edits (Neon's, never booted)
are unlikely: a bad module gives a Vite 500 or a page error within seconds, not a silent 90 s.

Fix to file: in `openIn()` pass `waitUntil: "commit"` to `page.goto`, so a slow module load counts against the ready wait
(READY_MS, play.mjs --timeout 150), which already fails fast on page errors and crashes. Then the slow case is a slow start.
Test that splits the two causes: rerun t6441s alone now; it should open in under 60 s. If it again times out alone with
the machine quiet, the tree's edited code is the suspect.
