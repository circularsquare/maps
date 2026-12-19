# T-7139 edit_bench (bench1, 2026-12-19, nyc, --runs 1, core hold 4): no numbers

Both dists (m-t7139base, t7139-bench) failed identically at the first edit (130 s and 139 s in):

    Error: can't press #dock .pane li:has(.line-name:text-is("EB1")): locator.click: Timeout 10000ms exceeded.
        at Object.openLine (checks/lib/actions.mjs:334) <- edit_bench.mjs:610 play <- main (1220)

Before it: trips finished, "places: line 2 (49 stops), 1 sites, top rail stop counts 49/45/45, stations 1756".
So the line "EB1" the bench builds was not in the dock's line list when it tried to open it. Not retried (same
failure on both dists points at the bench or the nyc save setup, not the change).
Hold summaries: artifacts/trainworld/benchhold/20261219-161542.json (base), 20261219-162006.json (new).
