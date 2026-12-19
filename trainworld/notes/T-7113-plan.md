# T-7113 plan

**Call made mid-build, 12-19 08:44 (orchestrator, to t7113):** Her ask (12-19, a-2026-12-18-47) settles the new layout, so update checks/t3169-flyover-speed.mjs to it: with Advanced open the bar has four rows (row 3 the two target speeds, row 4 Tracks and Track spacing), equal row gaps, and keep its reload and flyover-target checks. Run that one check once in your tree on your own Vite and report its result. No other changes.

**Call made mid-build, 12-19 08:47 (orchestrator, to t7113):** Visual review (artifacts/trainworld/review/t7113-visual.md): the bar is still about 95 px wider than its widest row needs. Row 3 (the two target speeds) spans x=106-544 in your bar.png, but content starts at x=10, so rows 3 and 4 have about 95 px empty on the left. Find what still sets the width (a min-width, a flex basis, or row 2's Advanced spacing) and remove it, so the bar is as wide as row 3 plus padding, in both Track levels settings (-3 to +3 and Any level). Then retake bar.png, update checks/t3169-flyover-speed.mjs as asked, run that check once, and report.

