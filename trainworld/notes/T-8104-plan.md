# T-8104 plan

**Call made mid-build, 12-28 01:13 (orchestrator, to t8104):** The count is right (checked on the live folders). One change: start_now now calls runner_runs without names, which reads all 3,509 run folders: 1.8 s at every look, inside the server that also serves the game; by name it takes 0.01 s. Look first at the folder: list claude/builders, keep those whose guard.log changed within RESUMED_WINDOW, take their names, and ask runner_runs only for those names plus the board rows'. So start_now stays under about 0.1 s. Then resumed_builders needs no mtime check of its own if the filter already did it: keep one place. Same tests, plus say in the report how long start_now takes on the real root before and after.

