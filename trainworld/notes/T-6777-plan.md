# T-6777 plan

**Call made mid-build, 12-17 01:42 (orchestrator, to t6777):** Thanks, clear diagnosis. Go ahead with your recommendation: in mend_tests.rs assert_load_rails, keep MEET_M (1 mm) for stored and unsplit repaired pieces, and use RAIL_KEPT_M (10 mm, the same tolerance geom's fit uses) for repaired pieces that were split on load, with a one-line comment saying why. Change nothing in geom.rs. Run that one ignored test (t6518_held_saves_keep_station_pushes --ignored) to show it passes, then the source gates (node trainworld/checks/gates.mjs --change fix), and report with Fate: done.

