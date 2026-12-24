# T-6345: no new plan, code landed; a bench run is all that is left

Read-only planner, 12-20, master 02184f592. Nothing run. The 12-13 plan this file held (in git at 69f31a2fb) was built and
landed as ed3d4c5c4 (tree t6345, 12-13, +94 -34); notes/T-6345.md is the builder's record, notes/T-6345-check.md the check.

**What is on master:** the stop click reuses its hover's slot pick, kept once per model state on `TrackWorld` and
dropped by `TrackApi::note_model_change` on every edit (buildings and passages included,
buildings.rs `t6345_building_edits_drop_the_hover_pick`). Natively on Belgrade's 58-stop line an add after a hover took
353-664 ms against 652-1250 ms without one, route searches 67 to 7, every pick the same.

**What is left** (the task's Context and Goal): the browser edit_bench, no code. Belgrade's stop rows within 20% of the
old live build, NYC's not worse, NYC and Tokyo splits for T-6320. Things that changed since the goal was written:
- The live build to compare against is now 0.4.7.4, not 0.4.7.2 (T-6801 plan: the orchestrator rewrites the goal).
- NYC's stop rows already have their own task: on 12-17 master against live 0.4.7.4, "stop added" path was 512 against 643
  ms, but panel rows 195 against 103 ms. That row gap is T-6805, so "NYC not worse" here would fail on a part this task
  never touched.
- plan-0.5.0.4.md files this under Later: "her feel test stands in". Seoul stop clicks (T-6934, T-7102, T-7103) are
  the stop-click speed work that is still open.

What a player would see without the bench: nothing. It only reports a number.

Two ways to finish, the orchestrator's pick:
1. **Close now** (my lean):
   `tasks.py done T-6345 --outcome "Landed ed3d4c5c4 (12-13): a stop click reuses its hover's pick; Belgrade adds after a hover 0.35-0.66 s natively (was 0.65-1.25 s, 16-23 s before T-6342), picks unchanged. Browser bench not run: her feel test stands in (plan-0.5.0.4); NYC panel rows are T-6805."`
2. **One Sonnet bench builder**, about 20-30 min, no code:
   `bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/edit_bench.mjs --save <belgrade-df9whrkk-r1.save> --only stop,burst --steps --runs 3"`
   on master and on live 0.4.7.4 (as notes/T-6801-bench-live.md did for NYC), then the same with `--save nyc` if US data is
   back. Pass: Belgrade line-path rows within 1.2x of live. Close on a pass; on a miss, file the next step the old plan
   named (the click commits the hover's routed line too).

VERDICT: no plan (done on master)
