# T-7057 plan

**Call made mid-build, 12-20 21:48 (orchestrator, to t7057):** Review findings: C:\Users\anita\projects\maps\artifacts\trainworld\review\t7057-review.md. PLAN CHANGE accepted by the orchestrator: keep lineCapacity and one gauge in the shader, delete the TypeScript gauge() and the test comparing the two, and have demandLayers.ts store only whether a line's trains show a gauge, since the forecast number is never drawn. Fix the other findings in that file too. No player-visible change.

**Call made mid-build, 12-20 21:52 (orchestrator, to t7057):** t7055 also changes TRAIN_VS and the imports in app/src/map/rendererShaders.ts, and it lands first. Keep your edits there to the u_cars and gauge lines only. Finish and report as normal; the rebase onto t7055 comes after your report.

