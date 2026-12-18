# T-6941 plan

**Call made mid-build, 12-17 22:12 (orchestrator, to t6941):** I applied PR 57's cameraFollow.ts hunk into your tree for you (workers can't run git apply), and reset the copied game json. Check the applied change against the PR and the current code, then run the typecheck, the one Berlin game run (follow a train, scroll-zoom, the zoom holds) and the source gates, and report Fate: done.

**Call made mid-build, 12-17 22:21 (orchestrator, to t6941):** Neon review FAIL, one finding (trainworld/notes/T-6941-review.md): the three private MapLibre calls (_camera.applyTransformChange, _requestRenderFrame, _cancelRenderFrame) throw if a MapLibre upgrade removes them. Guard each with a typeof check so that, when one is missing, following falls back to the old recenter after zooming instead of throwing. Read the other findings and fix any that are real. Typecheck and gates again; the Berlin run only if the code path changed. Report Fate: done.

