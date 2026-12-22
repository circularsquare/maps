# T-7055 plan

**Call made mid-build, 12-20 21:48 (orchestrator, to t7055):** Review findings: C:\Users\anita\projects\maps\artifacts\trainworld\review\t7055-review.md. Fix what its VERDICT line lists: move TRAIN_EVAL_GLSL and its TypeScript twins into a module that imports only profiles.ts so the import loop goes, run the trainRowAt parity test over walks, partner platforms and reversed runs, and give otherRow one TypeScript twin that tripAt calls. No player-visible change.

**Call made mid-build, 12-20 21:51 (orchestrator, to t7055):** t7057 also changes TRAIN_VS and the imports in app/src/map/rendererShaders.ts. You land first and keep your version. Leave its u_cars and gauge lines as they are on master.

