# T-6953 plan

**Call made mid-build, 12-18 00:08 (orchestrator, to t6953):** Neon review FIX (notes/T-6953-review.md in the main tree): panning, resizing or zooming across CONFLICT_ZOOM while paused skips guard.update and leaves newly visible or crossing trains unguarded at lag 0. Fix by keying the skip on the guard's actual inputs (game time, train data version, and the view/close state it reads), ideally inside TrainGuard, decoupled from sync()'s GPU-upload lagDirty flag: one owner for 'inputs unchanged'. Then typecheck, gates, and if cores allow one timing on asianita-day633 paused and running (else say so). Report.

