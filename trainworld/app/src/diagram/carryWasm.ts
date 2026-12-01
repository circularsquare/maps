// The carry, LSQR and separation solvers in WASM (sim/src/diagram.rs, T-2589) for sheetLines.ts, lsqr.ts and
// layout.ts: the same bits as the JavaScript ones.

import type { CarrySolver as WasmSolver, SepSolver as WasmSepSolver, lsqr_solve as WasmLsqr } from "../wasm/track/sim";
import type { CarrySolverMaker } from "./sheetLines";
import type { LsqrSolver } from "./lsqr";
import type { SepSolverMaker } from "./layout";

type SolverClass = new (nx: number, ny: number, a: Float64Array) => WasmSolver;
type SepClass = new (
  start: Int32Array,
  idx: Int32Array,
  c: Float64Array,
  t: Float64Array,
  eq: Uint8Array,
  n2: Float64Array,
  sq: Float64Array,
  mu: Float64Array,
  cap: Float64Array,
  hildCap: number,
  nv: number,
) => WasmSepSolver;

export const wasmCarrySolver = (Solver: SolverClass): CarrySolverMaker => (gw, gh, A) => {
  const s = new Solver(gw, gh, A);
  s.multigrid();
  return {
    changed: (at) => s.set(Uint32Array.from(at), Float64Array.from(at, (i) => A[i])),
    remake: () => s.multigrid(),
    solve: (b, x, tol, maxIt, on) => {
      const it = s.solve(b, x, tol, maxIt, on[0], on[1]);
      return [it[0], it[1]];
    },
    free: () => s.free(),
  };
};

export const wasmLsqrSolver = (solve: typeof WasmLsqr): LsqrSolver => (start, col, val, b, n, x0, iters, atol, btol) =>
  solve(start, col, val, b, n, x0, iters, atol, btol);

export const wasmSepSolver = (Sep: SepClass): SepSolverMaker => (fixed, hildCap, nv) => {
  const s = new Sep(fixed.start, fixed.idx, fixed.c, fixed.t, fixed.eq, fixed.n2, fixed.sq, fixed.mu, fixed.cap, hildCap, nv);
  return {
    applyFixedMu: (x) => s.apply_fixed_mu(x),
    settleHild: (x, live, sweeps, fixRepeat, tol) =>
      s.settle_hild(x, live.start, live.idx, live.c, live.t, live.eq, live.n2, live.sq, live.mu, sweeps, fixRepeat, tol),
    settleProject: (x, live, sweeps, fixRepeat, tol) =>
      s.settle_project(x, live.start, live.idx, live.c, live.t, live.eq, live.n2, live.sq, live.mu, live.cap, sweeps, fixRepeat, tol),
    free: () => s.free(),
  };
};
