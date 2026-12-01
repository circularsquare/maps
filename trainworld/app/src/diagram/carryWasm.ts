// The carry, LSQR, separation and sheet-map grid solvers in WASM (sim/src/diagram.rs, T-2589) for sheetLines.ts,
// lsqr.ts, layout.ts, waterReal.ts and sheetThin.ts: the same bits as the JavaScript ones.

import type * as TrackSim from "../wasm/track/sim";
import type { CarrySolver as WasmSolver, SepSolver as WasmSepSolver, lsqr_solve as WasmLsqr } from "../wasm/track/sim";
import type { CarrySolverMaker, GridWasm } from "./sheetLines";
import type { LsqrSolver } from "./lsqr";
import type { SepSolverMaker } from "./layout";
import type { ChamferSolver } from "./waterReal";
import type { ThinWasm } from "./sheetThin";
import type { SheetWasm } from "./sheet";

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

export const wasmChamferSolver = (w: typeof TrackSim): ChamferSolver | null =>
  typeof w.chamfer_wasm === "function" ? (src, width, height, from1, cap) => w.chamfer_wasm(src, width, height, from1, cap) : null;

export const wasmGridWasm = (w: typeof TrackSim): GridWasm | null =>
  typeof w.rasterize_grid_u8 === "function" && typeof w.extract_coast_edges_u8 === "function"
    ? {
        rasterizeU8: w.rasterize_grid_u8,
        rasterizeU16: w.rasterize_grid_u16,
        pastEdgeFillU8: w.past_edge_fill_u8,
        pastEdgeFillU16: w.past_edge_fill_u16,
        majorityCleanU8: w.majority_clean_u8,
        majorityCleanU16: w.majority_clean_u16,
        dropSmallU8: w.drop_small_u8,
        dropSmallU16: w.drop_small_u16,
        extractCoastEdgesU8: w.extract_coast_edges_u8,
        extractCoastEdgesU16: w.extract_coast_edges_u16,
        extractBorderEdgesU8: w.extract_border_edges_u8,
        extractBorderEdgesU16: w.extract_border_edges_u16,
      }
    : null;

export const wasmThinWasm = (w: typeof TrackSim): ThinWasm | null =>
  typeof w.smooth_edges_u8 === "function" && typeof w.thin_pass_u8 === "function"
    ? {
        smoothEdgesU8: w.smooth_edges_u8,
        smoothEdgesU16: w.smooth_edges_u16,
        skeleton: w.skeleton_wasm,
        thinPassU8: w.thin_pass_u8,
        thinPassU16: w.thin_pass_u16,
      }
    : null;

export const wasmSheetWasm = (w: typeof TrackSim): SheetWasm | null =>
  typeof w.bound_field_wasm === "function" && typeof w.SheetProbSolver === "function"
    ? {
        boundField: w.bound_field_wasm,
        makeProb: (
          nF, nt, h, pinV, pinF, wFold, lo, tightFrom, holdTurn, turnHold,
          tv, tside, cellA, cellS, cellK0, sizeT, kx, ky, eS, eC, eF, eW, sS, sSlot, aRs, aCol, aDg,
        ) => {
          const s = new w.SheetProbSolver(
            nF, nt, h, pinV, pinF, wFold, lo, tightFrom, holdTurn, turnHold,
            tv, tside, cellA, cellS, cellK0, sizeT, kx, ky, eS, eC, eF, eW, sS, sSlot, aRs, aCol, aDg,
          );
          return {
            addCoarseLevel: (n, rs, col, dg, pRs, pCol, pW, pTs, pTcol, pTw) => s.add_coarse_level(n, rs, col, dg, pRs, pCol, pW, pTs, pTcol, pTw),
            setSizeT: (st) => s.set_size_t(st),
            setGuard: (g) => s.set_guard(g),
            getGuard: () => s.get_guard(),
            tighten: (qx, qy) => s.tighten(qx, qy),
            assemble: (qx, qy, keep, hasKeep, matrix) => s.assemble(qx, qy, keep, hasKeep, matrix),
            invDiagTop: () => s.inv_diag_top(),
            galerkin: () => s.galerkin(),
            pcg: (x, tol, maxIt) => s.pcg(x, tol, maxIt),
            free: () => s.free(),
          };
        },
      }
    : null;
