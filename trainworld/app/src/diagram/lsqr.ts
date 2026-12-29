// Sparse least squares for the diagram layout (T-2160): a system of weighted linear terms gathered
// row by row, solved by LSQR in WASM (sim/src/diagram.rs).

import { diagramWasm } from "./carryWasm";

/** Rows of a sparse system A x = b, added one term at a time. */
export class Terms {
  private rowStart: number[] = [0];
  private col: number[] = [];
  private val: number[] = [];
  private rhs: number[] = [];
  constructor(readonly cols: number) {}
  /** one row: sum of coefs[k] * x[idx[k]] = target, all times w */
  add(idx: readonly number[], coefs: readonly number[], target: number, w: number): void {
    for (let k = 0; k < idx.length; k++) {
      this.col.push(idx[k]);
      this.val.push(coefs[k] * w);
    }
    this.rhs.push(target * w);
    this.rowStart.push(this.col.length);
  }
  get rows(): number { return this.rhs.length; }
  /** the least squares solution from `x0`, at most `iters` iterations */
  solve(x0: Float64Array, iters: number, atol = 1e-6, btol = 1e-6): Float64Array {
    return lsqr(Int32Array.from(this.rowStart), Int32Array.from(this.col), Float64Array.from(this.val), Float64Array.from(this.rhs), this.cols, x0, iters, atol, btol);
  }
}

/** A in CSR (rows from `start`), b, the start x0; returns x */
export function lsqr(start: Int32Array, col: Int32Array, val: Float64Array, b: Float64Array, n: number, x0: Float64Array, iters: number, atol: number, btol: number): Float64Array {
  return diagramWasm().lsqr_solve(start, col, val, b, n, x0, iters, atol, btol);
}
