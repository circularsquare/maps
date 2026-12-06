//! The network diagram's carry on the rubber sheet (app/src/diagram/sheetLines.ts, T-2589): the least squares over the
//! sheet's finest lattice, a 9-point matrix (slot (dj + 1) * 3 + di + 1 per node), solved by conjugate gradients with a
//! multigrid V-cycle, both axes at once (x and y per node, interleaved, one f64x2). Every float operation and its order
//! is the JavaScript's (`carryMatrix` aside, which stays there), so the result is the same to the bit: lane-wise IEEE
//! add, multiply and divide, never fused, and JavaScript's truthiness where it tests a number.

use wasm_bindgen::prelude::*;

pub use imp::F2;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use core::arch::wasm32::*;

    #[derive(Clone, Copy)]
    pub struct F2(v128);
    impl F2 {
        #[inline(always)]
        pub fn splat(x: f64) -> F2 {
            F2(f64x2_splat(x))
        }
        #[inline(always)]
        pub fn new(a: f64, b: f64) -> F2 {
            F2(f64x2(a, b))
        }
        /// `s[i], s[i + 1]`; the caller keeps i + 1 in range
        #[inline(always)]
        pub unsafe fn ld(s: *const f64, i: usize) -> F2 {
            F2(v128_load(s.add(i) as *const v128))
        }
        #[inline(always)]
        pub unsafe fn st(self, s: *mut f64, i: usize) {
            v128_store(s.add(i) as *mut v128, self.0)
        }
        #[inline(always)]
        pub fn lo(self) -> f64 {
            f64x2_extract_lane::<0>(self.0)
        }
        #[inline(always)]
        pub fn hi(self) -> f64 {
            f64x2_extract_lane::<1>(self.0)
        }
        #[inline(always)]
        pub fn add(self, b: F2) -> F2 {
            F2(f64x2_add(self.0, b.0))
        }
        #[inline(always)]
        pub fn sub(self, b: F2) -> F2 {
            F2(f64x2_sub(self.0, b.0))
        }
        #[inline(always)]
        pub fn mul(self, b: F2) -> F2 {
            F2(f64x2_mul(self.0, b.0))
        }
        #[inline(always)]
        pub fn div(self, b: F2) -> F2 {
            F2(f64x2_div(self.0, b.0))
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
mod imp {
    #[derive(Clone, Copy)]
    pub struct F2(f64, f64);
    impl F2 {
        #[inline(always)]
        pub fn splat(x: f64) -> F2 {
            F2(x, x)
        }
        #[inline(always)]
        pub fn new(a: f64, b: f64) -> F2 {
            F2(a, b)
        }
        #[inline(always)]
        pub unsafe fn ld(s: *const f64, i: usize) -> F2 {
            F2(*s.add(i), *s.add(i + 1))
        }
        #[inline(always)]
        pub unsafe fn st(self, s: *mut f64, i: usize) {
            *s.add(i) = self.0;
            *s.add(i + 1) = self.1;
        }
        #[inline(always)]
        pub fn lo(self) -> f64 {
            self.0
        }
        #[inline(always)]
        pub fn hi(self) -> f64 {
            self.1
        }
        #[inline(always)]
        pub fn add(self, b: F2) -> F2 {
            F2(self.0 + b.0, self.1 + b.1)
        }
        #[inline(always)]
        pub fn sub(self, b: F2) -> F2 {
            F2(self.0 - b.0, self.1 - b.1)
        }
        #[inline(always)]
        pub fn mul(self, b: F2) -> F2 {
            F2(self.0 * b.0, self.1 * b.1)
        }
        #[inline(always)]
        pub fn div(self, b: F2) -> F2 {
            F2(self.0 / b.0, self.1 / b.1)
        }
    }
}


/// JavaScript's `!!v` for a number
#[inline(always)]
fn truthy(v: f64) -> bool {
    v != 0.0 && !v.is_nan()
}

/// s + a * x[i..i + 2]
#[inline(always)]
unsafe fn madd(s: F2, a: f64, x: *const f64, i: usize) -> F2 {
    s.add(F2::splat(a).mul(F2::ld(x, i)))
}
/// s - a * x[i..i + 2]
#[inline(always)]
unsafe fn msub(s: F2, a: f64, x: *const f64, i: usize) -> F2 {
    s.sub(F2::splat(a).mul(F2::ld(x, i)))
}

/// where each of a node's 9 slots is kept: among its 5 cross terms (true) or its 4 corner terms
const SLOT: [(bool, usize); 9] = [(false, 0), (true, 0), (false, 1), (true, 1), (true, 2), (true, 3), (false, 2), (true, 4), (false, 3)];

/// A level's matrix: per node its 5 cross terms (slots 1, 3, 4, 5, 7) and, apart, its 4 corner terms (0, 2, 6, 8),
/// which a node inside the lattice reads only where `corner` flags any (on the finest level only stations' nodes): the
/// lattice's passes read 40 bytes a node, not 72. `corner` as the JavaScript's `cornersOf` when the matrix was made.
#[derive(Default)]
struct Mat {
    nx: usize,
    ny: usize,
    s5: Vec<f64>,
    c4: Vec<f64>,
    corner: Vec<u8>,
}

impl Mat {
    fn new(nx: usize, ny: usize, a: &[f64]) -> Mat {
        let n = nx * ny;
        assert_eq!(a.len(), 9 * n);
        let (mut s5, mut c4) = (vec![0.0; 5 * n], vec![0.0; 4 * n]);
        for v in 0..n {
            for k in 0..9 {
                match SLOT[k] {
                    (true, s) => s5[5 * v + s] = a[9 * v + k],
                    (false, s) => c4[4 * v + s] = a[9 * v + k],
                }
            }
        }
        let mut m = Mat { nx, ny, s5, c4, corner: Vec::new() };
        m.corner = m.flags();
        m
    }
    #[inline(always)]
    fn get(&self, v: usize, k: usize) -> f64 {
        match SLOT[k] {
            (true, s) => self.s5[5 * v + s],
            (false, s) => self.c4[4 * v + s],
        }
    }
    fn set(&mut self, at: usize, x: f64) {
        let (v, k) = (at / 9, at % 9);
        match SLOT[k] {
            (true, s) => self.s5[5 * v + s] = x,
            (false, s) => self.c4[4 * v + s] = x,
        }
    }
    /// per node whether any of its corner terms is not 0, as they are now
    fn flags(&self) -> Vec<u8> {
        self.c4.chunks_exact(4).map(|c| (c[0] != 0.0 || c[1] != 0.0 || c[2] != 0.0 || c[3] != 0.0) as u8).collect()
    }
}

/// y = A x at node (i, j) on the lattice's edge, or from - A x; the terms in the JavaScript's order (itself, west, east,
/// the row below, the row above)
#[inline(always)]
unsafe fn mul_edge(m: &Mat, x: *const f64, y: *mut f64, i: usize, j: usize, from: Option<*const f64>) {
    let (nx, ny) = (m.nx, m.ny);
    let v = j * nx + i;
    let p = 2 * v;
    let q = 2 * nx;
    let mut s = F2::splat(m.get(v, 4)).mul(F2::ld(x, p));
    if i > 0 {
        s = madd(s, m.get(v, 3), x, p - 2);
    }
    if i + 1 < nx {
        s = madd(s, m.get(v, 5), x, p + 2);
    }
    if j > 0 {
        s = madd(s, m.get(v, 1), x, p - q);
        if i > 0 {
            s = madd(s, m.get(v, 0), x, p - q - 2);
        }
        if i + 1 < nx {
            s = madd(s, m.get(v, 2), x, p - q + 2);
        }
    }
    if j + 1 < ny {
        s = madd(s, m.get(v, 7), x, p + q);
        if i > 0 {
            s = madd(s, m.get(v, 6), x, p + q - 2);
        }
        if i + 1 < nx {
            s = madd(s, m.get(v, 8), x, p + q + 2);
        }
    }
    match from {
        Some(f) => F2::ld(f, p).sub(s).st(y, p),
        None => s.st(y, p),
    }
}

/// y = A x (or from - A x) along row j, node by node; with DOT, the sum of x y over the row's nodes added to `dot` in
/// their order
#[inline(always)]
unsafe fn mul_row<const DOT: bool>(m: &Mat, corner: *const u8, x: *const f64, y: *mut f64, j: usize, from: Option<*const f64>, dot: &mut F2) {
    let (nx, ny) = (m.nx, m.ny);
    let q = 2 * nx;
    if j == 0 || j + 1 == ny || nx < 3 {
        for i in 0..nx {
            mul_edge(m, x, y, i, j, from);
            if DOT {
                *dot = dot.add(F2::ld(x, 2 * (j * nx + i)).mul(F2::ld(y, 2 * (j * nx + i))));
            }
        }
        return;
    }
    mul_edge(m, x, y, 0, j, from);
    if DOT {
        *dot = dot.add(F2::ld(x, 2 * j * nx).mul(F2::ld(y, 2 * j * nx)));
    }
    let (s5, c4) = (m.s5.as_ptr(), m.c4.as_ptr());
    for v in j * nx + 1..j * nx + nx - 1 {
        let (b, p) = (5 * v, 2 * v);
        let (a1, a3, a4, a5, a7) = (*s5.add(b), *s5.add(b + 1), *s5.add(b + 2), *s5.add(b + 3), *s5.add(b + 4));
        let mut s = F2::splat(a4).mul(F2::ld(x, p));
        s = madd(s, a3, x, p - 2);
        s = madd(s, a5, x, p + 2);
        s = madd(s, a1, x, p - q);
        if *corner.add(v) != 0 {
            let c = 4 * v;
            let (a0, a2, a6, a8) = (*c4.add(c), *c4.add(c + 1), *c4.add(c + 2), *c4.add(c + 3));
            s = madd(s, a0, x, p - q - 2);
            s = madd(s, a2, x, p - q + 2);
            s = madd(s, a7, x, p + q);
            s = madd(s, a6, x, p + q - 2);
            s = madd(s, a8, x, p + q + 2);
        } else {
            s = madd(s, a7, x, p + q);
        }
        let out = match from {
            Some(f) => F2::ld(f, p).sub(s),
            None => s,
        };
        out.st(y, p);
        if DOT {
            *dot = dot.add(F2::ld(x, p).mul(out));
        }
    }
    let v = j * nx + nx - 1;
    mul_edge(m, x, y, nx - 1, j, from);
    if DOT {
        *dot = dot.add(F2::ld(x, 2 * v).mul(F2::ld(y, 2 * v)));
    }
}

fn check(m: &Mat, corner: &[u8], vecs: &[usize]) {
    let n = m.nx * m.ny;
    assert!(m.s5.len() == 5 * n && m.c4.len() == 4 * n && corner.len() >= n && vecs.iter().all(|&l| l >= 2 * n));
}

/// y = A x; with DOT, and the sum of x y in node order (as a pass over both after it would add it)
fn mul9<const DOT: bool>(m: &Mat, corner: &[u8], x: &[f64], y: &mut [f64]) -> F2 {
    check(m, corner, &[x.len(), y.len()]);
    let mut dot = F2::splat(0.0);
    for j in 0..m.ny {
        unsafe { mul_row::<DOT>(m, corner.as_ptr(), x.as_ptr(), y.as_mut_ptr(), j, None, &mut dot) };
    }
    dot
}

/// x at a node from its sum s and diagonal d (0 where d is not positive)
#[inline(always)]
unsafe fn gs_set(x: *mut f64, p: usize, s: F2, d: f64) {
    if d > 0.0 {
        s.div(F2::splat(d)).st(x, p)
    } else {
        F2::splat(0.0).st(x, p)
    }
}

/// one Gauss-Seidel step at node (i, j) on the lattice's edge
#[inline(always)]
unsafe fn gs_edge(m: &Mat, x: *mut f64, r: *const f64, i: usize, j: usize) {
    let (nx, ny) = (m.nx, m.ny);
    let v = j * nx + i;
    let p = 2 * v;
    let q = 2 * nx;
    let xc = x as *const f64;
    let mut s = F2::ld(r, p);
    if i > 0 {
        s = msub(s, m.get(v, 3), xc, p - 2);
    }
    if i + 1 < nx {
        s = msub(s, m.get(v, 5), xc, p + 2);
    }
    if j > 0 {
        s = msub(s, m.get(v, 1), xc, p - q);
        if i > 0 {
            s = msub(s, m.get(v, 0), xc, p - q - 2);
        }
        if i + 1 < nx {
            s = msub(s, m.get(v, 2), xc, p - q + 2);
        }
    }
    if j + 1 < ny {
        s = msub(s, m.get(v, 7), xc, p + q);
        if i > 0 {
            s = msub(s, m.get(v, 6), xc, p + q - 2);
        }
        if i + 1 < nx {
            s = msub(s, m.get(v, 8), xc, p + q + 2);
        }
    }
    gs_set(x, p, s, m.get(v, 4));
}

/// one Gauss-Seidel step at node v inside the lattice
#[inline(always)]
unsafe fn gs_inner(m: &Mat, corner: *const u8, x: *mut f64, r: *const f64, v: usize) {
    let (s5, c4) = (m.s5.as_ptr(), m.c4.as_ptr());
    let (b, p, q) = (5 * v, 2 * v, 2 * m.nx);
    let xc = x as *const f64;
    let (a1, a3, d, a5, a7) = (*s5.add(b), *s5.add(b + 1), *s5.add(b + 2), *s5.add(b + 3), *s5.add(b + 4));
    let mut s = F2::ld(r, p);
    s = msub(s, a3, xc, p - 2);
    s = msub(s, a5, xc, p + 2);
    s = msub(s, a1, xc, p - q);
    if *corner.add(v) != 0 {
        let c = 4 * v;
        let (a0, a2, a6, a8) = (*c4.add(c), *c4.add(c + 1), *c4.add(c + 2), *c4.add(c + 3));
        s = msub(s, a0, xc, p - q - 2);
        s = msub(s, a2, xc, p - q + 2);
        s = msub(s, a7, xc, p + q);
        s = msub(s, a6, xc, p + q - 2);
        s = msub(s, a8, xc, p + q + 2);
    } else {
        s = msub(s, a7, xc, p + q);
    }
    gs_set(x, p, s, d);
}

/// rows swept together in a Gauss-Seidel pass, each LAG nodes behind the one before it
const BAND: usize = 4;
const LAG: usize = 2;

/// The Gauss-Seidel sweep's rows jj0 .. jj0 + nb in its order (first to last, or back), each node by node in that
/// order. The rows go together as a wavefront, each LAG nodes behind the one before: a node then reads the values it
/// would in the plain order (its row's last node and the row before done, the row after not yet), so the same bits,
/// while the rows' steps, which do not depend on each other, overlap.
unsafe fn gs_band(m: &Mat, corner: *const u8, x: *mut f64, r: *const f64, fwd: bool, jj0: usize, nb: usize) {
    let (nx, ny) = (m.nx, m.ny);
    let mut rows = [0usize; BAND];
    let mut edge = [false; BAND];
    for k in 0..nb {
        let j = if fwd { jj0 + k } else { ny - 1 - jj0 - k };
        rows[k] = j;
        edge[k] = j == 0 || j + 1 == ny || nx < 3;
    }
    for t in 0..nx + LAG * (nb - 1) {
        for k in 0..nb {
            if t < LAG * k || t - LAG * k >= nx {
                continue;
            }
            let ii = t - LAG * k;
            let (i, j) = (if fwd { ii } else { nx - 1 - ii }, rows[k]);
            if edge[k] || i == 0 || i + 1 == nx {
                gs_edge(m, x, r, i, j);
            } else {
                gs_inner(m, corner, x, r, j * nx + i);
            }
        }
    }
}

/// a multigrid level: its matrix (level 0's is the solver's own), its corner flags as the multigrid was made, and but on
/// the coarsest each node's 4 prolongation weights (its parents follow from its place, see prolong_row; unused slots 0)
struct Level {
    mat: Mat,
    corner: Vec<u8>,
    x: Vec<f64>,
    b: Vec<f64>,
    r: Vec<f64>,
    pw: Vec<f64>,
}

/// Row j's residual r restricted onto the coarse right side cb: each node (where either axis is not 0) adds its weight
/// times its residual to each of its parents, in node order. A coarse node takes a row's terms from 3 nodes in a row
/// (2I - 1, 2I, 2I + 1), so its sum is kept in a register meanwhile: the same additions in the same order.
#[inline(always)]
unsafe fn restrict_row(cb: *mut f64, r: *const f64, pw: &[f64], nx: usize, j: usize) {
    let cx = (nx >> 1) + 1;
    let odd = j & 1 == 1;
    // the coarse row's node I (and with an odd row, the row above's)
    let (row, up) = (2 * (j >> 1) * cx, 2 * ((j >> 1) + 1) * cx);
    let mut acc = F2::ld(cb, row);
    let mut acc_n = if odd { F2::ld(cb, up) } else { F2::splat(0.0) };
    let w = pw.as_ptr();
    for i in 0..nx {
        let v = j * nx + i;
        let (rx, ry) = (*r.add(2 * v), *r.add(2 * v + 1));
        let live = truthy(rx) || truthy(ry);
        let rv = F2::ld(r, 2 * v);
        let s = 4 * v;
        if i & 1 == 0 {
            if live {
                acc = acc.add(F2::splat(*w.add(s)).mul(rv));
                if odd {
                    acc_n = acc_n.add(F2::splat(*w.add(s + 1)).mul(rv));
                }
            }
        } else {
            // parents I and I + 1 (slots: even row 0, 1; odd row SW 0, SE 1, NW 2, NE 3)
            let c = 2 * (i >> 1);
            if odd {
                if live {
                    acc = acc.add(F2::splat(*w.add(s)).mul(rv));
                    acc_n = acc_n.add(F2::splat(*w.add(s + 2)).mul(rv));
                }
                acc.st(cb, row + c);
                acc_n.st(cb, up + c);
                acc = F2::ld(cb, row + c + 2);
                acc_n = F2::ld(cb, up + c + 2);
                if live {
                    acc = acc.add(F2::splat(*w.add(s + 1)).mul(rv));
                    acc_n = acc_n.add(F2::splat(*w.add(s + 3)).mul(rv));
                }
            } else {
                if live {
                    acc = acc.add(F2::splat(*w.add(s)).mul(rv));
                }
                acc.st(cb, row + c);
                acc = F2::ld(cb, row + c + 2);
                if live {
                    acc = acc.add(F2::splat(*w.add(s + 1)).mul(rv));
                }
            }
        }
    }
    let c = 2 * ((nx - 1) >> 1) + if (nx - 1) & 1 == 1 { 2 } else { 0 };
    acc.st(cb, row + c);
    if odd {
        acc_n.st(cb, up + c);
    }
}

/// Row j of x plus the coarse x prolonged onto it: each node from its parents (by its place: 1 on both even, 4 on both odd
/// as SW, SE, NW, NE, else 2) in the order of their slots, from 0. Each node's own, so the even nodes go and then the odd.
#[inline(always)]
unsafe fn prolong_row(x: *mut f64, c: *const f64, pw: &[f64], nx: usize, j: usize) {
    let cx = (nx >> 1) + 1;
    let (row, up) = (2 * (j >> 1) * cx, 2 * ((j >> 1) + 1) * cx);
    let w = pw.as_ptr();
    let z = F2::splat(0.0);
    let odd = j & 1 == 1;
    let mut i = 0;
    while i < nx {
        let (v, ci) = (j * nx + i, 2 * (i >> 1));
        let s = if odd { madd(madd(z, *w.add(4 * v), c, row + ci), *w.add(4 * v + 1), c, up + ci) } else { madd(z, *w.add(4 * v), c, row + ci) };
        F2::ld(x, 2 * v).add(s).st(x, 2 * v);
        i += 2;
    }
    i = 1;
    while i < nx {
        let (v, ci) = (j * nx + i, 2 * (i >> 1));
        let s = if odd {
            madd(madd(madd(madd(z, *w.add(4 * v), c, row + ci), *w.add(4 * v + 1), c, row + ci + 2), *w.add(4 * v + 2), c, up + ci), *w.add(4 * v + 3), c, up + ci + 2)
        } else {
            madd(madd(z, *w.add(4 * v), c, row + ci), *w.add(4 * v + 1), c, row + ci + 2)
        };
        F2::ld(x, 2 * v).add(s).st(x, 2 * v);
        i += 2;
    }
}

/// The V-cycle's way down at a level: x from 0 by a Gauss-Seidel sweep forward on A x = b, its residual r, and r
/// restricted onto the coarse level's right side cb (from 0). Each row's residual and restriction come as soon as the
/// sweep has passed the row after it (the row's matrix still in cache); node for node the same as a pass of each after
/// the other, restricted in node order.
fn down(m: &Mat, corner: &[u8], x: &mut [f64], b: &[f64], r: &mut [f64], pw: &[f64], cb: &mut [f64]) {
    let (nx, ny, n) = (m.nx, m.ny, m.nx * m.ny);
    check(m, corner, &[x.len(), b.len(), r.len()]);
    assert!(pw.len() >= 4 * n && cb.len() >= 2 * ((nx >> 1) + 1) * ((ny >> 1) + 1));
    x.fill(0.0);
    cb.fill(0.0);
    let (xp, bp, rp, cp, cbp) = (x.as_mut_ptr(), b.as_ptr(), r.as_mut_ptr(), corner.as_ptr(), cb.as_mut_ptr());
    let mut done = 0;
    let mut jj0 = 0;
    let mut unused = F2::splat(0.0);
    unsafe {
        while jj0 < ny {
            let nb = BAND.min(ny - jj0);
            gs_band(m, cp, xp, bp, true, jj0, nb);
            jj0 += nb;
            let upto = if jj0 == ny { ny } else { jj0 - 1 };
            for j in done..upto {
                mul_row::<false>(m, cp, xp, rp, j, Some(bp), &mut unused);
                restrict_row(cbp, rp, pw, nx, j);
            }
            done = upto;
        }
    }
}

/// The V-cycle's way up at a level: the coarse level's x prolonged onto x, then a Gauss-Seidel sweep back. Rows are
/// prolonged just before the sweep reads them; each node's prolongation is its own, so the same as all first.
fn up(m: &Mat, corner: &[u8], x: &mut [f64], b: &[f64], pw: &[f64], cx: &[f64]) {
    let (nx, ny, n) = (m.nx, m.ny, m.nx * m.ny);
    check(m, corner, &[x.len(), b.len()]);
    assert!(pw.len() >= 4 * n && cx.len() >= 2 * ((nx >> 1) + 1) * ((ny >> 1) + 1));
    let (xp, bp, cp, cxp) = (x.as_mut_ptr(), b.as_ptr(), corner.as_ptr(), cx.as_ptr());
    // rows from `lo` up are prolonged
    let mut lo = ny;
    let mut jj0 = 0;
    unsafe {
        while jj0 < ny {
            let nb = BAND.min(ny - jj0);
            let need = (ny - jj0 - nb).saturating_sub(1);
            while lo > need {
                lo -= 1;
                prolong_row(xp, cxp, pw, nx, lo);
            }
            gs_band(m, cp, xp, bp, false, jj0, nb);
            jj0 += nb;
        }
    }
}

struct Multigrid {
    lev: Vec<Level>,
    /// the coarsest level's dense Cholesky factor, m by m
    m: usize,
    chol: Vec<f64>,
    yv: Vec<f64>,
}

fn multigrid(a0: &Mat) -> Multigrid {
    let mut lev: Vec<Level> = Vec::new();
    let mut next: Option<Mat> = None;
    loop {
        let own = next.take().unwrap_or_default();
        let a: &Mat = if lev.is_empty() { a0 } else { &own };
        let (nx, ny) = (a.nx, a.ny);
        let n = nx * ny;
        let corner = a.flags();
        let done = nx <= 5 && ny <= 5;
        let (cx, cy) = ((nx >> 1) + 1, (ny >> 1) + 1);
        let (mut c, mut pw) = (Vec::new(), Vec::new());
        if !done {
            c = vec![0.0f64; cx * cy * 9];
            // each node's coarse parents, for C below (the passes work them out from the node's place)
            let mut pc = vec![0u32; 4 * n];
            pw = vec![0.0f64; 4 * n];
            // the prolongation follows the matrix (black box multigrid, Dendy 1982), as the JavaScript's
            let at = |i: usize, j: usize, k: usize| a.get(j * nx + i, k);
            let line = |i: usize, j: usize, horiz: bool| -> (f64, f64) {
                if i >= nx || j >= ny {
                    return (0.0, 0.0);
                }
                let c = if horiz { at(i, j, 1) + at(i, j, 4) + at(i, j, 7) } else { at(i, j, 3) + at(i, j, 4) + at(i, j, 5) };
                let lo = if horiz { at(i, j, 0) + at(i, j, 3) + at(i, j, 6) } else { at(i, j, 0) + at(i, j, 1) + at(i, j, 2) };
                let hi = if horiz { at(i, j, 2) + at(i, j, 5) + at(i, j, 8) } else { at(i, j, 6) + at(i, j, 7) + at(i, j, 8) };
                if c > 1e-300 {
                    (-lo / c, -hi / c)
                } else {
                    (0.5, 0.5)
                }
            };
            for j in 0..ny {
                for i in 0..nx {
                    let v = j * nx + i;
                    let b = 4 * v;
                    let (oi, oj) = (i & 1, j & 1);
                    let base = ((j >> 1) * cx + (i >> 1)) as u32;
                    if oi == 0 && oj == 0 {
                        pc[b] = base;
                        pw[b] = 1.0;
                    } else if oi == 1 && oj == 0 {
                        let (w0, w1) = line(i, j, true);
                        (pc[b], pw[b], pc[b + 1], pw[b + 1]) = (base, w0, base + 1, w1);
                    } else if oi == 0 && oj == 1 {
                        let (w0, w1) = line(i, j, false);
                        (pc[b], pw[b], pc[b + 1], pw[b + 1]) = (base, w0, base + cx as u32, w1);
                    } else {
                        let c0 = at(i, j, 4);
                        let (w_s, w_n) = line(i - 1, j, false);
                        let (e_s, e_n) = line(i + 1, j, false);
                        let (s_w, s_e) = line(i, j - 1, true);
                        let (n_w, n_e) = line(i, j + 1, true);
                        let (aw, ae, as_, an) = (at(i, j, 3), at(i, j, 5), at(i, j, 1), at(i, j, 7));
                        let k = if c0 > 1e-300 { -1.0 / c0 } else { 0.0 };
                        (pc[b], pc[b + 1], pc[b + 2], pc[b + 3]) = (base, base + 1, base + cx as u32, base + cx as u32 + 1);
                        pw[b] = k * (at(i, j, 0) + aw * w_s + as_ * s_w);
                        pw[b + 1] = k * (at(i, j, 2) + ae * e_s + as_ * s_e);
                        pw[b + 2] = k * (at(i, j, 6) + aw * w_n + an * n_w);
                        pw[b + 3] = k * (at(i, j, 8) + ae * e_n + an * n_e);
                        if c0 <= 1e-300 {
                            for q in 0..4 {
                                pw[b + q] = 0.25;
                            }
                        }
                    }
                }
            }
            // C = P^T A P, summed in the JavaScript's order
            for v in 0..n {
                for k in 0..9 {
                    let av = a.get(v, k);
                    if !truthy(av) {
                        continue;
                    }
                    let w = v as isize + (k as isize / 3 - 1) * nx as isize + (k as isize % 3) - 1;
                    for p in 0..4 {
                        let wu = pw[4 * v + p] * av;
                        if !truthy(wu) {
                            continue;
                        }
                        let u = pc[4 * v + p] as isize;
                        let (ui, uj) = (u % cx as isize, u / cx as isize);
                        // a parent past the lattice's ends reads as undefined in the JavaScript: none
                        if w < 0 || w >= n as isize {
                            continue;
                        }
                        let w = w as usize;
                        for p2 in 0..4 {
                            let ww = pw[4 * w + p2];
                            if !truthy(ww) {
                                continue;
                            }
                            let u2 = pc[4 * w + p2] as isize;
                            let (i2, j2) = (u2 % cx as isize, u2 / cx as isize);
                            let at = u * 9 + (j2 - uj + 1) * 3 + (i2 - ui + 1);
                            if at >= 0 && (at as usize) < c.len() {
                                c[at as usize] += wu * ww;
                            }
                        }
                    }
                }
            }
        }
        lev.push(Level { mat: own, corner, x: vec![0.0; 2 * n], b: vec![0.0; 2 * n], r: vec![0.0; 2 * n], pw });
        if done {
            break;
        }
        next = Some(Mat::new(cx, cy, &c));
    }
    // the coarsest by a dense Cholesky factor
    let last = lev.len() - 1;
    let la: &Mat = if last == 0 { a0 } else { &lev[last].mat };
    let (lnx, lny) = (la.nx, la.ny);
    let m = lnx * lny;
    let mut mm = vec![0.0f64; m * m];
    for v in 0..m {
        for k in 0..9 {
            let i2 = (v % lnx) as isize + (k % 3) as isize - 1;
            let j2 = (v / lnx) as isize + (k / 3) as isize - 1;
            if i2 >= 0 && j2 >= 0 && (i2 as usize) < lnx && (j2 as usize) < lny {
                mm[v * m + j2 as usize * lnx + i2 as usize] += la.get(v, k);
            }
        }
    }
    let mut tr = 0.0;
    for i in 0..m {
        tr += mm[i * m + i];
    }
    for i in 0..m {
        mm[i * m + i] += (1e-9 * tr) / m as f64 + 1e-300;
    }
    for i in 0..m {
        for j in 0..=i {
            let mut s = mm[i * m + j];
            for k in 0..j {
                s -= mm[i * m + k] * mm[j * m + k];
            }
            // Math.max(s, 1e-300), NaN kept
            mm[i * m + j] = if i == j { (if s.is_nan() || s > 1e-300 { s } else { 1e-300 }).sqrt() } else { s / mm[j * m + j] };
        }
    }
    Multigrid { lev, m, chol: mm, yv: vec![0.0; m] }
}

impl Multigrid {
    fn dense(m: usize, chol: &[f64], yv: &mut [f64], b: &[f64], x: &mut [f64]) {
        for a in 0..2 {
            for i in 0..m {
                let mut s = b[2 * i + a];
                for k in 0..i {
                    s -= chol[i * m + k] * yv[k];
                }
                yv[i] = s / chol[i * m + i];
            }
            for i in (0..m).rev() {
                let mut s = yv[i];
                for k in i + 1..m {
                    s -= chol[k * m + i] * x[2 * k + a];
                }
                x[2 * i + a] = s / chol[i * m + i];
            }
        }
    }

    /// one V-cycle as a preconditioner, from r (level 0's right side; its matrix is `a0`): z is level 0's x after it
    fn apply(&mut self, a0: &Mat, r: &[f64]) {
        let last = self.lev.len() - 1;
        for d in 0..last {
            let (fine, coarse) = self.lev.split_at_mut(d + 1);
            let Level { mat, corner, x, b, r: fr, pw } = &mut fine[d];
            let (m, rhs): (&Mat, &[f64]) = if d == 0 { (a0, r) } else { (mat, b) };
            down(m, corner, x, rhs, fr, pw, &mut coarse[0].b);
        }
        {
            let l = &mut self.lev[last];
            let rhs: &[f64] = if last == 0 { r } else { &l.b };
            Multigrid::dense(self.m, &self.chol, &mut self.yv, rhs, &mut l.x);
        }
        for d in (0..last).rev() {
            let (fine, coarse) = self.lev.split_at_mut(d + 1);
            let Level { mat, corner, x, b, pw, .. } = &mut fine[d];
            let (m, rhs): (&Mat, &[f64]) = if d == 0 { (a0, r) } else { (mat, b) };
            up(m, corner, x, rhs, pw, &coarse[0].x);
        }
    }
}

fn dot(u: &[f64], w: &[f64]) -> F2 {
    assert_eq!(u.len(), w.len());
    let mut s = F2::splat(0.0);
    unsafe {
        for i in (0..u.len()).step_by(2) {
            s = s.add(F2::ld(u.as_ptr(), i).mul(F2::ld(w.as_ptr(), i)));
        }
    }
    s
}

/// The carry's solver: the matrix (the caller's carryMatrix, copied in), its multigrid, and conjugate gradients on it.
#[wasm_bindgen]
pub struct CarrySolver {
    /// the matrix, its corner flags as it first was (a station's reweighting only scales its stencil)
    a: Mat,
    mg: Option<Multigrid>,
}

#[wasm_bindgen]
impl CarrySolver {
    #[wasm_bindgen(constructor)]
    pub fn new(nx: u32, ny: u32, a: Vec<f64>) -> CarrySolver {
        CarrySolver { a: Mat::new(nx as usize, ny as usize, &a), mg: None }
    }

    /// the matrix's entries `at` (node times 9 plus slot) set to `v` (the caller changed its own copy)
    pub fn set(&mut self, at: &[u32], v: &[f64]) {
        for (&i, &x) in at.iter().zip(v) {
            self.a.set(i as usize, x);
        }
    }

    /// the multigrid made (again) from the matrix as it is now
    pub fn multigrid(&mut self) {
        self.mg = None;
        self.mg = Some(multigrid(&self.a));
    }

    /// conjugate gradients on A x = b from x for each axis on (`on_x`, `on_y`), preconditioned by the multigrid, to
    /// residual over right side under `tol` or `max_it` iterations; each axis's iterations. An axis settled or off is
    /// left as it is while the other goes on.
    pub fn solve(&mut self, b: &[f64], x: &mut [f64], tol: f64, max_it: u32, on_x: bool, on_y: bool) -> Vec<u32> {
        let m = x.len();
        assert!(m == 2 * self.a.nx * self.a.ny && b.len() == m);
        if self.mg.is_none() {
            self.multigrid();
        }
        let a = &self.a;
        let mg = self.mg.as_mut().unwrap();
        let (mut r, mut p, mut q) = (vec![0.0f64; m], vec![0.0f64; m], vec![0.0f64; m]);
        let mut it = [0u32, 0u32];
        let mut go = [on_x && max_it > 0, on_y && max_it > 0];
        mul9::<false>(a, &a.corner, x, &mut q);
        let mut bn2 = F2::splat(0.0);
        unsafe {
            for i in (0..m).step_by(2) {
                let bv = F2::ld(b.as_ptr(), i);
                bv.sub(F2::ld(q.as_ptr(), i)).st(r.as_mut_ptr(), i);
                bn2 = bn2.add(bv.mul(bv));
            }
        }
        let or1 = |s: f64| if truthy(s) { s } else { 1.0 };
        let bn = [or1(bn2.lo().sqrt()), or1(bn2.hi().sqrt())];
        mg.apply(a, &r);
        p.copy_from_slice(&mg.lev[0].x);
        let rz0 = dot(&r, &mg.lev[0].x);
        let mut rz = [rz0.lo(), rz0.hi()];
        while go[0] || go[1] {
            let pq2 = mul9::<true>(a, &a.corner, &p, &mut q);
            let pq = [pq2.lo(), pq2.hi()];
            // the axes' steps: both lanes at once where both go on, else the one alone (the lanes never mix)
            let mut al = [f64::NAN; 2];
            for ax in 0..2 {
                if !go[ax] {
                    continue;
                }
                if !(pq[ax] > 0.0) {
                    go[ax] = false;
                    continue;
                }
                al[ax] = rz[ax] / pq[ax];
            }
            let mut rn = [0.0f64; 2];
            if go[0] && go[1] {
                let alv = F2::new(al[0], al[1]);
                let mut s = F2::splat(0.0);
                unsafe {
                    let (xp, rp, pp, qp) = (x.as_mut_ptr(), r.as_mut_ptr(), p.as_ptr(), q.as_ptr());
                    for i in (0..m).step_by(2) {
                        F2::ld(xp, i).add(alv.mul(F2::ld(pp, i))).st(xp, i);
                        let rv = F2::ld(rp, i).sub(alv.mul(F2::ld(qp, i)));
                        rv.st(rp, i);
                        s = s.add(rv.mul(rv));
                    }
                }
                rn = [s.lo(), s.hi()];
            } else {
                for ax in 0..2 {
                    if !go[ax] {
                        continue;
                    }
                    let (alx, mut s) = (al[ax], 0.0);
                    for i in (ax..m).step_by(2) {
                        x[i] += alx * p[i];
                        r[i] -= alx * q[i];
                        s += r[i] * r[i];
                    }
                    rn[ax] = s;
                }
            }
            for ax in 0..2 {
                if go[ax] && rn[ax].sqrt() / bn[ax] < tol {
                    it[ax] += 1;
                    go[ax] = false;
                }
            }
            if !go[0] && !go[1] {
                break;
            }
            mg.apply(a, &r);
            let z = &mg.lev[0].x;
            let rz2v = dot(&r, z);
            let rz2 = [rz2v.lo(), rz2v.hi()];
            let mut be = [f64::NAN; 2];
            for ax in 0..2 {
                if go[ax] {
                    be[ax] = rz2[ax] / rz[ax];
                    rz[ax] = rz2[ax];
                }
            }
            if go[0] && go[1] {
                let bev = F2::new(be[0], be[1]);
                unsafe {
                    let (pp, zp) = (p.as_mut_ptr(), z.as_ptr());
                    for i in (0..m).step_by(2) {
                        F2::ld(zp, i).add(bev.mul(F2::ld(pp, i))).st(pp, i);
                    }
                }
            } else {
                for ax in 0..2 {
                    if go[ax] {
                        for i in (ax..m).step_by(2) {
                            p[i] = z[i] + be[ax] * p[i];
                        }
                    }
                }
            }
            for ax in 0..2 {
                if go[ax] {
                    it[ax] += 1;
                    if it[ax] >= max_it {
                        go[ax] = false;
                    }
                }
            }
        }
        vec![it[0], it[1]]
    }
}

#[inline]
fn lsqr_norm(v: &[f64]) -> f64 {
    let mut s = 0.0;
    for &x in v {
        s += x * x;
    }
    s.sqrt()
}

/// Sparse least squares (app/src/diagram/lsqr.ts, T-2589): CSR matrix A (`start`, `col`, `val`),
/// right side `b`, `n` columns, start `x0`, at most `iters` iterations. Every float operation and
/// its order matches `lsqr.ts`, so the result is bit-for-bit identical.
#[wasm_bindgen]
pub fn lsqr_solve(
    start: &[i32],
    col: &[i32],
    val: &[f64],
    b: &[f64],
    n: u32,
    x0: &[f64],
    iters: u32,
    atol: f64,
    btol: f64,
) -> Vec<f64> {
    let m = b.len();
    let n = n as usize;
    assert_eq!(start.len(), m + 1);
    let nnz = start[m] as usize;
    assert!(nnz <= col.len() && nnz <= val.len());
    assert_eq!(x0.len(), n);
    for &s in start {
        assert!(s >= 0 && (s as usize) <= nnz);
    }
    for &c in &col[..nnz] {
        assert!(c >= 0 && (c as usize) < n);
    }

    let mut x = x0.to_vec();
    let bnorm = lsqr_norm(b);
    let mut u = vec![0.0f64; m];
    let mut v = vec![0.0f64; n];
    let mut w = vec![0.0f64; n];

    unsafe {
        let sp = start.as_ptr();
        let cp = col.as_ptr();
        let vp = val.as_ptr();
        let bp = b.as_ptr();
        let xp = x.as_mut_ptr();
        let up = u.as_mut_ptr();
        let v_ptr = v.as_mut_ptr();

        for r in 0..m {
            let mut s = 0.0;
            let a = *sp.add(r) as usize;
            let e = *sp.add(r + 1) as usize;
            for k in a..e {
                s += *vp.add(k) * *xp.add(*cp.add(k) as usize);
            }
            *up.add(r) = *bp.add(r) - s;
        }
        let mut beta = lsqr_norm(&u);
        if beta == 0.0 {
            return x;
        }
        for r in 0..m {
            *up.add(r) /= beta;
        }
        for r in 0..m {
            let ur = *up.add(r);
            if ur == 0.0 {
                continue;
            }
            let a = *sp.add(r) as usize;
            let e = *sp.add(r + 1) as usize;
            for k in a..e {
                *v_ptr.add(*cp.add(k) as usize) += *vp.add(k) * ur;
            }
        }
        let mut alpha = lsqr_norm(&v);
        if alpha == 0.0 {
            return x;
        }
        let wp = w.as_mut_ptr();
        for i in 0..n {
            let vi = *v_ptr.add(i) / alpha;
            *v_ptr.add(i) = vi;
            *wp.add(i) = vi;
        }

        // CSR transpose gathered by column, preserving row order
        let mut cs = vec![0u32; n + 1];
        for k in 0..nnz {
            cs[*cp.add(k) as usize + 1] += 1;
        }
        for i in 0..n {
            cs[i + 1] += cs[i];
        }
        let mut at = vec![0u32; nnz];
        let mut av = vec![0.0f64; nnz];
        {
            let mut fill = cs[..n].to_vec();
            let fp = fill.as_mut_ptr();
            let atp = at.as_mut_ptr();
            let avp = av.as_mut_ptr();
            for r in 0..m {
                let a = *sp.add(r) as usize;
                let e = *sp.add(r + 1) as usize;
                for k in a..e {
                    let c = *cp.add(k) as usize;
                    let p = *fp.add(c) as usize;
                    *fp.add(c) = (p + 1) as u32;
                    *atp.add(p) = r as u32;
                    *avp.add(p) = *vp.add(k);
                }
            }
        }

        let csp = cs.as_ptr();
        let atp = at.as_ptr();
        let avp = av.as_ptr();
        let mut rhobar = alpha;
        let mut phibar = beta;
        let mut anorm = 0.0f64;

        for _it in 0..iters {
            let mut ss = 0.0;
            for r in 0..m {
                let mut s = 0.0;
                let a = *sp.add(r) as usize;
                let e = *sp.add(r + 1) as usize;
                for k in a..e {
                    s += *vp.add(k) * *v_ptr.add(*cp.add(k) as usize);
                }
                let ur = s - alpha * *up.add(r);
                *up.add(r) = ur;
                ss += ur * ur;
            }
            beta = ss.sqrt();
            if beta > 0.0 {
                for r in 0..m {
                    *up.add(r) /= beta;
                }
            }
            anorm = (anorm * anorm + alpha * alpha + beta * beta).sqrt();
            ss = 0.0;
            for i in 0..n {
                let mut s = 0.0;
                let a = *csp.add(i) as usize;
                let e = *csp.add(i + 1) as usize;
                for k in a..e {
                    s += *avp.add(k) * *up.add(*atp.add(k) as usize);
                }
                let vi = s - beta * *v_ptr.add(i);
                *v_ptr.add(i) = vi;
                ss += vi * vi;
            }
            alpha = ss.sqrt();
            let rho = (rhobar * rhobar + beta * beta).sqrt();
            let c = rhobar / rho;
            let s = beta / rho;
            let theta = s * alpha;
            rhobar = -c * alpha;
            let phi = c * phibar;
            phibar = s * phibar;
            let t1 = phi / rho;
            let t2 = -theta / rho;
            let mut xs = 0.0;
            for i in 0..n {
                if alpha > 0.0 {
                    *v_ptr.add(i) /= alpha;
                }
                let xi = *xp.add(i) + t1 * *wp.add(i);
                *xp.add(i) = xi;
                *wp.add(i) = *v_ptr.add(i) + t2 * *wp.add(i);
                xs += xi * xi;
            }
            let xnorm = xs.sqrt();
            let rnorm = phibar;
            let arnorm = alpha * c.abs() * phibar;
            if rnorm <= btol * bnorm + atol * anorm * xnorm {
                break;
            }
            if anorm * rnorm > 0.0 && arnorm / (anorm * rnorm) <= atol {
                break;
            }
        }
    }
    x
}

/// Separation sweeps (app/src/diagram/layout.ts `separate`, T-2589): holds the fixed terms once
/// across all rounds and runs Hildreth or projection sweeps in WASM, bit-for-bit identical to JS.
#[wasm_bindgen]
pub struct SepSolver {
    fn_rows: usize,
    f_start: Vec<i32>,
    f_idx: Vec<i32>,
    f_c: Vec<f64>,
    f_t: Vec<f64>,
    f_eq: Vec<u8>,
    f_n2: Vec<f64>,
    f_sq: Vec<f64>,
    f_mu: Vec<f64>,
    f_cap: Vec<f64>,
    f_hm: Vec<f64>,
    hild_cap: f64,
    live_hm: Vec<f64>,
}

fn check_sep_rows(n: usize, start: &[i32], idx: &[i32], c: &[f64], t: &[f64], eq: &[u8], n2: &[f64], sq: &[f64], mu: &[f64], x_len: usize) {
    assert_eq!(start.len(), n + 1);
    let nnz = start[n] as usize;
    assert!(nnz <= idx.len() && nnz <= c.len());
    assert!(t.len() >= n && eq.len() >= n && n2.len() >= n && sq.len() >= n && mu.len() >= n);
    for &s in start {
        assert!(s >= 0 && (s as usize) <= nnz);
    }
    for &i in &idx[..nnz] {
        assert!(i >= 0 && (i as usize) < x_len);
    }
}

#[inline(always)]
unsafe fn hild_sweep_raw(
    xp: *mut f64,
    n: usize,
    start: *const i32,
    idx: *const i32,
    c: *const f64,
    t: *const f64,
    eq: *const u8,
    n2: *const f64,
    sq: *const f64,
    mu: *mut f64,
    hm: *const f64,
) -> f64 {
    let mut worst = 0.0f64;
    for r in 0..n {
        let a = *start.add(r) as usize;
        let b = *start.add(r + 1) as usize;
        let nr = *n2.add(r);
        let mr = *mu.add(r);
        let mut cz = mr * nr;
        for k in a..b {
            cz += *c.add(k) * *xp.add(*idx.add(k) as usize);
        }
        let m = *hm.add(r);
        let lo = if *eq.add(r) != 0 { -m } else { 0.0 };
        let raw = (*t.add(r) - cz) / nr;
        let l1 = if raw > lo { raw } else { lo };
        let l = if l1 < m { l1 } else { m };
        let step = mr + l;
        if step == 0.0 {
            continue;
        }
        let w = step.abs() * *sq.add(r);
        if w > worst {
            worst = w;
        }
        for k in a..b {
            let p = *idx.add(k) as usize;
            *xp.add(p) += step * *c.add(k);
        }
        *mu.add(r) = -l;
    }
    worst
}

#[inline(always)]
unsafe fn project_sweep_raw(
    xp: *mut f64,
    n: usize,
    start: *const i32,
    idx: *const i32,
    c: *const f64,
    t: *const f64,
    eq: *const u8,
    n2: *const f64,
    sq: *const f64,
    mu: *mut f64,
    cap: *const f64,
) -> f64 {
    let mut worst = 0.0f64;
    for r in 0..n {
        let a = *start.add(r) as usize;
        let b = *start.add(r + 1) as usize;
        let mut v = -*t.add(r);
        for k in a..b {
            v += *c.add(k) * *xp.add(*idx.add(k) as usize);
        }
        if if *eq.add(r) != 0 { v.abs() < 1e-12 } else { v >= 0.0 } {
            continue;
        }
        let mut l = v / *n2.add(r);
        let cr = *cap.add(r);
        if cr < f64::INFINITY {
            let bound = -cr / *sq.add(r) - *mu.add(r);
            if bound > l {
                l = bound;
            }
            if l >= 0.0 {
                continue;
            }
            *mu.add(r) += l;
        }
        let w = l.abs();
        if w > worst {
            worst = w;
        }
        for k in a..b {
            let p = *idx.add(k) as usize;
            *xp.add(p) -= l * *c.add(k);
        }
    }
    worst
}

#[wasm_bindgen]
impl SepSolver {
    #[wasm_bindgen(constructor)]
    pub fn new(
        start: Vec<i32>,
        idx: Vec<i32>,
        c: Vec<f64>,
        t: Vec<f64>,
        eq: Vec<u8>,
        n2: Vec<f64>,
        sq: Vec<f64>,
        mu: Vec<f64>,
        cap: Vec<f64>,
        hild_cap: f64,
        nv: u32,
    ) -> SepSolver {
        let n = t.len();
        check_sep_rows(n, &start, &idx, &c, &t, &eq, &n2, &sq, &mu, nv as usize);
        assert!(cap.len() >= n);
        let f_hm = sq.iter().map(|&s| hild_cap / s).collect();
        SepSolver {
            fn_rows: n,
            f_start: start,
            f_idx: idx,
            f_c: c,
            f_t: t,
            f_eq: eq,
            f_n2: n2,
            f_sq: sq,
            f_mu: mu,
            f_cap: cap,
            f_hm,
            hild_cap,
            live_hm: Vec::new(),
        }
    }

    /// Subtracts the fixed terms' accumulated dual corrections from `x`: `X[idx[k]] -= mu[r] * c[k]`.
    pub fn apply_fixed_mu(&self, x: &mut [f64]) {
        let xp = x.as_mut_ptr();
        let n = self.fn_rows;
        unsafe {
            let sp = self.f_start.as_ptr();
            let ip = self.f_idx.as_ptr();
            let cp = self.f_c.as_ptr();
            let mp = self.f_mu.as_ptr();
            for r in 0..n {
                let mr = *mp.add(r);
                if mr != 0.0 {
                    let a = *sp.add(r) as usize;
                    let b = *sp.add(r + 1) as usize;
                    for k in a..b {
                        let p = *ip.add(k) as usize;
                        *xp.add(p) -= mr * *cp.add(k);
                    }
                }
            }
        }
    }

    pub fn settle_hild(
        &mut self,
        x: &mut [f64],
        l_start: &[i32],
        l_idx: &[i32],
        l_c: &[f64],
        l_t: &[f64],
        l_eq: &[u8],
        l_n2: &[f64],
        l_sq: &[f64],
        l_mu: &mut [f64],
        sweeps: u32,
        fix_repeat: u32,
        tol: f64,
    ) {
        let ln = l_t.len();
        check_sep_rows(ln, l_start, l_idx, l_c, l_t, l_eq, l_n2, l_sq, l_mu, x.len());
        self.live_hm.clear();
        self.live_hm.reserve(ln);
        for &s in &l_sq[..ln] {
            self.live_hm.push(self.hild_cap / s);
        }
        let xp = x.as_mut_ptr();
        unsafe {
            for _ in 0..sweeps {
                let mut w = hild_sweep_raw(
                    xp, ln, l_start.as_ptr(), l_idx.as_ptr(), l_c.as_ptr(), l_t.as_ptr(),
                    l_eq.as_ptr(), l_n2.as_ptr(), l_sq.as_ptr(), l_mu.as_mut_ptr(), self.live_hm.as_ptr(),
                );
                for _ in 0..fix_repeat {
                    let wf = hild_sweep_raw(
                        xp, self.fn_rows, self.f_start.as_ptr(), self.f_idx.as_ptr(), self.f_c.as_ptr(),
                        self.f_t.as_ptr(), self.f_eq.as_ptr(), self.f_n2.as_ptr(), self.f_sq.as_ptr(),
                        self.f_mu.as_mut_ptr(), self.f_hm.as_ptr(),
                    );
                    if wf > w {
                        w = wf;
                    }
                    if wf < tol {
                        break;
                    }
                }
                if w < tol {
                    break;
                }
            }
        }
    }

    pub fn settle_project(
        &mut self,
        x: &mut [f64],
        l_start: &[i32],
        l_idx: &[i32],
        l_c: &[f64],
        l_t: &[f64],
        l_eq: &[u8],
        l_n2: &[f64],
        l_sq: &[f64],
        l_mu: &mut [f64],
        l_cap: &[f64],
        sweeps: u32,
        fix_repeat: u32,
        tol: f64,
    ) {
        let ln = l_t.len();
        check_sep_rows(ln, l_start, l_idx, l_c, l_t, l_eq, l_n2, l_sq, l_mu, x.len());
        assert!(l_cap.len() >= ln);
        let xp = x.as_mut_ptr();
        unsafe {
            for _ in 0..sweeps {
                let mut w = project_sweep_raw(
                    xp, ln, l_start.as_ptr(), l_idx.as_ptr(), l_c.as_ptr(), l_t.as_ptr(),
                    l_eq.as_ptr(), l_n2.as_ptr(), l_sq.as_ptr(), l_mu.as_mut_ptr(), l_cap.as_ptr(),
                );
                for _ in 0..fix_repeat {
                    let wf = project_sweep_raw(
                        xp, self.fn_rows, self.f_start.as_ptr(), self.f_idx.as_ptr(), self.f_c.as_ptr(),
                        self.f_t.as_ptr(), self.f_eq.as_ptr(), self.f_n2.as_ptr(), self.f_sq.as_ptr(),
                        self.f_mu.as_mut_ptr(), self.f_cap.as_ptr(),
                    );
                    if wf > w {
                        w = wf;
                    }
                    if wf < tol {
                        break;
                    }
                }
                if w < tol {
                    break;
                }
            }
        }
    }
}

// ---- Sheet map grid operations (app/src/diagram/waterReal.ts, sheetLines.ts, sheetThin.ts, T-2589)

trait GridCell: Copy + Eq {
    fn to_u16(self) -> u16;
    fn from_u16(v: u16) -> Self;
}

impl GridCell for u8 {
    #[inline(always)]
    fn to_u16(self) -> u16 {
        self as u16
    }
    #[inline(always)]
    fn from_u16(v: u16) -> Self {
        v as u8
    }
}

impl GridCell for u16 {
    #[inline(always)]
    fn to_u16(self) -> u16 {
        self
    }
    #[inline(always)]
    fn from_u16(v: u16) -> Self {
        v
    }
}

/// Chamfer distance transform (3 cardinal, 4 diagonal), matching `waterReal.ts::chamfer`.
fn chamfer_impl(src: &[u8], w: usize, h: usize, from1: bool, cap: u16) -> Vec<u16> {
    let n = w * h;
    assert!(src.len() >= n);
    let mut d = vec![0u16; n];
    if n == 0 {
        return d;
    }
    let cap32 = cap as u32;
    let dp = d.as_mut_ptr();
    let sp = src.as_ptr();
    unsafe {
        if from1 {
            for c in 0..n {
                *dp.add(c) = if *sp.add(c) != 0 { 0 } else { cap };
            }
        } else {
            for c in 0..n {
                *dp.add(c) = if *sp.add(c) == 0 { 0 } else { cap };
            }
        }
        // forward pass: row 0
        for i in 1..w {
            let mut v = *dp.add(i) as u32;
            if v == 0 {
                continue;
            }
            let t = *dp.add(i - 1) as u32 + 3;
            if t < v {
                v = t;
            }
            *dp.add(i) = if v < cap32 { v as u16 } else { cap };
        }
        // forward pass: rows 1..h
        for j in 1..h {
            let row = j * w;
            let prev = row - w;
            let end = row + w - 1;
            {
                let mut v = *dp.add(row) as u32;
                if v != 0 {
                    let mut t = *dp.add(prev) as u32 + 3;
                    if t < v {
                        v = t;
                    }
                    if w > 1 {
                        t = *dp.add(prev + 1) as u32 + 4;
                        if t < v {
                            v = t;
                        }
                    }
                    *dp.add(row) = if v < cap32 { v as u16 } else { cap };
                }
            }
            for c in (row + 1)..end {
                let mut v = *dp.add(c) as u32;
                if v == 0 {
                    continue;
                }
                let mut t = *dp.add(c - 1) as u32 + 3;
                if t < v {
                    v = t;
                }
                t = *dp.add(c - w) as u32 + 3;
                if t < v {
                    v = t;
                }
                t = *dp.add(c - w - 1) as u32 + 4;
                if t < v {
                    v = t;
                }
                t = *dp.add(c - w + 1) as u32 + 4;
                if t < v {
                    v = t;
                }
                *dp.add(c) = if v < cap32 { v as u16 } else { cap };
            }
            if w > 1 {
                let mut v = *dp.add(end) as u32;
                if v != 0 {
                    let mut t = *dp.add(end - 1) as u32 + 3;
                    if t < v {
                        v = t;
                    }
                    t = *dp.add(end - w) as u32 + 3;
                    if t < v {
                        v = t;
                    }
                    t = *dp.add(end - w - 1) as u32 + 4;
                    if t < v {
                        v = t;
                    }
                    *dp.add(end) = if v < cap32 { v as u16 } else { cap };
                }
            }
        }
        // backward pass: last row
        let last_row = (h - 1) * w;
        if w > 1 {
            let mut i = w - 2;
            loop {
                let c = last_row + i;
                let v = *dp.add(c) as u32;
                if v != 0 {
                    let t = *dp.add(c + 1) as u32 + 3;
                    if t < v {
                        *dp.add(c) = t as u16;
                    }
                }
                if i == 0 {
                    break;
                }
                i -= 1;
            }
        }
        // backward pass: rows h-2..0
        if h > 1 {
            let mut j = h - 2;
            loop {
                let row = j * w;
                let end = row + w - 1;
                {
                    let mut v = *dp.add(end) as u32;
                    if v != 0 {
                        let mut t = *dp.add(end + w) as u32 + 3;
                        if t < v {
                            v = t;
                        }
                        if w > 1 {
                            t = *dp.add(end + w - 1) as u32 + 4;
                            if t < v {
                                v = t;
                            }
                        }
                        *dp.add(end) = v as u16;
                    }
                }
                if w > 2 {
                    let mut c = end - 1;
                    while c > row {
                        let mut v = *dp.add(c) as u32;
                        if v != 0 {
                            let mut t = *dp.add(c + 1) as u32 + 3;
                            if t < v {
                                v = t;
                            }
                            t = *dp.add(c + w) as u32 + 3;
                            if t < v {
                                v = t;
                            }
                            t = *dp.add(c + w + 1) as u32 + 4;
                            if t < v {
                                v = t;
                            }
                            t = *dp.add(c + w - 1) as u32 + 4;
                            if t < v {
                                v = t;
                            }
                            *dp.add(c) = v as u16;
                        }
                        c -= 1;
                    }
                }
                if w > 1 {
                    let mut v = *dp.add(row) as u32;
                    if v != 0 {
                        let mut t = *dp.add(row + 1) as u32 + 3;
                        if t < v {
                            v = t;
                        }
                        t = *dp.add(row + w) as u32 + 3;
                        if t < v {
                            v = t;
                        }
                        t = *dp.add(row + w + 1) as u32 + 4;
                        if t < v {
                            v = t;
                        }
                        *dp.add(row) = v as u16;
                    }
                }
                if j == 0 {
                    break;
                }
                j -= 1;
            }
        }
    }
    d
}

#[wasm_bindgen]
pub fn chamfer_wasm(src: &[u8], w: u32, h: u32, from1: bool, cap: u16) -> Vec<u16> {
    chamfer_impl(src, w as usize, h as usize, from1, cap)
}

#[allow(clippy::too_many_arguments)]
fn rasterize_grid_impl<T: GridCell>(
    gw: usize,
    gh: usize,
    x0: f64,
    y0: f64,
    h: f64,
    rx: &[f64],
    ry: &[f64],
    qx0: f64,
    qy0: f64,
    hd: f64,
    gw_d: usize,
    gh_d: usize,
    out_val: u16,
    noz_val: u16,
    rx0: f64,
    ry0: f64,
    rr: f64,
    rw: usize,
    rh: usize,
    row_start: &[i32],
    run_a: &[i32],
    run_b: &[i32],
    mass: &[i32],
    dropped: &[u8],
    zs_at: &[i32],
    zs_a: &[f64],
    zs_b: &[f64],
    zs_z: &[i32],
    tw: usize,
    th: usize,
    tc: f64,
    t_lim: u16,
    d_t: &[u16],
    d: &mut [T],
    dm: &mut [i32],
    near_t: &mut [u8],
) {
    let n_lat = gw * gh;
    let nc = gw_d * gh_d;
    assert!(rx.len() >= n_lat && ry.len() >= n_lat);
    assert!(d.len() >= nc && dm.len() >= nc && near_t.len() >= nc);
    assert!(row_start.len() > rh && zs_at.len() > rh);
    assert!(d_t.len() >= tw * th);
    let rx1 = rx0 + (rw as f64) * rr;
    let ry1 = ry0 + (rh as f64) * rr;
    let out_t = T::from_u16(out_val);
    let noz_t = T::from_u16(noz_val);
    let zero_t = T::from_u16(0);
    let inv_rr = 1.0 / rr;
    let inv_hd = 1.0 / hd;
    let inv_tc = 1.0 / tc;
    let dropped_len = dropped.len();
    let rw_i = rw as isize;
    let rh_i = rh as isize;
    let tw_i = tw as isize;
    let th_i = th as isize;
    let gw_d_i = gw_d as isize;
    let gh_d_i = gh_d as isize;

    for j in 0..gh.saturating_sub(1) {
        let py0 = y0 + (j as f64) * h;
        let py1 = py0 + h;
        for i in 0..gw.saturating_sub(1) {
            let a = j * gw + i;
            let px0 = x0 + (i as f64) * h;
            let px1 = px0 + h;
            for t in 0..2 {
                let p = a;
                let q = if t != 0 { a + gw + 1 } else { a + 1 };
                let r = if t != 0 { a + gw } else { a + gw + 1 };
                let x1 = rx[p];
                let y1 = ry[p];
                let x2 = rx[q];
                let y2 = ry[q];
                let x3 = rx[r];
                let y3 = ry[r];
                let det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3);
                if det.abs() < 1e-12 {
                    continue;
                }
                let min_x = x1.min(x2).min(x3);
                let max_x = x1.max(x2).max(x3);
                let min_y = y1.min(y2).min(y3);
                let max_y = y1.max(y2).max(y3);
                let c0 = (((min_x - qx0) * inv_hd).floor() as isize).max(0);
                let c1 = (((max_x - qx0) * inv_hd).ceil() as isize).min(gw_d_i - 1);
                let r0 = (((min_y - qy0) * inv_hd).floor() as isize).max(0);
                let r1 = (((max_y - qy0) * inv_hd).ceil() as isize).min(gh_d_i - 1);
                if c0 > c1 || r0 > r1 {
                    continue;
                }
                let pxr = px0;
                let pyr = py0;
                let qxr = px1;
                let qyr = if t != 0 { py1 } else { py0 };
                let sxr = if t != 0 { px0 } else { px1 };
                let syr = py1;
                let inv_det = 1.0 / det;
                let l1x = (y2 - y3) * inv_det;
                let l2x = (y3 - y1) * inv_det;
                let l1y = (x3 - x2) * inv_det;
                let l2y = (x1 - x3) * inv_det;
                for gj in (r0 as usize)..=(r1 as usize) {
                    let y_pos = qy0 + (gj as f64 + 0.5) * hd;
                    let dy3 = y_pos - y3;
                    let b1 = l1y * dy3;
                    let b2 = l2y * dy3;
                    let row = gj * gw_d;
                    for gi in (c0 as usize)..=(c1 as usize) {
                        let dx3 = qx0 + (gi as f64 + 0.5) * hd - x3;
                        let l1 = l1x * dx3 + b1;
                        let l2 = l2x * dx3 + b2;
                        let l3 = 1.0 - l1 - l2;
                        if l1 < -1e-9 || l2 < -1e-9 || l3 < -1e-9 {
                            continue;
                        }
                        let c = row + gi;
                        let ux = l1 * pxr + l2 * qxr + l3 * sxr;
                        let uy = l1 * pyr + l2 * qyr + l3 * syr;
                        // massAt(R, ux, uy)
                        let mi = ((ux - rx0) * inv_rr).floor() as isize;
                        let mj = ((uy - ry0) * inv_rr).floor() as isize;
                        let mut m = 0i32;
                        if mi >= 0 && mj >= 0 && mi < rw_i && mj < rh_i {
                            let mju = mj as usize;
                            let mi32 = mi as i32;
                            let mut lo = row_start[mju];
                            let mut hi = row_start[mju + 1] - 1;
                            while lo <= hi {
                                let mid = (lo + hi) >> 1;
                                let midu = mid as usize;
                                if run_b[midu] <= mi32 {
                                    lo = mid + 1;
                                } else if run_a[midu] > mi32 {
                                    hi = mid - 1;
                                } else {
                                    m = mass[midu] + 1;
                                    break;
                                }
                            }
                        }
                        dm[c] = m;
                        let dc = if ux < rx0 || uy < ry0 || ux >= rx1 || uy >= ry1 {
                            out_t
                        } else if m == 0 || (((m - 1) as usize) < dropped_len && dropped[(m - 1) as usize] != 0) {
                            zero_t
                        } else if mj < 0 || mj >= rh_i {
                            noz_t
                        } else {
                            let mju = mj as usize;
                            let mut found = noz_t;
                            let k0 = zs_at[mju] as usize;
                            let k1 = zs_at[mju + 1] as usize;
                            for k in k0..k1 {
                                if ux >= zs_a[k] && ux < zs_b[k] {
                                    found = T::from_u16((zs_z[k] + 1) as u16);
                                    break;
                                }
                            }
                            found
                        };
                        d[c] = dc;
                        let ti = ((ux - x0) * inv_tc).floor() as isize;
                        let tj = ((uy - y0) * inv_tc).floor() as isize;
                        near_t[c] = if ti >= 0
                            && tj >= 0
                            && ti < tw_i
                            && tj < th_i
                            && d_t[(tj as usize) * tw + (ti as usize)] <= t_lim
                        {
                            1
                        } else {
                            0
                        };
                    }
                }
            }
        }
    }
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn rasterize_grid_u8(
    gw: u32,
    gh: u32,
    x0: f64,
    y0: f64,
    h: f64,
    rx: &[f64],
    ry: &[f64],
    qx0: f64,
    qy0: f64,
    hd: f64,
    gw_d: u32,
    gh_d: u32,
    out_val: u16,
    noz_val: u16,
    rx0: f64,
    ry0: f64,
    rr: f64,
    rw: u32,
    rh: u32,
    row_start: &[i32],
    run_a: &[i32],
    run_b: &[i32],
    mass: &[i32],
    dropped: &[u8],
    zs_at: &[i32],
    zs_a: &[f64],
    zs_b: &[f64],
    zs_z: &[i32],
    tw: u32,
    th: u32,
    tc: f64,
    t_lim: u16,
    d_t: &[u16],
    d: &mut [u8],
    dm: &mut [i32],
    near_t: &mut [u8],
) {
    rasterize_grid_impl(
        gw as usize, gh as usize, x0, y0, h, rx, ry, qx0, qy0, hd, gw_d as usize, gh_d as usize,
        out_val, noz_val, rx0, ry0, rr, rw as usize, rh as usize, row_start, run_a, run_b, mass,
        dropped, zs_at, zs_a, zs_b, zs_z, tw as usize, th as usize, tc, t_lim, d_t, d, dm, near_t,
    );
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn rasterize_grid_u16(
    gw: u32,
    gh: u32,
    x0: f64,
    y0: f64,
    h: f64,
    rx: &[f64],
    ry: &[f64],
    qx0: f64,
    qy0: f64,
    hd: f64,
    gw_d: u32,
    gh_d: u32,
    out_val: u16,
    noz_val: u16,
    rx0: f64,
    ry0: f64,
    rr: f64,
    rw: u32,
    rh: u32,
    row_start: &[i32],
    run_a: &[i32],
    run_b: &[i32],
    mass: &[i32],
    dropped: &[u8],
    zs_at: &[i32],
    zs_a: &[f64],
    zs_b: &[f64],
    zs_z: &[i32],
    tw: u32,
    th: u32,
    tc: f64,
    t_lim: u16,
    d_t: &[u16],
    d: &mut [u16],
    dm: &mut [i32],
    near_t: &mut [u8],
) {
    rasterize_grid_impl(
        gw as usize, gh as usize, x0, y0, h, rx, ry, qx0, qy0, hd, gw_d as usize, gh_d as usize,
        out_val, noz_val, rx0, ry0, rr, rw as usize, rh as usize, row_start, run_a, run_b, mass,
        dropped, zs_at, zs_a, zs_b, zs_z, tw as usize, th as usize, tc, t_lim, d_t, d, dm, near_t,
    );
}

/// Past-the-carried-map edge fill (`sheetLines.ts` lines 521-639).
#[allow(clippy::too_many_arguments)]
fn past_edge_fill_impl<T: GridCell>(
    d: &mut [T],
    gw: usize,
    gh: usize,
    out_val: u16,
    noz_val: u16,
    big_n: usize,
    edge_r: usize,
    bs: usize,
    r_b: u16,
) {
    let nc = gw * gh;
    assert!(d.len() >= nc);
    if nc == 0 {
        return;
    }
    let out_t = T::from_u16(out_val);
    let noz_t = T::from_u16(noz_val);
    let zero_t = T::from_u16(0);

    let mut is_edge = vec![0u8; nc];
    for j in 0..gh {
        let row = j * gw;
        for i in 0..gw {
            let c = row + i;
            if d[c] != out_t
                && ((i > 0 && d[c - 1] == out_t)
                    || (i + 1 < gw && d[c + 1] == out_t)
                    || (j > 0 && d[c - gw] == out_t)
                    || (j + 1 < gh && d[c + gw] == out_t))
            {
                is_edge[c] = 1;
            }
        }
    }

    let mut kind = vec![0u8; nc];
    let mut qq = vec![0i32; nc];
    for s0 in 0..nc {
        if d[s0] != zero_t || kind[s0] != 0 || is_edge[s0] == 0 {
            continue;
        }
        let mut head = 0usize;
        let mut tail = 0usize;
        let mut big = false;
        qq[tail] = s0 as i32;
        tail += 1;
        kind[s0] = 3;
        while head < tail && !big && tail < big_n {
            let v = qq[head] as usize;
            head += 1;
            let i = v % gw;
            if i > 0 {
                let u = v - 1;
                if d[u] == zero_t {
                    if kind[u] == 2 {
                        big = true;
                    } else if kind[u] == 0 {
                        kind[u] = 3;
                        qq[tail] = u as i32;
                        tail += 1;
                    }
                }
            }
            if i + 1 < gw {
                let u = v + 1;
                if d[u] == zero_t {
                    if kind[u] == 2 {
                        big = true;
                    } else if kind[u] == 0 {
                        kind[u] = 3;
                        qq[tail] = u as i32;
                        tail += 1;
                    }
                }
            }
            if v >= gw {
                let u = v - gw;
                if d[u] == zero_t {
                    if kind[u] == 2 {
                        big = true;
                    } else if kind[u] == 0 {
                        kind[u] = 3;
                        qq[tail] = u as i32;
                        tail += 1;
                    }
                }
            }
            if v + gw < nc {
                let u = v + gw;
                if d[u] == zero_t {
                    if kind[u] == 2 {
                        big = true;
                    } else if kind[u] == 0 {
                        kind[u] = 3;
                        qq[tail] = u as i32;
                        tail += 1;
                    }
                }
            }
        }
        let k = if big || tail >= big_n { 2 } else { 1 };
        for t in 0..tail {
            kind[qq[t] as usize] = k;
        }
    }

    let w1 = gw + 1;
    let mut s_w = vec![0i32; w1 * (gh + 1)];
    let mut s_a = vec![0i32; w1 * (gh + 1)];
    for j in 0..gh {
        let mut rw = 0i32;
        let mut ra = 0i32;
        let row = j * gw;
        let p0 = j * w1;
        let p1 = p0 + w1;
        for i in 0..gw {
            let c = row + i;
            if is_edge[c] != 0 {
                ra += 1;
                if d[c] == zero_t && kind[c] == 2 {
                    rw += 1;
                }
            }
            s_w[p1 + i + 1] = s_w[p0 + i + 1] + rw;
            s_a[p1 + i + 1] = s_a[p0 + i + 1] + ra;
        }
    }

    let mut wet_o = vec![0u8; nc];
    // reuse `qq` as `dd`
    let dd = &mut qq;
    for j in 0..gh {
        let row = j * gw;
        let j0 = j.saturating_sub(edge_r);
        let j1 = (j + edge_r + 1).min(gh);
        let r0 = j0 * w1;
        let r1 = j1 * w1;
        for i in 0..gw {
            let c = row + i;
            if d[c] == out_t {
                dd[c] = 0x3fff_ffff;
                continue;
            }
            dd[c] = 0;
            if is_edge[c] == 0 {
                wet_o[c] = if d[c] == zero_t && kind[c] == 2 { 1 } else { 0 };
                continue;
            }
            let i0 = i.saturating_sub(edge_r);
            let i1 = (i + edge_r + 1).min(gw);
            let bw = s_w[r1 + i1] - s_w[r0 + i1] - s_w[r1 + i0] + s_w[r0 + i0];
            let ba = s_a[r1 + i1] - s_a[r0 + i1] - s_a[r1 + i0] + s_a[r0 + i0];
            wet_o[c] = if 2 * bw > ba { 1 } else { 0 };
        }
    }
    drop(is_edge);
    drop(kind);
    drop(s_w);
    drop(s_a);

    // forward chamfer sweep propagating wet_o
    for j in 0..gh {
        let row = j * gw;
        for i in 0..gw {
            let c = row + i;
            let mut dc = dd[c];
            if dc == 0 {
                continue;
            }
            let mut w = wet_o[c];
            if i > 0 {
                let t = dd[c - 1] + 3;
                if t < dc {
                    dc = t;
                    w = wet_o[c - 1];
                }
            }
            if j > 0 {
                let mut t = dd[c - gw] + 3;
                if t < dc {
                    dc = t;
                    w = wet_o[c - gw];
                }
                if i > 0 {
                    t = dd[c - gw - 1] + 4;
                    if t < dc {
                        dc = t;
                        w = wet_o[c - gw - 1];
                    }
                }
                if i + 1 < gw {
                    t = dd[c - gw + 1] + 4;
                    if t < dc {
                        dc = t;
                        w = wet_o[c - gw + 1];
                    }
                }
            }
            dd[c] = dc;
            wet_o[c] = w;
        }
    }
    // backward chamfer sweep propagating wet_o
    for j in (0..gh).rev() {
        let row = j * gw;
        for i in (0..gw).rev() {
            let c = row + i;
            let mut dc = dd[c];
            if dc == 0 {
                continue;
            }
            let mut w = wet_o[c];
            if i + 1 < gw {
                let t = dd[c + 1] + 3;
                if t < dc {
                    dc = t;
                    w = wet_o[c + 1];
                }
            }
            if j + 1 < gh {
                let mut t = dd[c + gw] + 3;
                if t < dc {
                    dc = t;
                    w = wet_o[c + gw];
                }
                if i + 1 < gw {
                    t = dd[c + gw + 1] + 4;
                    if t < dc {
                        dc = t;
                        w = wet_o[c + gw + 1];
                    }
                }
                if i > 0 {
                    t = dd[c + gw - 1] + 4;
                    if t < dc {
                        dc = t;
                        w = wet_o[c + gw - 1];
                    }
                }
            }
            dd[c] = dc;
            wet_o[c] = w;
        }
    }
    drop(qq);

    // block opening on thin land strips past the edge
    let bw = (gw + bs - 1) / bs;
    let bh = (gh + bs - 1) / bs;
    let nb = bw * bh;
    let mut land_n = vec![0i32; nb];
    let mut all_n = vec![0i32; nb];
    let mut sea_b = vec![0u8; nb];
    for j in 0..gh {
        let row = j * gw;
        let brow = (j / bs) * bw;
        for i in 0..gw {
            let c = row + i;
            let b = brow + i / bs;
            let dc = d[c];
            let wet = if dc == out_t { wet_o[c] != 0 } else { dc == zero_t };
            all_n[b] += 1;
            if !wet {
                land_n[b] += 1;
            } else if dc == out_t {
                sea_b[b] = 1;
            }
        }
    }
    let mut land_b = vec![0u8; nb];
    for b in 0..nb {
        land_b[b] = if 2 * land_n[b] > all_n[b] { 1 } else { 0 };
    }
    let d_in = chamfer_impl(&land_b, bw, bh, false, 60000);
    let mut core = vec![0u8; nb];
    for b in 0..nb {
        core[b] = if land_b[b] != 0 && d_in[b] > r_b { 1 } else { 0 };
    }
    let d_out = chamfer_impl(&core, bw, bh, true, 60000);
    let d_sea = chamfer_impl(&sea_b, bw, bh, true, 60000);
    for j in 0..gh {
        let row = j * gw;
        let brow = (j / bs) * bw;
        for i in 0..gw {
            let c = row + i;
            if d[c] != out_t || wet_o[c] != 0 {
                continue;
            }
            let b = brow + i / bs;
            if d_out[b] > r_b && d_sea[b] <= r_b {
                wet_o[c] = 1;
            }
        }
    }

    for c in 0..nc {
        if d[c] == out_t {
            d[c] = if wet_o[c] != 0 { zero_t } else { noz_t };
        }
    }
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn past_edge_fill_u8(
    d: &mut [u8],
    gw: u32,
    gh: u32,
    out_val: u16,
    noz_val: u16,
    big_n: u32,
    edge_r: u32,
    bs: u32,
    r_b: u16,
) {
    past_edge_fill_impl(d, gw as usize, gh as usize, out_val, noz_val, big_n as usize, edge_r as usize, bs as usize, r_b);
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn past_edge_fill_u16(
    d: &mut [u16],
    gw: u32,
    gh: u32,
    out_val: u16,
    noz_val: u16,
    big_n: u32,
    edge_r: u32,
    bs: u32,
    r_b: u16,
) {
    past_edge_fill_impl(d, gw as usize, gh as usize, out_val, noz_val, big_n as usize, edge_r as usize, bs as usize, r_b);
}

/// 3x3 majority cleaning (`sheetLines.ts` lines 706-741).
fn majority_clean_impl<T: GridCell>(d: &mut [T], pill: &[u8], gw: usize, gh: usize, out_val: u16) {
    let nc = gw * gh;
    assert!(d.len() >= nc && pill.len() >= nc);
    if gw < 3 || gh < 3 {
        return;
    }
    let old = d[..nc].to_vec();
    let out_t = T::from_u16(out_val);
    let zero_t = T::from_u16(0);
    let gwi = gw as isize;
    let ring: [isize; 8] = [-gwi - 1, -gwi, -gwi + 1, 1, gwi + 1, gwi, gwi - 1, -1];
    let mut lab = [zero_t; 9];
    let mut cnt = [0u8; 9];

    for j in 1..(gh - 1) {
        let row = j * gw;
        for i in 1..(gw - 1) {
            let c = row + i;
            let o0 = old[c];
            if o0 == out_t || pill[c] != 0 {
                continue;
            }
            if o0 == zero_t {
                if old[c - 1] == zero_t && old[c + 1] == zero_t && old[c - gw] == zero_t && old[c + gw] == zero_t {
                    continue;
                }
            } else {
                let non_zero = (old[c - 1] != zero_t) as u8
                    + (old[c + 1] != zero_t) as u8
                    + (old[c - gw] != zero_t) as u8
                    + (old[c + gw] != zero_t) as u8;
                if non_zero >= 3 {
                    continue;
                }
            }
            let mut w = 0u8;
            for b in [-gwi, 0, gwi] {
                let base = (c as isize + b) as usize;
                if old[base - 1] == zero_t { w += 1; }
                if old[base] == zero_t { w += 1; }
                if old[base + 1] == zero_t { w += 1; }
            }
            if (o0 == zero_t && w <= 3) || (o0 != zero_t && w >= 6) {
                let ci = c as isize;
                let runs: u8 = (0..8)
                    .map(|q| ((old[(ci + ring[q]) as usize] == zero_t) != (old[(ci + ring[(q + 1) & 7]) as usize] == zero_t)) as u8)
                    .sum();
                if runs >= 4 { continue; }
                if o0 != zero_t { d[c] = zero_t; continue; }
                let mut m = 0usize;
                for b in [-gwi, 0, gwi] {
                    let base = (c as isize + b) as usize;
                    for a in [base - 1, base, base + 1] {
                        let v = old[a];
                        if v == zero_t || v == out_t { continue; }
                        let mut k = 0;
                        while k < m && lab[k] != v { k += 1; }
                        if k == m {
                            lab[m] = v;
                            cnt[m] = 0;
                            m += 1;
                        }
                        cnt[k] += 1;
                    }
                }
                if m > 0 {
                    let mut bv = zero_t;
                    let mut bc = 0u8;
                    for k in 0..m {
                        if cnt[k] > bc {
                            bc = cnt[k];
                            bv = lab[k];
                        }
                    }
                    d[c] = bv;
                }
            }
        }
    }
}

#[wasm_bindgen]
pub fn majority_clean_u8(d: &mut [u8], pill: &[u8], gw: u32, gh: u32, out_val: u16) {
    majority_clean_impl(d, pill, gw as usize, gh as usize, out_val);
}

#[wasm_bindgen]
pub fn majority_clean_u16(d: &mut [u16], pill: &[u8], gw: u32, gh: u32, out_val: u16) {
    majority_clean_impl(d, pill, gw as usize, gh as usize, out_val);
}

/// Drop small water (< 40 sq pitches) and stationless land (< 30 sq pitches) + 3-pass NOZ fill (`sheetLines.ts::dropSmall`).
fn drop_small_impl<T: GridCell>(
    d: &mut [T],
    pill: &[u8],
    gw: usize,
    gh: usize,
    out_val: u16,
    noz_val: u16,
    hd2: f64,
) {
    let nc = gw * gh;
    assert!(d.len() >= nc && pill.len() >= nc);
    if nc == 0 {
        return;
    }
    let out_t = T::from_u16(out_val);
    let noz_t = T::from_u16(noz_val);
    let zero_t = T::from_u16(0);

    let mut comp = vec![-1i32; nc];
    let mut qq = vec![0usize; nc];
    let mut area: Vec<f64> = Vec::new();
    let mut has_st: Vec<u8> = Vec::new();
    let mut wet_k: Vec<bool> = Vec::new();

    for s0 in 0..nc {
        if comp[s0] >= 0 || d[s0] == out_t {
            continue;
        }
        let wet = d[s0] == zero_t;
        let id = area.len() as i32;
        let mut head = 0usize;
        let mut tail = 0usize;
        let mut st = 0u8;
        qq[tail] = s0;
        tail += 1;
        comp[s0] = id;
        while head < tail {
            let v = qq[head];
            head += 1;
            let i = v % gw;
            if pill[v] != 0 {
                st = 1;
            }
            if i > 0 {
                let u = v - 1;
                if comp[u] < 0 && d[u] != out_t && (d[u] == zero_t) == wet {
                    comp[u] = id;
                    qq[tail] = u;
                    tail += 1;
                }
            }
            if i + 1 < gw {
                let u = v + 1;
                if comp[u] < 0 && d[u] != out_t && (d[u] == zero_t) == wet {
                    comp[u] = id;
                    qq[tail] = u;
                    tail += 1;
                }
            }
            if v >= gw {
                let u = v - gw;
                if comp[u] < 0 && d[u] != out_t && (d[u] == zero_t) == wet {
                    comp[u] = id;
                    qq[tail] = u;
                    tail += 1;
                }
            }
            if v + gw < nc {
                let u = v + gw;
                if comp[u] < 0 && d[u] != out_t && (d[u] == zero_t) == wet {
                    comp[u] = id;
                    qq[tail] = u;
                    tail += 1;
                }
            }
        }
        area.push((tail as f64) * hd2);
        has_st.push(st);
        wet_k.push(wet);
    }

    for c in 0..nc {
        let k = comp[c];
        if k < 0 {
            continue;
        }
        let ku = k as usize;
        if wet_k[ku] && area[ku] < 40.0 {
            d[c] = noz_t;
        } else if !wet_k[ku] && has_st[ku] == 0 && area[ku] < 30.0 {
            d[c] = zero_t;
        }
    }

    for _pass in 0..3 {
        let mut moved = false;
        for j in 0..gh {
            let row = j * gw;
            for i in 0..gw {
                let c = row + i;
                if d[c] != noz_t {
                    continue;
                }
                if i > 0 {
                    let v = d[c - 1].to_u16();
                    if v > 0 && v < out_val {
                        d[c] = d[c - 1];
                        moved = true;
                        continue;
                    }
                }
                if i + 1 < gw {
                    let v = d[c + 1].to_u16();
                    if v > 0 && v < out_val {
                        d[c] = d[c + 1];
                        moved = true;
                        continue;
                    }
                }
                if j > 0 {
                    let v = d[c - gw].to_u16();
                    if v > 0 && v < out_val {
                        d[c] = d[c - gw];
                        moved = true;
                        continue;
                    }
                }
                if j + 1 < gh {
                    let v = d[c + gw].to_u16();
                    if v > 0 && v < out_val {
                        d[c] = d[c + gw];
                        moved = true;
                    }
                }
            }
        }
        if !moved {
            break;
        }
    }
}

#[wasm_bindgen]
pub fn drop_small_u8(d: &mut [u8], pill: &[u8], gw: u32, gh: u32, out_val: u16, noz_val: u16, hd2: f64) {
    drop_small_impl(d, pill, gw as usize, gh as usize, out_val, noz_val, hd2);
}

#[wasm_bindgen]
pub fn drop_small_u16(d: &mut [u16], pill: &[u8], gw: u32, gh: u32, out_val: u16, noz_val: u16, hd2: f64) {
    drop_small_impl(d, pill, gw as usize, gh as usize, out_val, noz_val, hd2);
}

/// Smooth nibs and notches (`sheetThin.ts::smoothEdges` + `fillZones`).
fn smooth_edges_impl<T: GridCell>(
    d: &mut [T],
    pill: &[u8],
    band: &[u8],
    w: usize,
    h: usize,
    out_val: u16,
    noz_val: u16,
) {
    let n = w * h;
    assert!(d.len() >= n && pill.len() >= n && band.len() >= n);
    if n == 0 {
        return;
    }
    let out_t = T::from_u16(out_val);
    let noz_t = T::from_u16(noz_val);
    let zero_t = T::from_u16(0);

    let mut m = vec![0u8; n];
    let mut r = vec![0u8; n];
    let mut o = vec![0u8; n];
    let mut fresh = vec![0u8; n];
    let wi = w as isize;
    let ring: [isize; 8] = [-wi - 1, -wi, -wi + 1, 1, wi + 1, wi, wi - 1, -1];

    let box3 = |a: &[u8], r: &mut [u8], o: &mut [u8], max: bool| {
        if max {
            for j in 0..h {
                let row = j * w;
                let end = row + w - 1;
                r[row] = if w > 1 { a[row] | a[row + 1] } else { a[row] };
                for c in (row + 1)..end {
                    r[c] = a[c - 1] | a[c] | a[c + 1];
                }
                if w > 1 {
                    r[end] = a[end - 1] | a[end];
                }
            }
            for i in 0..w {
                o[i] = if h > 1 { r[i] | r[i + w] } else { r[i] };
            }
            for c in w..n.saturating_sub(w) {
                o[c] = r[c - w] | r[c] | r[c + w];
            }
            if h > 1 {
                for c in (n - w)..n {
                    o[c] = r[c - w] | r[c];
                }
            }
        } else {
            for j in 0..h {
                let row = j * w;
                let end = row + w - 1;
                r[row] = if w > 1 { a[row] & a[row + 1] } else { a[row] };
                for c in (row + 1)..end {
                    r[c] = a[c - 1] & a[c] & a[c + 1];
                }
                if w > 1 {
                    r[end] = a[end - 1] & a[end];
                }
            }
            for i in 0..w {
                o[i] = if h > 1 { r[i] & r[i + w] } else { r[i] };
            }
            for c in w..n.saturating_sub(w) {
                o[c] = r[c - w] & r[c] & r[c + w];
            }
            if h > 1 {
                for c in (n - w)..n {
                    o[c] = r[c - w] & r[c];
                }
            }
        }
    };

    for water in [false, true] {
        for c in 0..n {
            m[c] = ((d[c] == zero_t || d[c] == out_t) == water) as u8;
        }
        box3(&m, &mut r, &mut o, false);
        // dilate o into held (in-place via r: reads o -> writes r, then reads r -> writes o)
        for j in 0..h {
            let row = j * w;
            let end = row + w - 1;
            r[row] = if w > 1 { o[row] | o[row + 1] } else { o[row] };
            for c in (row + 1)..end {
                r[c] = o[c - 1] | o[c] | o[c + 1];
            }
            if w > 1 {
                r[end] = o[end - 1] | o[end];
            }
        }
        for i in 0..w {
            o[i] = if h > 1 { r[i] | r[i + w] } else { r[i] };
        }
        for c in w..n.saturating_sub(w) {
            o[c] = r[c - w] | r[c] | r[c + w];
        }
        if h > 1 {
            for c in (n - w)..n {
                o[c] = r[c - w] | r[c];
            }
        }

        if water {
            fresh.fill(0);
        }
        if w >= 3 && h >= 3 {
            for j in 1..(h - 1) {
                let row = j * w;
                for i in 1..(w - 1) {
                    let c = row + i;
                    if m[c] == 0 || o[c] != 0 || d[c] == out_t || pill[c] != 0 || band[c] != 0 {
                        continue;
                    }
                    let mut runs = 0u8;
                    let ci = c as isize;
                    for q in 0..8 {
                        let u0 = d[(ci + ring[q]) as usize];
                        let u1 = d[(ci + ring[(q + 1) & 7]) as usize];
                        let w0 = u0 == zero_t || u0 == out_t;
                        let w1 = u1 == zero_t || u1 == out_t;
                        if w0 != w1 {
                            runs += 1;
                        }
                    }
                    if runs != 2 {
                        continue;
                    }
                    if water {
                        d[c] = noz_t;
                        fresh[c] = 1;
                    } else {
                        d[c] = zero_t;
                    }
                }
            }
        }
        if water {
            fill_zones_impl(d, &mut fresh, w, h, out_val, noz_val);
        }
    }
}

/// `sheetThin.ts::fillZones`: cells marked `fresh` (land with no zone yet) take the zone of the nearest zoned land.
fn fill_zones_impl<T: GridCell>(d: &mut [T], fresh: &mut [u8], w: usize, h: usize, out_val: u16, noz_val: u16) {
    let n = w * h;
    let noz_t = T::from_u16(noz_val);
    let is_zone = |v: u16| v > 0 && v < out_val && v != noz_val;
    let zoned_by = |c: usize, d: &[T], fresh: &[u8]| -> isize {
        let i = c % w;
        if i > 0 && fresh[c - 1] == 0 && is_zone(d[c - 1].to_u16()) {
            return (c - 1) as isize;
        }
        if i + 1 < w && fresh[c + 1] == 0 && is_zone(d[c + 1].to_u16()) {
            return (c + 1) as isize;
        }
        if c >= w && fresh[c - w] == 0 && is_zone(d[c - w].to_u16()) {
            return (c - w) as isize;
        }
        if c + w < n && fresh[c + w] == 0 && is_zone(d[c + w].to_u16()) {
            return (c + w) as isize;
        }
        -1
    };
    let mut q: Vec<usize> = Vec::new();
    for c in 0..n {
        if fresh[c] != 0 && d[c] == noz_t && zoned_by(c, d, fresh) >= 0 {
            q.push(c);
        }
    }
    let mut k = 0;
    while k < q.len() {
        let c = q[k];
        k += 1;
        if fresh[c] == 0 {
            continue;
        }
        let u0 = zoned_by(c, d, fresh);
        if u0 < 0 {
            continue;
        }
        d[c] = d[u0 as usize];
        fresh[c] = 0;
        let i = c % w;
        if i > 0 && fresh[c - 1] != 0 && d[c - 1] == noz_t {
            q.push(c - 1);
        }
        if i + 1 < w && fresh[c + 1] != 0 && d[c + 1] == noz_t {
            q.push(c + 1);
        }
        if c >= w && fresh[c - w] != 0 && d[c - w] == noz_t {
            q.push(c - w);
        }
        if c + w < n && fresh[c + w] != 0 && d[c + w] == noz_t {
            q.push(c + w);
        }
    }
}

#[wasm_bindgen]
pub fn smooth_edges_u8(d: &mut [u8], pill: &[u8], band: &[u8], w: u32, h: u32, out_val: u16, noz_val: u16) {
    smooth_edges_impl(d, pill, band, w as usize, h as usize, out_val, noz_val);
}

#[wasm_bindgen]
pub fn smooth_edges_u16(d: &mut [u16], pill: &[u8], band: &[u8], w: u32, h: u32, out_val: u16, noz_val: u16) {
    smooth_edges_impl(d, pill, band, w as usize, h as usize, out_val, noz_val);
}

/// Zhang-Suen thinning (`sheetThin.ts::skeleton`), in place.
#[wasm_bindgen]
pub fn skeleton_wasm(img: &mut [u8], bw: u32, bh: u32) {
    let bw = bw as usize;
    let bh = bh as usize;
    assert!(img.len() >= bw * bh);
    if bw < 3 || bh < 3 {
        return;
    }
    let mut del: Vec<usize> = Vec::new();
    let mut changed = true;
    while changed {
        changed = false;
        for step in 0..2 {
            del.clear();
            for j in 1..(bh - 1) {
                let row = j * bw;
                for i in 1..(bw - 1) {
                    let c = row + i;
                    if img[c] == 0 {
                        continue;
                    }
                    let p2 = img[c - bw];
                    let p3 = img[c - bw + 1];
                    let p4 = img[c + 1];
                    let p5 = img[c + bw + 1];
                    let p6 = img[c + bw];
                    let p7 = img[c + bw - 1];
                    let p8 = img[c - 1];
                    let p9 = img[c - bw - 1];
                    let b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
                    if !(2..=6).contains(&b) {
                        continue;
                    }
                    let a = ((p2 == 0 && p3 != 0) as u8)
                        + ((p3 == 0 && p4 != 0) as u8)
                        + ((p4 == 0 && p5 != 0) as u8)
                        + ((p5 == 0 && p6 != 0) as u8)
                        + ((p6 == 0 && p7 != 0) as u8)
                        + ((p7 == 0 && p8 != 0) as u8)
                        + ((p8 == 0 && p9 != 0) as u8)
                        + ((p9 == 0 && p2 != 0) as u8);
                    if a != 1 {
                        continue;
                    }
                    let keep = if step == 0 {
                        (p2 != 0 && p4 != 0 && p6 != 0) || (p4 != 0 && p6 != 0 && p8 != 0)
                    } else {
                        (p2 != 0 && p4 != 0 && p8 != 0) || (p2 != 0 && p6 != 0 && p8 != 0)
                    };
                    if keep {
                        continue;
                    }
                    del.push(c);
                }
            }
            for &c in &del {
                img[c] = 0;
            }
            if !del.is_empty() {
                changed = true;
            }
        }
    }
}

// ---- thinPass in WASM (sheetThin.ts::thinPass, T-2589 stage 5) ----

#[inline]
fn js_round(v: f64) -> f64 {
    (v + 0.5).floor()
}

#[inline]
fn seg_dist(px: f64, py: f64, ax: f64, ay: f64, dx: f64, dy: f64, l2: f64) -> f64 {
    let t = if l2 > 0.0 {
        (((px - ax) * dx + (py - ay) * dy) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let ex = px - ax - dx * t;
    let ey = py - ay - dy * t;
    (ex * ex + ey * ey).sqrt()
}

/// `borders.ts::fitOcti` for the no-`keeps`, no-`outer` case used by `thinPass`.
fn fit_octi_simple(px: &[f64], py: &[f64], tol: &[f64]) -> Vec<f64> {
    const S: f64 = std::f64::consts::FRAC_1_SQRT_2;
    const DIRS8: [(f64, f64); 8] = [
        (1.0, 0.0), (S, S), (0.0, 1.0), (-S, S),
        (-1.0, 0.0), (-S, -S), (0.0, -1.0), (S, -S),
    ];
    let m = px.len();
    let mut out = Vec::with_capacity(16);
    out.push(px[0]);
    out.push(py[0]);
    let mut dir_x = 0.0f64;
    let mut dir_y = 0.0f64;
    let snap = |v: f64| js_round(v * 1e6) / 1e6;

    let deviation = |i: usize, j: usize, bx: f64, by: f64| -> f64 {
        let bent = !bx.is_nan();
        let (x1, y1) = if bent { (bx, by) } else { (px[j], py[j]) };
        let d1x = x1 - px[i];
        let d1y = y1 - py[i];
        let l1 = d1x * d1x + d1y * d1y;
        let (d2x, d2y, l2) = if bent {
            let dx = px[j] - bx;
            let dy = py[j] - by;
            (dx, dy, dx * dx + dy * dy)
        } else {
            (0.0, 0.0, 0.0)
        };
        let mut worst = 0.0f64;
        let mut bend_near = f64::INFINITY;
        let mut bend_tol = 0.0f64;
        for k in (i + 1)..j {
            let e1 = seg_dist(px[k], py[k], px[i], py[i], d1x, d1y, l1);
            let e2 = if bent { seg_dist(px[k], py[k], bx, by, d2x, d2y, l2) } else { f64::INFINITY };
            let e = if e1 < e2 { e1 } else { e2 };
            let t = tol[k];
            if e > t {
                return -1.0;
            }
            let r = e / t;
            if r > worst {
                worst = r;
            }
            if bent {
                let dbx = px[k] - bx;
                let dby = py[k] - by;
                let db = (dbx * dbx + dby * dby).sqrt();
                if db < bend_near {
                    bend_near = db;
                    bend_tol = t;
                }
            }
        }
        if bent && j > i + 1 && bend_near > bend_tol + 1e-9 {
            return -1.0;
        }
        worst
    };

    let pick = |i: usize, j: usize, dir_x: f64, dir_y: f64| -> Option<(f64, f64)> {
        let dx = px[j] - px[i];
        let dy = py[j] - py[i];
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-12 {
            return Some((f64::NAN, f64::NAN));
        }
        let mut k = 0usize;
        let mut best_dot = f64::NEG_INFINITY;
        for (q, &(ux, uy)) in DIRS8.iter().enumerate() {
            let dot = ux * dx + uy * dy;
            if dot > best_dot {
                best_dot = dot;
                k = q;
            }
        }
        let (ax, ay) = DIRS8[k];
        let cross = ax * dy - ay * dx;
        if cross.abs() < 1e-9 * len {
            let dev = deviation(i, j, f64::NAN, f64::NAN);
            return if dev >= 0.0 { Some((f64::NAN, f64::NAN)) } else { None };
        }
        let k2 = (k + if cross > 0.0 { 1 } else { 7 }) % 8;
        let (cx, cy) = DIRS8[k2];
        let det = ax * cy - ay * cx;
        let a = (dx * cy - dy * cx) / det;
        let b = (ax * dy - ay * dx) / det;
        let cands = [
            (px[i] + a * ax, py[i] + a * ay, ax, ay),
            (px[i] + b * cx, py[i] + b * cy, cx, cy),
        ];
        let mut best: Option<(f64, f64, f64, bool)> = None;
        for &(bx, by, fx, fy) in &cands {
            let dev = deviation(i, j, bx, by);
            if dev < 0.0 {
                continue;
            }
            let on = snap(fx) == dir_x && snap(fy) == dir_y;
            let better = match best {
                None => true,
                Some((_, _, bdev, bon)) => (on && !bon) || (on == bon && dev < bdev),
            };
            if better {
                best = Some((bx, by, dev, on));
            }
        }
        best.map(|(bx, by, _, _)| (bx, by))
    };

    let mut i = 0usize;
    while i + 1 < m {
        let mut lo = i + 1;
        let mut hi = m;
        let mut step = 1usize;
        while lo + step < m {
            if pick(i, lo + step, dir_x, dir_y).is_none() {
                hi = lo + step;
                break;
            }
            lo += step;
            step *= 2;
        }
        if hi == m && lo < m - 1 {
            if pick(i, m - 1, dir_x, dir_y).is_some() {
                lo = m - 1;
            } else {
                hi = m - 1;
            }
        }
        while hi - lo > 1 {
            let mid = (lo + hi) >> 1;
            if pick(i, mid, dir_x, dir_y).is_some() {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let (bx, by) = pick(i, lo, dir_x, dir_y).unwrap_or((f64::NAN, f64::NAN));
        if !bx.is_nan() {
            out.push(bx);
            out.push(by);
        }
        out.push(px[lo]);
        out.push(py[lo]);
        let n = out.len();
        let lx = px[lo] - out[n - 4];
        let ly = py[lo] - out[n - 3];
        let ll = (lx * lx + ly * ly).sqrt();
        if ll > 0.0 {
            dir_x = snap(lx / ll);
            dir_y = snap(ly / ll);
        }
        i = lo;
    }

    // joinStraight
    let mut joined = Vec::with_capacity(out.len());
    joined.push(out[0]);
    joined.push(out[1]);
    let mut k = 2;
    while k < out.len() {
        let n = joined.len();
        let dx = out[k] - joined[n - 2];
        let dy = out[k + 1] - joined[n - 1];
        if (dx * dx + dy * dy).sqrt() < 1e-9 {
            k += 2;
            continue;
        }
        if n >= 4 {
            let ax = joined[n - 2] - joined[n - 4];
            let ay = joined[n - 1] - joined[n - 3];
            let bx = dx;
            let by = dy;
            let la = (ax * ax + ay * ay).sqrt();
            let lb = (bx * bx + by * by).sqrt();
            if (ax * by - ay * bx).abs() < 1e-9 * la * lb && ax * bx + ay * by > 0.0 {
                joined[n - 2] = out[k];
                joined[n - 1] = out[k + 1];
                k += 2;
                continue;
            }
        }
        joined.push(out[k]);
        joined.push(out[k + 1]);
        k += 2;
    }
    joined
}

struct Chain {
    px: Vec<usize>,
    a: u8,
    b: u8,
}

/// `sheetThin.ts::chainsOf` using flat arrays (zero HashMap / String allocations, identical order).
fn chains_of_impl(img: &[u8], bw: usize, bh: usize, pix_id: &mut Vec<i32>) -> Vec<Chain> {
    let total = bw * bh;
    if pix_id.len() < total {
        pix_id.resize(total, -1);
    }
    let mut active: Vec<usize> = Vec::new();
    for c in 0..total {
        if img[c] != 0 {
            pix_id[c] = active.len() as i32;
            active.push(c);
        }
    }
    let na = active.len();
    if na == 0 {
        return Vec::new();
    }
    let mut nb_len = vec![0u8; na];
    let mut nb = vec![0u32; na * 8];
    for (u, &c) in active.iter().enumerate() {
        let base = u * 8;
        let mut cnt = 0usize;
        let up = img[c - bw] != 0;
        let dn = img[c + bw] != 0;
        let lf = img[c - 1] != 0;
        let rt = img[c + 1] != 0;
        if up { nb[base + cnt] = pix_id[c - bw] as u32; cnt += 1; }
        if dn { nb[base + cnt] = pix_id[c + bw] as u32; cnt += 1; }
        if lf { nb[base + cnt] = pix_id[c - 1] as u32; cnt += 1; }
        if rt { nb[base + cnt] = pix_id[c + 1] as u32; cnt += 1; }
        if img[c - bw - 1] != 0 && !up && !lf { nb[base + cnt] = pix_id[c - bw - 1] as u32; cnt += 1; }
        if img[c - bw + 1] != 0 && !up && !rt { nb[base + cnt] = pix_id[c - bw + 1] as u32; cnt += 1; }
        if img[c + bw - 1] != 0 && !dn && !lf { nb[base + cnt] = pix_id[c + bw - 1] as u32; cnt += 1; }
        if img[c + bw + 1] != 0 && !dn && !rt { nb[base + cnt] = pix_id[c + bw + 1] as u32; cnt += 1; }
        nb_len[u] = cnt as u8;
    }
    // clear pix_id only for active pixels
    for &c in &active {
        pix_id[c] = -1;
    }

    let mut used = vec![0u8; na];
    let mark_edge = |used: &mut [u8], nb: &[u32], nb_len: &[u8], a: usize, b: usize| {
        let la = nb_len[a] as usize;
        for k in 0..la {
            if nb[a * 8 + k] as usize == b {
                used[a] |= 1 << k;
                break;
            }
        }
        let lb = nb_len[b] as usize;
        for k in 0..lb {
            if nb[b * 8 + k] as usize == a {
                used[b] |= 1 << k;
                break;
            }
        }
    };
    let is_edge_used = |used: &[u8], nb: &[u32], nb_len: &[u8], a: usize, b: usize| -> bool {
        let la = nb_len[a] as usize;
        for k in 0..la {
            if nb[a * 8 + k] as usize == b {
                return (used[a] & (1 << k)) != 0;
            }
        }
        false
    };
    let walk = |used: &mut [u8], s: usize, nx: usize| -> Vec<usize> {
        let mut px = vec![active[s]];
        let mut a = s;
        let mut b = nx;
        loop {
            mark_edge(used, &nb, &nb_len, a, b);
            px.push(active[b]);
            if nb_len[b] != 2 || b == s {
                break;
            }
            let n0 = nb[b * 8] as usize;
            let n1 = nb[b * 8 + 1] as usize;
            let c = if n0 == a { n1 } else { n0 };
            if is_edge_used(used, &nb, &nb_len, b, c) {
                break;
            }
            a = b;
            b = c;
        }
        px
    };
    let kind_of = |u: usize| -> u8 {
        let k = nb_len[u];
        if k == 2 { 2 } else if k <= 1 { 1 } else { 3 }
    };

    let mut chains: Vec<Chain> = Vec::new();
    for u in 0..na {
        let l = nb_len[u] as usize;
        if l == 2 {
            continue;
        }
        if l == 0 {
            chains.push(Chain { px: vec![active[u]], a: 1, b: 1 });
            continue;
        }
        for k in 0..l {
            if (used[u] & (1 << k)) != 0 {
                continue;
            }
            let v = nb[u * 8 + k] as usize;
            let px = walk(&mut used, u, v);
            let last_pix = *px.last().unwrap();
            // find active index of last_pix via binary search (active is sorted)
            let last_u = active.binary_search(&last_pix).unwrap();
            chains.push(Chain { px, a: kind_of(u), b: kind_of(last_u) });
        }
    }
    for u in 0..na {
        let l = nb_len[u] as usize;
        for k in 0..l {
            if (used[u] & (1 << k)) != 0 {
                continue;
            }
            let v = nb[u * 8 + k] as usize;
            let mut px = walk(&mut used, u, v);
            if px.len() > 1 && px[0] == *px.last().unwrap() {
                px.pop();
            }
            chains.push(Chain { px, a: 0, b: 0 });
        }
    }
    chains
}

/// Full `sheetThin.ts::thinPass` in WASM. Returns `[pieces, bands, skipped, kept]`.
#[allow(clippy::too_many_arguments)]
fn thin_pass_impl<T: GridCell>(
    d: &mut [T],
    pill: &[u8],
    band: &mut [u8],
    w: usize,
    h: usize,
    cell: f64,
    x0: f64,
    y0: f64,
    out_val: u16,
    noz_val: u16,
    water: bool,
    thin_w: f64,
    tol_max: f64,
    min_w: f64,
    tol_cell: f64,
) -> Vec<u32> {
    const CAP: u16 = 60000;
    const GUARD: u16 = 5;
    const SIDES: [(isize, isize); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    const END_LOOP: u8 = 0;
    const END_FREE: u8 = 1;
    const END_BODY: u8 = 2;
    const END_JOIN: u8 = 3;

    let n = w * h;
    let out_t = T::from_u16(out_val);
    let noz_t = T::from_u16(noz_val);
    let zero_t = T::from_u16(0);

    let mut m = vec![0u8; n];
    for c in 0..n {
        let v = d[c].to_u16();
        m[c] = u8::from((v == 0 || v == out_val) == water);
    }
    let d_in = chamfer_impl(&m, w, h, false, CAP);
    let r3 = js_round((3.0 * thin_w) / 2.0 / cell) as i32;
    let mut core = vec![0u8; n];
    for c in 0..n {
        core[c] = u8::from(m[c] == 1 && (d_in[c] as i32) > r3);
    }
    let d_core = chamfer_impl(&core, w, h, true, CAP);
    drop(core);
    let mut thin = vec![0u8; n];
    for c in 0..n {
        thin[c] = u8::from(m[c] == 1 && (d_core[c] as i32) > r3);
    }
    drop(d_core);
    let d_pill = if water { Some(chamfer_impl(pill, w, h, true, CAP)) } else { None };

    let mut comp = vec![-1i32; n];
    struct BandRec {
        segs: Vec<f64>,
        e_a: f64,
        e_b: f64,
        w: f64,
        label: u16,
        me: i32,
        other_idx: usize,
    }
    struct OtherGrid {
        ox: usize,
        oy: usize,
        ow: usize,
        oh: usize,
        d_other: Vec<u16>,
    }
    struct RedrawnRec<T> {
        cells: Vec<usize>,
        vals: Vec<T>,
        touch: Vec<usize>,
        i0: usize,
        j0: usize,
        i1: usize,
        j1: usize,
    }

    let mut bands: Vec<BandRec> = Vec::new();
    let mut other_grids: Vec<OtherGrid> = Vec::new();
    let mut cleared: Vec<usize> = Vec::new();
    let mut redrawn: Vec<RedrawnRec<T>> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    let mut img_buf: Vec<u8> = Vec::new();
    let mut pix_id: Vec<i32> = Vec::new();
    let mut other_buf: Vec<u8> = Vec::new();
    let mut all_w: Vec<f64> = Vec::new();
    let mut ws: Vec<f64> = Vec::new();
    let mut px: Vec<f64> = Vec::new();
    let mut py: Vec<f64> = Vec::new();
    let mut tol: Vec<f64> = Vec::new();
    let mut joints: Vec<f64> = Vec::new();
    let mut zone_cnt: Vec<(u16, u32)> = Vec::new();

    let mut id: i32 = 0;
    let mut st_pieces: u32 = 0;
    let mut st_bands: u32 = 0;
    let mut st_skipped: u32 = 0;
    let mut st_kept: u32 = 0;
    let pad_other = ((tol_max + thin_w) / cell).ceil() as usize + 2;

    for s0 in 0..n {
        if thin[s0] == 0 || comp[s0] >= 0 {
            continue;
        }
        let mut cells: Vec<usize> = Vec::new();
        let mut i0 = w;
        let mut i1 = 0usize;
        let mut j0 = h;
        let mut j1 = 0usize;
        let mut out = false;
        let mut on_pill = false;
        stack.clear();
        stack.push(s0);
        comp[s0] = id;
        while let Some(c) = stack.pop() {
            let i = c % w;
            let j = c / w;
            cells.push(c);
            if i < i0 { i0 = i; }
            if i > i1 { i1 = i; }
            if j < j0 { j0 = j; }
            if j > j1 { j1 = j; }
            if d[c] == out_t { out = true; }
            if pill[c] != 0 { on_pill = true; }
            for b in -1isize..=1 {
                let jj = j as isize + b;
                if jj < 0 || jj >= h as isize { continue; }
                let row = (jj as usize) * w;
                for a in -1isize..=1 {
                    let ii = i as isize + a;
                    if ii < 0 || ii >= w as isize { continue; }
                    let u = row + ii as usize;
                    if thin[u] != 0 && comp[u] < 0 {
                        comp[u] = id;
                        stack.push(u);
                    }
                }
            }
        }
        let me = id;
        id += 1;
        st_pieces += 1;
        if out || on_pill {
            st_skipped += 1;
            if on_pill {
                for &c in &cells {
                    band[c] = 1;
                }
            }
            continue;
        }
        if ((i1 - i0 + 1).max(j1 - j0 + 1) as f64) * cell < 3.0 {
            st_skipped += 1;
            continue;
        }

        let bw = i1 - i0 + 3;
        let bh = j1 - j0 + 3;
        let img_len = bw * bh;
        if img_buf.len() < img_len {
            img_buf.resize(img_len, 0);
        }
        img_buf[..img_len].fill(0);
        for &c in &cells {
            let i = c % w;
            let j = c / w;
            img_buf[(j - j0 + 1) * bw + (i - i0 + 1)] = 1;
        }
        skeleton_wasm(&mut img_buf[..img_len], bw as u32, bh as u32);
        let chains = chains_of_impl(&img_buf[..img_len], bw, bh, &mut pix_id);

        let to_g = |p: usize| -> usize {
            let i = (p % bw) - 1 + i0;
            let j = (p / bw) - 1 + j0;
            j * w + i
        };
        let w_of = |c: usize| -> f64 {
            (0.5f64).max((2.0 * d_in[c] as f64) / 3.0 - 0.5) * cell
        };
        let mut len = 0usize;
        all_w.clear();
        for ch in &chains {
            len += ch.px.len();
            for &p in &ch.px {
                all_w.push(w_of(to_g(p)));
            }
        }
        all_w.sort_by(|a, b| a.total_cmp(b));
        let w_med = if all_w.is_empty() { 0.0 } else { all_w[all_w.len() >> 1] };
        if (len as f64) * cell < 3.0f64.max(1.5 * w_med) {
            st_skipped += 1;
            continue;
        }

        let ox = i0.saturating_sub(pad_other);
        let oy = j0.saturating_sub(pad_other);
        let ow = (w - 1).min(i1 + pad_other) - ox + 1;
        let oh = (h - 1).min(j1 + pad_other) - oy + 1;
        let olen = ow * oh;
        if other_buf.len() < olen {
            other_buf.resize(olen, 0);
        }
        for j in 0..oh {
            let grow = (j + oy) * w + ox;
            let orow = j * ow;
            for i in 0..ow {
                let c = grow + i;
                other_buf[orow + i] = u8::from(m[c] == 1 && comp[c] != me);
            }
        }
        let d_other = chamfer_impl(&other_buf[..olen], ow, oh, true, CAP);

        let mut label: u16 = 0;
        if !water {
            zone_cnt.clear();
            for &c in &cells {
                let v = d[c].to_u16();
                if v > 0 && v < out_val && v != noz_val {
                    if let Some(entry) = zone_cnt.iter_mut().find(|e| e.0 == v) {
                        entry.1 += 1;
                    } else {
                        zone_cnt.push((v, 1));
                    }
                }
            }
            let mut best = 0u32;
            label = noz_val;
            for &(v, k) in &zone_cnt {
                if k > best {
                    best = k;
                    label = v;
                }
            }
        }

        let near = |p: usize, r: isize| -> bool {
            let c = to_g(p);
            let i = (c % w) as isize;
            let j = (c / w) as isize;
            for b in -r..=r {
                let jj = j + b;
                if jj < 0 || jj >= h as isize { continue; }
                let row = (jj as usize) * w;
                for a in -r..=r {
                    let ii = i + a;
                    if ii < 0 || ii >= w as isize { continue; }
                    let u = row + ii as usize;
                    if m[u] == 1 && comp[u] != me {
                        return true;
                    }
                }
            }
            false
        };

        let other_idx = other_grids.len();
        let mut drawn: u32 = 0;
        joints.clear();
        for ch in &chains {
            let cn = ch.px.len();
            let end_a = if ch.a == 1 {
                if near(ch.px[0], 2) { END_BODY } else { END_FREE }
            } else if ch.a == 0 {
                END_LOOP
            } else {
                END_JOIN
            };
            let end_b = if ch.b == 1 {
                if near(ch.px[cn - 1], 2) { END_BODY } else { END_FREE }
            } else if ch.b == 0 {
                END_LOOP
            } else {
                END_JOIN
            };
            ws.clear();
            for &p in &ch.px {
                ws.push(w_of(to_g(p)));
            }
            ws.sort_by(|a, b| a.total_cmp(b));
            let wc = js_round(min_w.max(ws[ws.len() >> 1]) * 4.0) / 4.0;
            if ((end_a == END_FREE && end_b == END_JOIN) || (end_b == END_FREE && end_a == END_JOIN))
                && (cn as f64) * cell < 3.0f64.max(2.0 * wc)
            {
                continue;
            }
            px.clear();
            py.clear();
            tol.clear();
            for &p in &ch.px {
                let c = to_g(p);
                let i = c % w;
                let j = c / w;
                px.push(x0 + (i as f64 + 0.5) * cell);
                py.push(y0 + (j as f64 + 0.5) * cell);
                let mut t = tol_max.min((tol_cell * cell).max(0.4 * ((d_other[(j - oy) * ow + (i - ox)] as f64 / 3.0) * cell - wc / 2.0)));
                if let Some(ref dp) = d_pill {
                    t = t.min((0.3 * cell).max((dp[c] as f64 / 3.0) * cell - wc / 2.0 - 0.5));
                }
                tol.push(t);
            }
            if ch.a == 0 {
                px.push(px[0]);
                py.push(py[0]);
                tol.push(tol[0]);
            }
            let fit = if px.len() > 1 {
                fit_octi_simple(&px, &py, &tol)
            } else {
                vec![px[0], py[0], px[0] + 1e-6, py[0]]
            };
            let ext = |e: u8| -> f64 {
                if e == END_BODY { wc / 2.0 + 2.0 * cell }
                else if e == END_JOIN { wc / 2.0 + cell }
                else { wc / 2.0 }
            };
            bands.push(BandRec {
                segs: fit,
                e_a: ext(end_a),
                e_b: ext(end_b),
                w: wc,
                label,
                me,
                other_idx,
            });
            if end_a == END_BODY {
                joints.push(px[0]);
                joints.push(py[0]);
                joints.push(wc / 2.0 + 2.0 * cell);
            }
            if end_b == END_BODY {
                joints.push(*px.last().unwrap());
                joints.push(*py.last().unwrap());
                joints.push(wc / 2.0 + 2.0 * cell);
            }
            drawn += 1;
        }
        if drawn == 0 && !chains.is_empty() {
            st_skipped += 1;
            continue;
        }
        if drawn > 0 {
            other_grids.push(OtherGrid { ox, oy, ow, oh, d_other });
        }
        st_bands += drawn;
        let mut touch: Vec<usize> = Vec::new();
        for &c in &cells {
            let i = (c % w) as isize;
            let j = (c / w) as isize;
            for &(a, b) in &SIDES {
                let ii = i + a;
                let jj = j + b;
                if ii >= 0 && jj >= 0 && ii < w as isize && jj < h as isize {
                    let u = (jj as usize) * w + ii as usize;
                    if m[u] == 1 && comp[u] != me {
                        touch.push(u);
                    }
                }
            }
        }
        for &c in &cells {
            if d[c] == out_t || pill[c] != 0 {
                continue;
            }
            let x = x0 + ((c % w) as f64 + 0.5) * cell;
            let y = y0 + ((c / w) as f64 + 0.5) * cell;
            let mut at_joint = false;
            let mut q = 0;
            while q < joints.len() {
                let dx = x - joints[q];
                let dy = y - joints[q + 1];
                if (dx * dx + dy * dy).sqrt() <= joints[q + 2] {
                    at_joint = true;
                    break;
                }
                q += 3;
            }
            if !at_joint {
                cleared.push(c);
            }
        }
        if touch.len() > 1 {
            let vals: Vec<T> = cells.iter().map(|&c| d[c]).collect();
            redrawn.push(RedrawnRec { cells, vals, touch, i0, j0, i1, j1 });
        }
    }

    // cleared first, then every band drawn
    let mut fresh = vec![0u8; n];
    for &c in &cleared {
        d[c] = if water { noz_t } else { zero_t };
        if water {
            fresh[c] = 1;
        }
    }
    for b in &bands {
        let v = &b.segs;
        let seg_pts = v.len() / 2;
        let hw = b.w / 2.0;
        let og = &other_grids[b.other_idx];
        let val_t = if water { zero_t } else { T::from_u16(b.label) };
        for k in 0..seg_pts.saturating_sub(1) {
            let ax = v[k * 2];
            let ay = v[k * 2 + 1];
            let bx = v[k * 2 + 2];
            let by = v[k * 2 + 3];
            let l = ((bx - ax) * (bx - ax) + (by - ay) * (by - ay)).sqrt();
            let (ux, uy) = if l > 1e-9 { ((bx - ax) / l, (by - ay) / l) } else { (1.0, 0.0) };
            let s0 = -(if k == 0 { b.e_a } else { hw });
            let s1 = l + (if k + 2 == seg_pts { b.e_b } else { hw });
            let x_a = ax + ux * s0 - uy * hw;
            let x_b = ax + ux * s0 + uy * hw;
            let x_c = ax + ux * s1 - uy * hw;
            let x_d = ax + ux * s1 + uy * hw;
            let y_a = ay + uy * s0 + ux * hw;
            let y_b = ay + uy * s0 - ux * hw;
            let y_c = ay + uy * s1 + ux * hw;
            let y_d = ay + uy * s1 - ux * hw;
            let xmin = x_a.min(x_b).min(x_c).min(x_d);
            let xmax = x_a.max(x_b).max(x_c).max(x_d);
            let ymin = y_a.min(y_b).min(y_c).min(y_d);
            let ymax = y_a.max(y_b).max(y_c).max(y_d);
            let ci0 = (((xmin - x0) / cell).floor() as isize).max(0) as usize;
            let ci1 = (((xmax - x0) / cell).floor() as isize).min(w as isize - 1);
            let cj0 = (((ymin - y0) / cell).floor() as isize).max(0) as usize;
            let cj1 = (((ymax - y0) / cell).floor() as isize).min(h as isize - 1);
            if ci1 < ci0 as isize || cj1 < cj0 as isize {
                continue;
            }
            let ci1 = ci1 as usize;
            let cj1 = cj1 as usize;
            for j in cj0..=cj1 {
                let y = y0 + (j as f64 + 0.5) * cell - ay;
                let row = j * w;
                for i in ci0..=ci1 {
                    let x = x0 + (i as f64 + 0.5) * cell - ax;
                    let al = x * ux + y * uy;
                    let ac = -x * uy + y * ux;
                    if al < s0 || al > s1 || ac.abs() > hw {
                        continue;
                    }
                    let c = row + i;
                    if d[c] == out_t || pill[c] != 0 {
                        continue;
                    }
                    if comp[c] != b.me && i >= og.ox && j >= og.oy {
                        let li = i - og.ox;
                        let lj = j - og.oy;
                        if li < og.ow && lj < og.oh && og.d_other[lj * og.ow + li] < GUARD {
                            continue;
                        }
                    }
                    d[c] = val_t;
                    fresh[c] = 0;
                    band[c] = 1;
                }
            }
        }
    }

    // connectivity check over redrawn pieces
    if !redrawn.is_empty() {
        let mut lab0 = vec![-1i32; n];
        let mut lab1 = vec![-1i32; n];
        let mut mark = 0i32;
        let pad_conn = (thin_w / cell).ceil() as usize + 2;
        let mut at: Vec<usize> = Vec::new();
        for p in &redrawn {
            let i0 = p.i0.saturating_sub(pad_conn);
            let j0 = p.j0.saturating_sub(pad_conn);
            let i1 = (w - 1).min(p.i1 + pad_conn);
            let j1 = (h - 1).min(p.j1 + pad_conn);
            let first = mark + 1;
            let mut split = false;
            for &c0 in &p.touch {
                if lab0[c0] < first {
                    mark += 1;
                    stack.clear();
                    stack.push(c0);
                    lab0[c0] = mark;
                    while let Some(c) = stack.pop() {
                        let i = c % w;
                        let j = c / w;
                        if i < i1 {
                            let u = c + 1;
                            if lab0[u] != mark && m[u] == 1 { lab0[u] = mark; stack.push(u); }
                        }
                        if i > i0 {
                            let u = c - 1;
                            if lab0[u] != mark && m[u] == 1 { lab0[u] = mark; stack.push(u); }
                        }
                        if j < j1 {
                            let u = c + w;
                            if lab0[u] != mark && m[u] == 1 { lab0[u] = mark; stack.push(u); }
                        }
                        if j > j0 {
                            let u = c - w;
                            if lab0[u] != mark && m[u] == 1 { lab0[u] = mark; stack.push(u); }
                        }
                    }
                }
            }
            let last = mark;
            for g in first..=last {
                if split { break; }
                at.clear();
                for &c in &p.touch {
                    let v = d[c].to_u16();
                    let is_now = (v == 0 || v == out_val) == water;
                    if lab0[c] == g && is_now {
                        at.push(c);
                    }
                }
                if at.len() < 2 {
                    continue;
                }
                mark += 1;
                let m1 = mark;
                stack.clear();
                stack.push(at[0]);
                lab1[at[0]] = m1;
                while let Some(c) = stack.pop() {
                    let i = c % w;
                    let j = c / w;
                    if i < i1 {
                        let u = c + 1;
                        let v = d[u].to_u16();
                        if lab1[u] != m1 && (v == 0 || v == out_val) == water { lab1[u] = m1; stack.push(u); }
                    }
                    if i > i0 {
                        let u = c - 1;
                        let v = d[u].to_u16();
                        if lab1[u] != m1 && (v == 0 || v == out_val) == water { lab1[u] = m1; stack.push(u); }
                    }
                    if j < j1 {
                        let u = c + w;
                        let v = d[u].to_u16();
                        if lab1[u] != m1 && (v == 0 || v == out_val) == water { lab1[u] = m1; stack.push(u); }
                    }
                    if j > j0 {
                        let u = c - w;
                        let v = d[u].to_u16();
                        if lab1[u] != m1 && (v == 0 || v == out_val) == water { lab1[u] = m1; stack.push(u); }
                    }
                }
                if at.iter().any(|&c| lab1[c] != m1) {
                    split = true;
                }
            }
            if split {
                for (&c, &val) in p.cells.iter().zip(p.vals.iter()) {
                    if d[c] != out_t && pill[c] == 0 {
                        d[c] = val;
                        fresh[c] = 0;
                    }
                }
                st_kept += 1;
            }
        }
    }

    if water {
        fill_zones_impl(d, &mut fresh, w, h, out_val, noz_val);
    }
    vec![st_pieces, st_bands, st_skipped, st_kept]
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn thin_pass_u8(
    d: &mut [u8], pill: &[u8], band: &mut [u8],
    w: u32, h: u32, cell: f64, x0: f64, y0: f64, out_val: u16, noz_val: u16,
    water: bool, thin_w: f64, tol_max: f64, min_w: f64, tol_cell: f64,
) -> Vec<u32> {
    thin_pass_impl(d, pill, band, w as usize, h as usize, cell, x0, y0, out_val, noz_val, water, thin_w, tol_max, min_w, tol_cell)
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn thin_pass_u16(
    d: &mut [u16], pill: &[u8], band: &mut [u8],
    w: u32, h: u32, cell: f64, x0: f64, y0: f64, out_val: u16, noz_val: u16,
    water: bool, thin_w: f64, tol_max: f64, min_w: f64, tol_cell: f64,
) -> Vec<u32> {
    thin_pass_impl(d, pill, band, w as usize, h as usize, cell, x0, y0, out_val, noz_val, water, thin_w, tol_max, min_w, tol_cell)
}

// ---- Coast and border grid edge extraction in WASM (sheetLines.ts, T-2589 stage 5) ----

fn extract_coast_edges_impl<T: GridCell>(d: &[T], wm: &mut [u8], gw: usize, gh: usize, out_val: u16) -> Vec<i32> {
    let nc = gw * gh;
    for c in 0..nc {
        let v = d[c].to_u16();
        wm[c] = u8::from(v == 0 || v == out_val);
    }
    let vw = (gw + 1) as i32;
    let mut edges: Vec<i32> = Vec::new();
    for j in 0..gh {
        let row = j * gw;
        let v0 = (j as i32) * vw;
        let v1 = v0 + vw;
        if wm[row] == 1 {
            edges.push(v1);
            edges.push(v0);
        }
        for i in 0..(gw - 1) {
            let l = wm[row + i];
            let r = wm[row + i + 1];
            if l != r {
                let ii = i as i32 + 1;
                if l != 0 {
                    edges.push(v0 + ii);
                    edges.push(v1 + ii);
                } else {
                    edges.push(v1 + ii);
                    edges.push(v0 + ii);
                }
            }
        }
        if wm[row + gw - 1] == 1 {
            edges.push(v0 + gw as i32);
            edges.push(v1 + gw as i32);
        }
    }
    for i in 0..gw {
        if wm[i] == 1 {
            edges.push(i as i32);
            edges.push(i as i32 + 1);
        }
    }
    for j in 0..(gh - 1) {
        let row = j * gw;
        let row1 = row + gw;
        let v1 = (j as i32 + 1) * vw;
        for i in 0..gw {
            let dn = wm[row + i];
            let up = wm[row1 + i];
            if dn != up {
                let ii = i as i32;
                if up != 0 {
                    edges.push(v1 + ii);
                    edges.push(v1 + ii + 1);
                } else {
                    edges.push(v1 + ii + 1);
                    edges.push(v1 + ii);
                }
            }
        }
    }
    let last_row = (gh - 1) * gw;
    let v1 = (gh as i32) * vw;
    for i in 0..gw {
        if wm[last_row + i] == 1 {
            edges.push(v1 + i as i32 + 1);
            edges.push(v1 + i as i32);
        }
    }
    edges
}

#[wasm_bindgen]
pub fn extract_coast_edges_u8(d: &[u8], wm: &mut [u8], gw: u32, gh: u32, out_val: u16) -> Vec<i32> {
    extract_coast_edges_impl(d, wm, gw as usize, gh as usize, out_val)
}

#[wasm_bindgen]
pub fn extract_coast_edges_u16(d: &[u16], wm: &mut [u8], gw: u32, gh: u32, out_val: u16) -> Vec<i32> {
    extract_coast_edges_impl(d, wm, gw as usize, gh as usize, out_val)
}

#[allow(clippy::too_many_arguments)]
fn extract_border_edges_impl<T: GridCell>(
    d: &[T],
    near_t: &[u8],
    held: &[u8],
    gw: usize,
    gh: usize,
    out_val: u16,
    all_z: bool,
    whole_share: f64,
    tot: &mut [f64],
    got: &mut [f64],
    whole: &mut [u8],
) -> Vec<i32> {
    tot.fill(0.0);
    got.fill(0.0);
    whole.fill(0);
    for j in 0..gh {
        let row = j * gw;
        for i in 0..(gw - 1) {
            let c = row + i;
            let p = d[c].to_u16();
            let q = d[c + 1].to_u16();
            if p != q && p > 0 && p < out_val && q > 0 && q < out_val {
                let pu = p as usize;
                let qu = q as usize;
                tot[pu] += 1.0;
                tot[qu] += 1.0;
                if (held[pu] == 1 || held[qu] == 1) && (all_z || near_t[c] == 1 || near_t[c + 1] == 1) {
                    got[pu] += 1.0;
                    got[qu] += 1.0;
                }
            }
        }
    }
    for j in 0..(gh - 1) {
        let row = j * gw;
        for i in 0..gw {
            let c = row + i;
            let d2 = c + gw;
            let p = d[c].to_u16();
            let q = d[d2].to_u16();
            if p != q && p > 0 && p < out_val && q > 0 && q < out_val {
                let pu = p as usize;
                let qu = q as usize;
                tot[pu] += 1.0;
                tot[qu] += 1.0;
                if (held[pu] == 1 || held[qu] == 1) && (all_z || near_t[c] == 1 || near_t[d2] == 1) {
                    got[pu] += 1.0;
                    got[qu] += 1.0;
                }
            }
        }
    }
    for z in 1..(out_val as usize) {
        if held[z] == 1 && tot[z] > 0.0 && got[z] > whole_share * tot[z] {
            whole[z] = 1;
        }
    }
    let vw = (gw + 1) as i32;
    let mut edges: Vec<i32> = Vec::new();
    for j in 0..gh {
        let row = j * gw;
        let v0 = (j as i32) * vw;
        let v1 = v0 + vw;
        for i in 0..(gw - 1) {
            let c = row + i;
            let p = d[c].to_u16();
            let q = d[c + 1].to_u16();
            if p != q && p > 0 && p < out_val && q > 0 && q < out_val {
                let pu = p as usize;
                let qu = q as usize;
                if ((held[pu] == 1 || held[qu] == 1) && (all_z || near_t[c] == 1 || near_t[c + 1] == 1))
                    || whole[pu] == 1
                    || whole[qu] == 1
                {
                    let ii = i as i32 + 1;
                    edges.push(v0 + ii);
                    edges.push(v1 + ii);
                }
            }
        }
    }
    for j in 0..(gh - 1) {
        let row = j * gw;
        let v1 = (j as i32 + 1) * vw;
        for i in 0..gw {
            let c = row + i;
            let d2 = c + gw;
            let p = d[c].to_u16();
            let q = d[d2].to_u16();
            if p != q && p > 0 && p < out_val && q > 0 && q < out_val {
                let pu = p as usize;
                let qu = q as usize;
                if ((held[pu] == 1 || held[qu] == 1) && (all_z || near_t[c] == 1 || near_t[d2] == 1))
                    || whole[pu] == 1
                    || whole[qu] == 1
                {
                    let ii = i as i32;
                    edges.push(v1 + ii);
                    edges.push(v1 + ii + 1);
                }
            }
        }
    }
    edges
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn extract_border_edges_u8(
    d: &[u8], near_t: &[u8], held: &[u8],
    gw: u32, gh: u32, out_val: u16, all_z: bool, whole_share: f64,
    tot: &mut [f64], got: &mut [f64], whole: &mut [u8],
) -> Vec<i32> {
    extract_border_edges_impl(d, near_t, held, gw as usize, gh as usize, out_val, all_z, whole_share, tot, got, whole)
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn extract_border_edges_u16(
    d: &[u16], near_t: &[u8], held: &[u8],
    gw: u32, gh: u32, out_val: u16, all_z: bool, whole_share: f64,
    tot: &mut [f64], got: &mut [f64], whole: &mut [u8],
) -> Vec<i32> {
    extract_border_edges_impl(d, near_t, held, gw as usize, gh as usize, out_val, all_z, whole_share, tot, got, whole)
}

// ---- rubberSheet solver in WASM (sheet.ts, T-2589 stage 5) ----

/// `sheet.ts::bound(F)`: sweeps forward and back raising the low side of neighbouring nodes.
#[wasm_bindgen]
pub fn bound_field_wasm(f_arr: &mut [f64], dirty: &mut [u8], gw: u32, gh: u32, h: f64, d_opt: f64, max_step: f64) {
    let gw = gw as usize;
    let gh = gh as usize;
    let gx = gw - 1;
    let gy = gh - 1;
    let c = std::f64::consts::LN_2 / d_opt;
    let lstep = max_step.ln();
    let cs = c * h;
    let cd = c * h * std::f64::consts::SQRT_2;
    let ld = lstep * std::f64::consts::SQRT_2;
    const OFF: [(isize, isize, bool); 8] = [
        (1, 0, false),
        (0, 1, false),
        (1, 1, true),
        (1, -1, true),
        (-1, 0, false),
        (0, -1, false),
        (-1, -1, true),
        (-1, 1, true),
    ];
    for sweep in 0..24 {
        let fwd = (sweep & 1) == 0;
        let mut any = 0usize;
        for jj in 0..gh {
            let j = if fwd { jj } else { gh - 1 - jj };
            let jrow = j * gw;
            for ii in 0..gw {
                let i = if fwd { ii } else { gw - 1 - ii };
                let v = jrow + i;
                if dirty[v] == 0 {
                    continue;
                }
                dirty[v] = 0;
                let mut f = f_arr[v];
                let mut moved = false;
                for &(di, dj, diag) in &OFF {
                    let a = i as isize + di;
                    let b = j as isize + dj;
                    if a < 0 || b < 0 || a >= gw as isize || b >= gh as isize {
                        continue;
                    }
                    let fu = f_arr[(b as usize) * gw + a as usize];
                    if fu <= f {
                        continue;
                    }
                    let c_step = if diag { cd } else { cs };
                    let l_step = if diag { ld } else { lstep };
                    let need = (fu - c_step * ((fu + f) * 0.5).exp()).max(fu - l_step);
                    if need > f + 1e-9 {
                        f = need;
                        moved = true;
                    }
                }
                if !moved {
                    continue;
                }
                f_arr[v] = f;
                any += 1;
                let b0 = j.saturating_sub(1);
                let b1 = gy.min(j + 1);
                let a0 = i.saturating_sub(1);
                let a1 = gx.min(i + 1);
                for b in b0..=b1 {
                    let row = b * gw;
                    for a in a0..=a1 {
                        dirty[row + a] = 1;
                    }
                }
                dirty[v] = 0;
            }
        }
        if any == 0 {
            break;
        }
    }
}

struct BsrMat {
    n: usize,
    rs: Vec<usize>,
    col: Vec<usize>,
    val: Vec<f64>,
    dg: Vec<usize>,
    inv: Vec<f64>,
}

struct ProlMat {
    rs: Vec<usize>,
    col: Vec<usize>,
    w: Vec<f64>,
    ts: Vec<usize>,
    tcol: Vec<usize>,
    tw: Vec<f64>,
}

struct LevelBuf {
    x: Vec<f64>,
    b: Vec<f64>,
    r: Vec<f64>,
}

struct TriConsts {
    rows: [[[f64; 6]; 4]; 2],
    rp: [[[f64; 6]; 4]; 2],
    rq: [[[f64; 6]; 4]; 2],
    ga: [[f64; 36]; 2],
    gs: [[f64; 36]; 2],
}

fn build_tri_consts() -> TriConsts {
    let mut rows = [[[0.0f64; 6]; 4]; 2];
    let mut rp = [[[0.0f64; 6]; 4]; 2];
    let mut rq = [[[0.0f64; 6]; 4]; 2];
    let mut ga = [[0.0f64; 36]; 2];
    let mut gs = [[0.0f64; 36]; 2];
    for tri in 0..2 {
        let (p0, p1, q0, q1) = if tri == 0 { (1, 0, 2, 1) } else { (1, 2, 2, 0) };
        let mut add = |row: usize, corner: usize, xy: usize, v: f64, along: usize| {
            rows[tri][row][corner * 2 + xy] += v;
            if along == 0 {
                rp[tri][row][corner * 2 + xy] += v;
            } else {
                rq[tri][row][corner * 2 + xy] += v;
            }
        };
        add(0, p0, 0, 1.0, 0); add(0, p1, 0, -1.0, 0); add(0, q0, 1, -1.0, 1); add(0, q1, 1, 1.0, 1);
        add(1, q0, 0, 1.0, 1); add(1, q1, 0, -1.0, 1); add(1, p0, 1, 1.0, 0); add(1, p1, 1, -1.0, 0);
        add(2, p0, 0, 0.5, 0); add(2, p1, 0, -0.5, 0); add(2, q0, 1, 0.5, 1); add(2, q1, 1, -0.5, 1);
        add(3, p0, 1, 0.5, 0); add(3, p1, 1, -0.5, 0); add(3, q0, 0, -0.5, 1); add(3, q1, 0, 0.5, 1);
        for k in [0usize, 1] {
            for p in 0..6 {
                for q in 0..6 {
                    ga[tri][p * 6 + q] += rows[tri][k][p] * rows[tri][k][q];
                }
            }
        }
        for k in [2usize, 3] {
            for p in 0..6 {
                for q in 0..6 {
                    gs[tri][p * 6 + q] += rows[tri][k][p] * rows[tri][k][q];
                }
            }
        }
    }
    TriConsts { rows, rp, rq, ga, gs }
}

fn mul_bsr(a: &BsrMat, x: &[f64], y: &mut [f64]) {
    let n = a.n;
    let rs = a.rs.as_ptr();
    let col = a.col.as_ptr();
    let val = a.val.as_ptr();
    let xp = x.as_ptr();
    let yp = y.as_mut_ptr();
    unsafe {
        for i in 0..n {
            let mut sa = 0.0f64;
            let mut sb = 0.0f64;
            let k0 = *rs.add(i);
            let k1 = *rs.add(i + 1);
            let mut v = 4 * k0;
            for k in k0..k1 {
                let j = 2 * *col.add(k);
                let xj = *xp.add(j);
                let yj = *xp.add(j + 1);
                sa += *val.add(v) * xj + *val.add(v + 1) * yj;
                sb += *val.add(v + 2) * xj + *val.add(v + 3) * yj;
                v += 4;
            }
            *yp.add(2 * i) = sa;
            *yp.add(2 * i + 1) = sb;
        }
    }
}

fn inv_diag_bsr(a: &mut BsrMat) {
    for i in 0..a.n {
        let v = a.dg[i] * 4;
        let mut aa = a.val[v];
        let mut bb = a.val[v + 1];
        let mut cc = a.val[v + 2];
        let mut dd = a.val[v + 3];
        if aa.abs() + dd.abs() < 1e-300 {
            aa = 1.0;
            dd = 1.0;
            bb = 0.0;
            cc = 0.0;
        }
        let det = aa * dd - bb * cc;
        let k = i * 4;
        a.inv[k] = dd / det;
        a.inv[k + 1] = -bb / det;
        a.inv[k + 2] = -cc / det;
        a.inv[k + 3] = aa / det;
    }
}

fn gs_bsr(a: &BsrMat, x: &mut [f64], r: &[f64], forward: bool) {
    let n = a.n;
    let rs = a.rs.as_ptr();
    let col = a.col.as_ptr();
    let val = a.val.as_ptr();
    let dg = a.dg.as_ptr();
    let inv = a.inv.as_ptr();
    let xp = x.as_mut_ptr();
    let rp = r.as_ptr();
    unsafe {
        if forward {
            for i in 0..n {
                let mut sa = *rp.add(2 * i);
                let mut sb = *rp.add(2 * i + 1);
                let di = *dg.add(i);
                let k0 = *rs.add(i);
                let k1 = *rs.add(i + 1);
                for k in k0..k1 {
                    if k == di { continue; }
                    let j = 2 * *col.add(k);
                    let v = 4 * k;
                    let xj = *xp.add(j);
                    let yj = *xp.add(j + 1);
                    sa -= *val.add(v) * xj + *val.add(v + 1) * yj;
                    sb -= *val.add(v + 2) * xj + *val.add(v + 3) * yj;
                }
                let q = i * 4;
                *xp.add(2 * i) = *inv.add(q) * sa + *inv.add(q + 1) * sb;
                *xp.add(2 * i + 1) = *inv.add(q + 2) * sa + *inv.add(q + 3) * sb;
            }
        } else {
            for i in (0..n).rev() {
                let mut sa = *rp.add(2 * i);
                let mut sb = *rp.add(2 * i + 1);
                let di = *dg.add(i);
                let k0 = *rs.add(i);
                let k1 = *rs.add(i + 1);
                for k in k0..k1 {
                    if k == di { continue; }
                    let j = 2 * *col.add(k);
                    let v = 4 * k;
                    let xj = *xp.add(j);
                    let yj = *xp.add(j + 1);
                    sa -= *val.add(v) * xj + *val.add(v + 1) * yj;
                    sb -= *val.add(v + 2) * xj + *val.add(v + 3) * yj;
                }
                let q = i * 4;
                *xp.add(2 * i) = *inv.add(q) * sa + *inv.add(q + 1) * sb;
                *xp.add(2 * i + 1) = *inv.add(q + 2) * sa + *inv.add(q + 3) * sb;
            }
        }
    }
}

/// Per-level solver for `sheet.ts::rubberSheet` (`tighten`, `assemble`, `galerkin`, `pcg` + multigrid V-cycle).
#[wasm_bindgen]
pub struct SheetProbSolver {
    n_f: usize,
    nt: usize,
    h: f64,
    pin_v: usize,
    pin_f: usize,
    w_fold: f64,
    lo: f64,
    tight_from: f64,
    hold_turn: bool,
    turn_hold: f64,
    tv: Vec<usize>,
    tside: Vec<f64>,
    cell_a: Vec<f64>,
    cell_s: Vec<f64>,
    cell_k0: Vec<f64>,
    size_t: Vec<f64>,
    kx: Vec<f64>,
    ky: Vec<f64>,
    e_s: Vec<usize>,
    e_c: Vec<usize>,
    e_f: Vec<usize>,
    e_w: Vec<f64>,
    s_s: Vec<usize>,
    s_slot: Vec<usize>,
    guard: Vec<f64>,
    rhs: Vec<f64>,
    levels: Vec<BsrMat>,
    prols: Vec<ProlMat>,
    bufs: Vec<LevelBuf>,
    chol: Vec<f64>,
    chol_m: usize,
    chol_y: Vec<f64>,
    // reusable PCG vectors
    pcg_r: Vec<f64>,
    pcg_z: Vec<f64>,
    pcg_p: Vec<f64>,
    pcg_qv: Vec<f64>,
    consts: TriConsts,
}

#[wasm_bindgen]
impl SheetProbSolver {
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_f: u32,
        nt: u32,
        h: f64,
        pin_v: u32,
        pin_f: u32,
        w_fold: f64,
        lo: f64,
        tight_from: f64,
        hold_turn: bool,
        turn_hold: f64,
        tv: &[i32],
        tside: &[f64],
        cell_a: &[f64],
        cell_s: &[f64],
        cell_k0: &[f64],
        size_t: &[f64],
        kx: &[f64],
        ky: &[f64],
        e_s: &[i32],
        e_c: &[i32],
        e_f: &[i32],
        e_w: &[f64],
        s_s: &[i32],
        s_slot: &[i32],
        a_rs: &[i32],
        a_col: &[i32],
        a_dg: &[i32],
    ) -> SheetProbSolver {
        let n_f = n_f as usize;
        let nt = nt as usize;
        let nnz = a_col.len();
        let top = BsrMat {
            n: n_f,
            rs: a_rs.iter().map(|&v| v as usize).collect(),
            col: a_col.iter().map(|&v| v as usize).collect(),
            val: vec![0.0; nnz * 4],
            dg: a_dg.iter().map(|&v| v as usize).collect(),
            inv: vec![0.0; n_f * 4],
        };
        let top_buf = LevelBuf { x: vec![0.0; n_f * 2], b: vec![0.0; n_f * 2], r: vec![0.0; n_f * 2] };
        SheetProbSolver {
            n_f,
            nt,
            h,
            pin_v: pin_v as usize,
            pin_f: pin_f as usize,
            w_fold,
            lo,
            tight_from,
            hold_turn,
            turn_hold,
            tv: tv.iter().map(|&v| v as usize).collect(),
            tside: tside.to_vec(),
            cell_a: cell_a.to_vec(),
            cell_s: cell_s.to_vec(),
            cell_k0: cell_k0.to_vec(),
            size_t: size_t.to_vec(),
            kx: kx.to_vec(),
            ky: ky.to_vec(),
            e_s: e_s.iter().map(|&v| v as usize).collect(),
            e_c: e_c.iter().map(|&v| v as usize).collect(),
            e_f: e_f.iter().map(|&v| v as usize).collect(),
            e_w: e_w.to_vec(),
            s_s: s_s.iter().map(|&v| v as usize).collect(),
            s_slot: s_slot.iter().map(|&v| v as usize).collect(),
            guard: vec![0.0; nt],
            rhs: vec![0.0; n_f * 2],
            levels: vec![top],
            prols: Vec::new(),
            bufs: vec![top_buf],
            chol: Vec::new(),
            chol_m: 0,
            chol_y: Vec::new(),
            pcg_r: vec![0.0; n_f * 2],
            pcg_z: vec![0.0; n_f * 2],
            pcg_p: vec![0.0; n_f * 2],
            pcg_qv: vec![0.0; n_f * 2],
            consts: build_tri_consts(),
        }
    }

    /// Add one coarser level (called from e = d - 1 down to 0).
    #[allow(clippy::too_many_arguments)]
    pub fn add_coarse_level(
        &mut self,
        n: u32,
        rs: &[i32],
        col: &[i32],
        dg: &[i32],
        p_rs: &[i32],
        p_col: &[i32],
        p_w: &[f64],
        p_ts: &[i32],
        p_tcol: &[i32],
        p_tw: &[f64],
    ) {
        let n = n as usize;
        let nnz = col.len();
        self.levels.insert(0, BsrMat {
            n,
            rs: rs.iter().map(|&v| v as usize).collect(),
            col: col.iter().map(|&v| v as usize).collect(),
            val: vec![0.0; nnz * 4],
            dg: dg.iter().map(|&v| v as usize).collect(),
            inv: vec![0.0; n * 4],
        });
        self.bufs.insert(0, LevelBuf { x: vec![0.0; n * 2], b: vec![0.0; n * 2], r: vec![0.0; n * 2] });
        self.prols.insert(0, ProlMat {
            rs: p_rs.iter().map(|&v| v as usize).collect(),
            col: p_col.iter().map(|&v| v as usize).collect(),
            w: p_w.to_vec(),
            ts: p_ts.iter().map(|&v| v as usize).collect(),
            tcol: p_tcol.iter().map(|&v| v as usize).collect(),
            tw: p_tw.to_vec(),
        });
    }

    pub fn set_size_t(&mut self, size_t: &[f64]) {
        self.size_t.copy_from_slice(size_t);
    }

    pub fn set_guard(&mut self, guard: &[f64]) {
        self.guard.copy_from_slice(guard);
    }

    pub fn get_guard(&self) -> Vec<f64> {
        self.guard.clone()
    }

    pub fn tighten(&mut self, qx: &[f64], qy: &[f64]) -> bool {
        let mut any = false;
        let h = self.h;
        let w_fold = self.w_fold;
        let lo = self.lo;
        let tight_from = self.tight_from;
        for t in 0..self.nt {
            let c = t >> 1;
            let s = self.tside[t] * h;
            let a = self.tv[3 * t];
            let b = self.tv[3 * t + 1];
            let cc = self.tv[3 * t + 2];
            let sz = self.size_t[c];
            let (mut ja, mut jb, mut jc, mut jd) = if (t & 1) != 0 {
                ((qx[b] - qx[cc]) / s, (qx[cc] - qx[a]) / s, (qy[b] - qy[cc]) / s, (qy[cc] - qy[a]) / s)
            } else {
                ((qx[b] - qx[a]) / s, (qx[cc] - qx[b]) / s, (qy[b] - qy[a]) / s, (qy[cc] - qy[b]) / s)
            };
            let kx = self.kx[c];
            let ky = self.ky[c];
            ja /= kx;
            jc /= kx;
            jb /= ky;
            jd /= ky;
            let ee = (ja + jd) * 0.5;
            let he = (jc - jb) * 0.5;
            let ce = (ee * ee + he * he).sqrt();
            let ua = (ja - jd) * 0.5;
            let ub = (jb + jc) * 0.5;
            let un = (ua * ua + ub * ub).sqrt();
            let g1 = ((un / ce.max(1e-12) - 0.4) / 0.5).clamp(0.0, 1.0);
            let g2 = ((lo * sz - ce) / (lo * sz)).clamp(0.0, 1.0);
            let gm = g1.max(g2);
            let w = w_fold * gm * gm;
            if w > 1.1 * self.guard[t] + 0.01 * w_fold && (un >= tight_from * ce || ce < lo * sz) {
                self.guard[t] = w;
                any = true;
            }
        }
        any
    }

    pub fn assemble(&mut self, qx: &[f64], qy: &[f64], keep: f64, has_keep: bool, matrix: bool) -> u32 {
        let top_idx = self.levels.len() - 1;
        let a_mat = &mut self.levels[top_idx];
        if matrix {
            a_mat.val.fill(0.0);
        }
        self.rhs.fill(0.0);
        let mut near_fold = 0u32;
        let h = self.h;
        let h2 = h * h;
        let w_fold = self.w_fold;
        let lo = self.lo;
        let hold_turn = self.hold_turn;
        let turn_hold = self.turn_hold;
        let mut loc = [0.0f64; 36];
        let mut lb = [0.0f64; 6];
        let mut r_r = [[0.0f64; 6]; 4];
        let mut r_ga = [0.0f64; 36];
        let mut r_gs = [0.0f64; 36];

        for t in 0..self.nt {
            let c = t >> 1;
            let sz = self.size_t[c];
            let s = self.tside[t] * h;
            let a = self.tv[3 * t];
            let b = self.tv[3 * t + 1];
            let cc = self.tv[3 * t + 2];
            let tri = t & 1;
            let (mut ja, mut jb, mut jc, mut jd) = if tri != 0 {
                ((qx[b] - qx[cc]) / s, (qx[cc] - qx[a]) / s, (qy[b] - qy[cc]) / s, (qy[cc] - qy[a]) / s)
            } else {
                ((qx[b] - qx[a]) / s, (qx[cc] - qx[b]) / s, (qy[b] - qy[a]) / s, (qy[cc] - qy[b]) / s)
            };
            let kx = self.kx[c];
            let ky = self.ky[c];
            let rest = kx != 1.0 || ky != 1.0;
            if rest {
                ja /= kx;
                jc /= kx;
                jb /= ky;
                jd /= ky;
            }
            let ee = (ja + jd) * 0.5;
            let he = (jc - jb) * 0.5;
            let ce = (ee * ee + he * he).sqrt();
            if has_keep {
                let ua = (ja - jd) * 0.5;
                let ub = (jb + jc) * 0.5;
                let un = (ua * ua + ub * ub).sqrt();
                let g1 = ((un / ce.max(1e-12) - 0.4) / 0.5).clamp(0.0, 1.0);
                let g2 = ((lo * sz - ce) / (lo * sz)).clamp(0.0, 1.0);
                let gm = g1.max(g2);
                self.guard[t] = if keep >= 0.0 {
                    (w_fold * gm * gm).max(keep * self.guard[t])
                } else {
                    (1.0 + keep) * self.guard[t] - keep * w_fold * gm * gm
                };
            }
            let gd = self.guard[t];
            if gd > 0.1 * w_fold {
                near_fold += 1;
            }
            if rest {
                let ix = 1.0 / kx;
                let iy = 1.0 / ky;
                for k in 0..4 {
                    for p in 0..6 {
                        r_r[k][p] = self.consts.rp[tri][k][p] * ix + self.consts.rq[tri][k][p] * iy;
                    }
                }
                if matrix {
                    for p in 0..6 {
                        for q in 0..6 {
                            r_ga[p * 6 + q] = r_r[0][p] * r_r[0][q] + r_r[1][p] * r_r[1][q];
                            r_gs[p * 6 + q] = r_r[2][p] * r_r[2][q] + r_r[3][p] * r_r[3][q];
                        }
                    }
                }
            }
            let ws = (self.cell_s[c] + gd) / h2;
            let r2 = if rest { &r_r[2] } else { &self.consts.rows[tri][2] };
            let r3 = if rest { &r_r[3] } else { &self.consts.rows[tri][3] };
            let ct = if ce > 1e-12 { ee / ce } else { 1.0 };
            let st = if ce > 1e-12 { he / ce } else { 0.0 };
            let f2 = ws * s * sz * ct;
            let f3 = ws * s * sz * st;
            for k in 0..6 {
                lb[k] = f2 * r2[k] + f3 * r3[k];
            }
            if matrix {
                let wa = (self.cell_a[c] + gd) / h2;
                let ga = if rest { &r_ga } else { &self.consts.ga[tri] };
                let gs = if rest { &r_gs } else { &self.consts.gs[tri] };
                for k in 0..36 {
                    loc[k] = wa * ga[k] + ws * gs[k];
                }
                if hold_turn {
                    let wr = (turn_hold * self.cell_k0[c]) / h2;
                    if wr > 0.0 {
                        for p in 0..6 {
                            let wr_p = wr * r3[p];
                            for q in 0..6 {
                                loc[p * 6 + q] += wr_p * r3[q];
                            }
                        }
                    }
                }
            }
            let e0 = self.e_s[t];
            let e1 = self.e_s[t + 1];
            let m = e1 - e0;
            for kp in e0..e1 {
                let fp = 2 * self.e_f[kp];
                let wp = self.e_w[kp];
                let cp = self.e_c[kp];
                self.rhs[fp] += wp * lb[2 * cp];
                self.rhs[fp + 1] += wp * lb[2 * cp + 1];
                if !matrix {
                    continue;
                }
                let base = self.s_s[t] + (kp - e0) * m;
                let cp12 = 12 * cp;
                for kq in e0..e1 {
                    let w = wp * self.e_w[kq];
                    let sl = self.s_slot[base + kq - e0] * 4;
                    let r0 = cp12 + 2 * self.e_c[kq];
                    let r1 = r0 + 6;
                    a_mat.val[sl] += w * loc[r0];
                    a_mat.val[sl + 1] += w * loc[r0 + 1];
                    a_mat.val[sl + 2] += w * loc[r1];
                    a_mat.val[sl + 3] += w * loc[r1 + 1];
                }
            }
        }
        const PIN: f64 = 1e-4;
        let fp = self.pin_f;
        let v = self.pin_v;
        if matrix {
            let sl = a_mat.dg[fp] * 4;
            a_mat.val[sl] += PIN;
            a_mat.val[sl + 3] += PIN;
        }
        self.rhs[2 * fp] += PIN * qx[v];
        self.rhs[2 * fp + 1] += PIN * qy[v];
        near_fold
    }

    pub fn inv_diag_top(&mut self) {
        let top = self.levels.len() - 1;
        inv_diag_bsr(&mut self.levels[top]);
    }

    pub fn galerkin(&mut self) {
        let d = self.levels.len() - 1;
        let max_n = self.levels.iter().map(|l| l.n).max().unwrap_or(0);
        let mut mark = vec![0usize; max_n + 1];
        for e in (0..d).rev() {
            let (coarse_slice, fine_slice) = self.levels.split_at_mut(e + 1);
            let c_mat = &mut coarse_slice[e];
            let f_mat = &fine_slice[0];
            let pr = &self.prols[e];
            c_mat.val.fill(0.0);
            let val = c_mat.val.as_mut_ptr();
            let fv = f_mat.val.as_ptr();
            for ii in 0..c_mat.n {
                for k in c_mat.rs[ii]..c_mat.rs[ii + 1] {
                    mark[c_mat.col[k]] = 4 * k;
                }
                for t in pr.ts[ii]..pr.ts[ii + 1] {
                    let i = pr.tcol[t];
                    let p_i = pr.tw[t];
                    let k0 = f_mat.rs[i];
                    let k1 = f_mat.rs[i + 1];
                    let mut v = 4 * k0;
                    for k in k0..k1 {
                        let j = f_mat.col[k];
                        let (a0, a1, a2, a3) = unsafe {
                            (p_i * *fv.add(v), p_i * *fv.add(v + 1), p_i * *fv.add(v + 2), p_i * *fv.add(v + 3))
                        };
                        for u in pr.rs[j]..pr.rs[j + 1] {
                            let w = pr.w[u];
                            let q = mark[pr.col[u]];
                            unsafe {
                                *val.add(q) += w * a0;
                                *val.add(q + 1) += w * a1;
                                *val.add(q + 2) += w * a2;
                                *val.add(q + 3) += w * a3;
                            }
                        }
                        v += 4;
                    }
                }
            }
            inv_diag_bsr(c_mat);
        }
        inv_diag_bsr(&mut self.levels[d]);

        // dense Cholesky on coarsest level 0
        let c0 = &self.levels[0];
        let m = c0.n * 2;
        self.chol_m = m;
        self.chol.resize(m * m, 0.0);
        self.chol.fill(0.0);
        self.chol_y.resize(m, 0.0);
        for i in 0..c0.n {
            for k in c0.rs[i]..c0.rs[i + 1] {
                let j = c0.col[k];
                let v = k * 4;
                self.chol[2 * i * m + 2 * j] += c0.val[v];
                self.chol[2 * i * m + 2 * j + 1] += c0.val[v + 1];
                self.chol[(2 * i + 1) * m + 2 * j] += c0.val[v + 2];
                self.chol[(2 * i + 1) * m + 2 * j + 1] += c0.val[v + 3];
            }
        }
        let mut tr = 0.0f64;
        for i in 0..m {
            tr += self.chol[i * m + i];
        }
        let ridge = (1e-9 * tr) / (m as f64) + 1e-300;
        for i in 0..m {
            self.chol[i * m + i] += ridge;
        }
        for i in 0..m {
            for j in 0..=i {
                let mut s = self.chol[i * m + j];
                let ri = i * m;
                let rj = j * m;
                for k in 0..j {
                    s -= self.chol[ri + k] * self.chol[rj + k];
                }
                self.chol[ri + j] = if i == j { s.max(1e-300).sqrt() } else { s / self.chol[rj + j] };
            }
        }
    }

    fn vcycle_at(&mut self, d: usize) {
        if d == 0 {
            let m = self.chol_m;
            let buf0 = &mut self.bufs[0];
            let b = &buf0.b;
            let x = &mut buf0.x;
            for i in 0..m {
                let mut s = b[i];
                let ri = i * m;
                for k in 0..i {
                    s -= self.chol[ri + k] * self.chol_y[k];
                }
                self.chol_y[i] = s / self.chol[ri + i];
            }
            for i in (0..m).rev() {
                let mut s = self.chol_y[i];
                for k in (i + 1)..m {
                    s -= self.chol[k * m + i] * x[k];
                }
                x[i] = s / self.chol[i * m + i];
            }
            return;
        }
        {
            let c = &self.levels[d];
            let b_buf = &mut self.bufs[d];
            b_buf.x.fill(0.0);
            gs_bsr(c, &mut b_buf.x, &b_buf.b, true);
            mul_bsr(c, &b_buf.x, &mut b_buf.r);
            for u in 0..b_buf.r.len() {
                b_buf.r[u] = b_buf.b[u] - b_buf.r[u];
            }
        }
        {
            let pr = &self.prols[d - 1];
            let nc = self.levels[d - 1].n;
            let (coarse_bufs, fine_bufs) = self.bufs.split_at_mut(d);
            let br = &fine_bufs[0].r;
            let db = &mut coarse_bufs[d - 1].b;
            for ii in 0..nc {
                let mut a = 0.0f64;
                let mut b = 0.0f64;
                for t in pr.ts[ii]..pr.ts[ii + 1] {
                    let i = 2 * pr.tcol[t];
                    let w = pr.tw[t];
                    a += w * br[i];
                    b += w * br[i + 1];
                }
                db[2 * ii] = a;
                db[2 * ii + 1] = b;
            }
        }
        self.vcycle_at(d - 1);
        {
            let pr = &self.prols[d - 1];
            let nf = self.levels[d].n;
            let (coarse_bufs, fine_bufs) = self.bufs.split_at_mut(d);
            let dx = &coarse_bufs[d - 1].x;
            let bx = &mut fine_bufs[0].x;
            for i in 0..nf {
                let mut a = 0.0f64;
                let mut b = 0.0f64;
                for u in pr.rs[i]..pr.rs[i + 1] {
                    let jj = 2 * pr.col[u];
                    let w = pr.w[u];
                    a += w * dx[jj];
                    b += w * dx[jj + 1];
                }
                bx[2 * i] += a;
                bx[2 * i + 1] += b;
            }
        }
        {
            let c = &self.levels[d];
            let b_buf = &mut self.bufs[d];
            gs_bsr(c, &mut b_buf.x, &b_buf.b, false);
        }
    }

    pub fn pcg(&mut self, x: &mut [f64], tol: f64, max_it: u32) -> u32 {
        let m = self.n_f * 2;
        let top = self.levels.len() - 1;
        mul_bsr(&self.levels[top], x, &mut self.pcg_qv);
        let mut bn = 0.0f64;
        for i in 0..m {
            self.pcg_r[i] = self.rhs[i] - self.pcg_qv[i];
            bn += self.rhs[i] * self.rhs[i];
        }
        bn = bn.sqrt();
        if bn == 0.0 {
            bn = 1.0;
        }
        self.bufs[top].b.copy_from_slice(&self.pcg_r);
        self.vcycle_at(top);
        self.pcg_z.copy_from_slice(&self.bufs[top].x);
        self.pcg_p.copy_from_slice(&self.pcg_z);
        let mut rz = 0.0f64;
        for i in 0..m {
            rz += self.pcg_r[i] * self.pcg_z[i];
        }
        let mut it = 0u32;
        while it < max_it {
            mul_bsr(&self.levels[top], &self.pcg_p, &mut self.pcg_qv);
            let mut pq = 0.0f64;
            for i in 0..m {
                pq += self.pcg_p[i] * self.pcg_qv[i];
            }
            let al = rz / pq;
            let mut rn = 0.0f64;
            for i in 0..m {
                x[i] += al * self.pcg_p[i];
                self.pcg_r[i] -= al * self.pcg_qv[i];
                rn += self.pcg_r[i] * self.pcg_r[i];
            }
            if rn.sqrt() / bn < tol {
                it += 1;
                break;
            }
            self.bufs[top].b.copy_from_slice(&self.pcg_r);
            self.vcycle_at(top);
            self.pcg_z.copy_from_slice(&self.bufs[top].x);
            let mut rz2 = 0.0f64;
            for i in 0..m {
                rz2 += self.pcg_r[i] * self.pcg_z[i];
            }
            let be = rz2 / rz;
            rz = rz2;
            for i in 0..m {
                self.pcg_p[i] = self.pcg_z[i] + be * self.pcg_p[i];
            }
            it += 1;
        }
        it
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// a lattice of land and water links, with a few stations' corner terms, as carryMatrix makes it
    fn problem(nx: usize, ny: usize) -> (Vec<f64>, Vec<f64>) {
        let n = nx * ny;
        let mut a = vec![0.0; 9 * n];
        let lam = |i: usize, j: usize| if (i * 7 + j * 3) % 11 < 6 { 5.0 } else { 0.004 };
        for j in 0..ny {
            for i in 0..nx {
                let v = j * nx + i;
                if i + 1 < nx {
                    let l = lam(i, j);
                    a[v * 9 + 4] += l;
                    a[(v + 1) * 9 + 4] += l;
                    a[v * 9 + 5] -= l;
                    a[(v + 1) * 9 + 3] -= l;
                }
                if j + 1 < ny {
                    let l = lam(i + 1, j);
                    a[v * 9 + 4] += l;
                    a[(v + nx) * 9 + 4] += l;
                    a[v * 9 + 7] -= l;
                    a[(v + nx) * 9 + 1] -= l;
                }
            }
        }
        let mut b = vec![0.0; 2 * n];
        for s in 0..9 {
            let (i, j) = (3 + (s * 13) % (nx - 6), 3 + (s * 7) % (ny - 6));
            let nodes = [j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1];
            let w = [0.5, 0.3, 0.2];
            for p in 0..3 {
                for q in 0..3 {
                    let (u, t) = (nodes[p], nodes[q]);
                    let di = (t % nx) as isize - (u % nx) as isize;
                    let dj = (t / nx) as isize - (u / nx) as isize;
                    a[u * 9 + ((dj + 1) * 3 + di + 1) as usize] += w[p] * w[q];
                }
                b[2 * nodes[p]] += w[p] * (s as f64 - 4.0);
                b[2 * nodes[p] + 1] += w[p] * (s as f64 * 0.5 - 1.0);
            }
        }
        (a, b)
    }

    fn residual(nx: usize, ny: usize, a: &[f64], b: &[f64], x: &[f64], ax: usize) -> f64 {
        let (mut r, mut n) = (0.0, 0.0);
        for j in 0..ny {
            for i in 0..nx {
                let v = j * nx + i;
                let mut s = b[2 * v + ax];
                for k in 0..9 {
                    let (ii, jj) = (i as isize + (k % 3) as isize - 1, j as isize + (k / 3) as isize - 1);
                    if ii >= 0 && jj >= 0 && (ii as usize) < nx && (jj as usize) < ny {
                        s -= a[9 * v + k] * x[2 * (jj as usize * nx + ii as usize) + ax];
                    }
                }
                r += s * s;
                n += b[2 * v + ax] * b[2 * v + ax];
            }
        }
        (r / n).sqrt()
    }

    #[test]
    fn carry_solves_both_axes() {
        let (nx, ny) = (47, 38);
        let (a, b) = problem(nx, ny);
        let mut s = CarrySolver::new(nx as u32, ny as u32, a.clone());
        s.multigrid();
        let mut x = vec![0.0; b.len()];
        let it = s.solve(&b, &mut x, 1e-4, 60, true, true);
        assert!(it[0] > 0 && it[0] < 60 && it[1] > 0 && it[1] < 60, "{it:?}");
        assert!(residual(nx, ny, &a, &b, &x, 0) < 1e-4 && residual(nx, ny, &a, &b, &x, 1) < 1e-4);
    }

    #[test]
    fn carry_axes_do_not_mix() {
        // one axis alone gives the same bits as both at once (the JavaScript's own solve relies on it, T-2589)
        let (nx, ny) = (33, 29);
        let (a, b) = problem(nx, ny);
        let mut s = CarrySolver::new(nx as u32, ny as u32, a);
        s.multigrid();
        let mut both = vec![0.0; b.len()];
        s.solve(&b, &mut both, 1e-8, 60, true, true);
        let mut one = vec![0.0; b.len()];
        s.solve(&b, &mut one, 1e-8, 60, true, false);
        s.solve(&b, &mut one, 1e-8, 60, false, true);
        assert!(both.iter().zip(&one).all(|(p, q)| p.to_bits() == q.to_bits()));
    }

    #[test]
    fn carry_reweighted_and_remade() {
        let (nx, ny) = (40, 40);
        let (mut a, b) = problem(nx, ny);
        let mut s = CarrySolver::new(nx as u32, ny as u32, a.clone());
        s.multigrid();
        let mut x = vec![0.0; b.len()];
        s.solve(&b, &mut x, 1e-6, 60, true, true);
        let at = [(5 * nx + 5) * 9 + 4, (5 * nx + 5) * 9 + 5];
        a[at[0]] += 7.0;
        a[at[1]] -= 1.0;
        s.set(&[at[0] as u32, at[1] as u32], &[a[at[0]], a[at[1]]]);
        s.multigrid();
        s.solve(&b, &mut x, 1e-6, 60, true, true);
        assert!(residual(nx, ny, &a, &b, &x, 0) < 1e-6);
    }

    #[test]
    fn lsqr_solves_overdetermined() {
        // min ||A x - b||_2 for a small overdetermined system
        // row 0: x0 = 1, row 1: x1 - x0 = 2, row 2: x1 = 4 -> x0 = 4/3, x1 = 11/3
        let start = [0, 1, 3, 4];
        let col = [0, 0, 1, 1];
        let val = [1.0, -1.0, 1.0, 1.0];
        let b = [1.0, 2.0, 4.0];
        let x0 = [0.0, 0.0];
        let x = lsqr_solve(&start, &col, &val, &b, 2, &x0, 50, 1e-12, 1e-12);
        assert!((x[0] - 4.0 / 3.0).abs() < 1e-10, "{x:?}");
        assert!((x[1] - 11.0 / 3.0).abs() < 1e-10, "{x:?}");
    }

    #[test]
    fn sep_hild_and_project_meet_constraints() {
        // fixed: x0 = 0 (eq), x1 - x0 >= 2; live: x1 - x0 >= 3
        let f_start = vec![0, 1, 3];
        let f_idx = vec![0, 1, 0];
        let f_c = vec![1.0, 1.0, -1.0];
        let f_t = vec![0.0, 2.0];
        let f_eq = vec![1u8, 0u8];
        let f_n2 = vec![1.0, 2.0];
        let f_sq = vec![1.0, 2.0f64.sqrt()];
        let f_mu = vec![0.0, 0.0];
        let f_cap = vec![f64::INFINITY, f64::INFINITY];
        let mut sep = SepSolver::new(f_start, f_idx, f_c, f_t, f_eq, f_n2, f_sq, f_mu, f_cap, 10.0, 2);
        let mut x = vec![0.5, 1.0];
        let mut l_mu = vec![0.0];
        sep.settle_hild(&mut x, &[0, 2], &[1, 0], &[1.0, -1.0], &[3.0], &[0], &[2.0], &[2.0f64.sqrt()], &mut l_mu, 60, 5, 1e-6);
        assert!(x[0].abs() < 1e-5, "{x:?}");
        assert!(x[1] - x[0] >= 3.0 - 1e-5, "{x:?}");
        // apply_fixed_mu restores from X0
        let mut x2 = vec![0.5, 1.0];
        sep.apply_fixed_mu(&mut x2);
        // project with empty live meets fixed
        let mut x3 = vec![0.5, 1.0];
        sep.settle_project(&mut x3, &[0], &[], &[], &[], &[], &[], &[], &mut [], &[], 10, 5, 1e-6);
        assert!(x3[0].abs() < 1e-5 && x3[1] - x3[0] >= 2.0 - 1e-5, "{x3:?}");
    }

    #[test]
    fn chamfer_distances_match_3_4_metric() {
        // 5x5 with center set to 1
        let mut src = vec![0u8; 25];
        src[12] = 1;
        let d = chamfer_wasm(&src, 5, 5, true, 100);
        assert_eq!(d[12], 0);
        assert_eq!(d[11], 3);
        assert_eq!(d[7], 3);
        assert_eq!(d[6], 4);
        assert_eq!(d[0], 8);
        assert_eq!(d[24], 8);
        // from1 = false: distance to 0s
        let all1 = vec![1u8; 9];
        let d_cap = chamfer_wasm(&all1, 3, 3, false, 50);
        assert!(d_cap.iter().all(|&v| v == 50));
    }

    #[test]
    fn grid_clean_drop_smooth_and_skeleton() {
        // majority_clean: isolated water speck in land becomes land; 1-cell-wide land isthmus stays land while isolated land speck becomes water
        let mut d = vec![1u8; 25];
        d[12] = 0; // isolated water in land
        let pill = vec![0u8; 25];
        majority_clean_u8(&mut d, &pill, 5, 5, 254);
        assert_eq!(d[12], 1);

        let mut d_isth = vec![0u8; 25];
        d_isth[10..15].fill(1); // 1-cell-wide horizontal isthmus stays land
        majority_clean_u8(&mut d_isth, &pill, 5, 5, 254);
        assert_eq!(d_isth[12], 1);
        let mut d_speck = vec![0u8; 25];
        d_speck[12] = 1; // isolated land speck in water becomes water
        majority_clean_u8(&mut d_speck, &pill, 5, 5, 254);
        assert_eq!(d_speck[12], 0);

        // drop_small: tiny 2-cell land island (area = 2 * 1.0 < 30) with no pill becomes water
        let mut d2 = vec![0u8; 100];
        d2[44] = 2;
        d2[45] = 2;
        let pill2 = vec![0u8; 100];
        drop_small_u8(&mut d2, &pill2, 10, 10, 254, 255, 1.0);
        assert_eq!(d2[44], 0);
        assert_eq!(d2[45], 0);

        // smooth_edges: single-cell nib on a 5x5 land block is removed
        let mut d3 = vec![0u8; 49];
        for j in 2..=5 {
            for i in 2..=5 {
                d3[j * 7 + i] = 3;
            }
        }
        d3[1 * 7 + 3] = 3; // nib protruding up
        let pill3 = vec![0u8; 49];
        let band3 = vec![0u8; 49];
        smooth_edges_u8(&mut d3, &pill3, &band3, 7, 7, 254, 255);
        assert_eq!(d3[1 * 7 + 3], 0);
        assert_eq!(d3[3 * 7 + 3], 3);

        // skeleton: 3-pixel-thick horizontal bar thins to 1-pixel-thick center line
        let mut img = vec![0u8; 9 * 7];
        for j in 2..=4 {
            for i in 1..=7 {
                img[j * 9 + i] = 1;
            }
        }
        skeleton_wasm(&mut img, 9, 7);
        let ones: usize = img.iter().filter(|&&v| v != 0).count();
        assert!(ones > 0 && ones < 15, "skeleton should thin bar, got {ones}");
    }

    #[test]
    fn rasterize_and_past_edge_fill_work() {
        // 2x2 lattice covering [0,10]x[0,10] mapped identically to [0,10]x[0,10]
        let rx = [0.0, 10.0, 0.0, 10.0];
        let ry = [0.0, 0.0, 10.0, 10.0];
        // raster 10x10, rr=1.0, land on x in [2, 8) for all rows, mass 0
        let row_start: Vec<i32> = (0..=10).collect();
        let run_a = vec![2i32; 10];
        let run_b = vec![8i32; 10];
        let mass = vec![0i32; 10];
        let dropped = vec![0u8; 1];
        // zone 0 covers [2, 8) on all rows
        let zs_at: Vec<i32> = (0..=10).collect();
        let zs_a = vec![2.0; 10];
        let zs_b = vec![8.0; 10];
        let zs_z = vec![0i32; 10];
        let d_t = vec![0u16; 4];
        let mut d = vec![254u8; 100];
        let mut dm = vec![-1i32; 100];
        let mut near_t = vec![0u8; 100];
        rasterize_grid_u8(
            2, 2, 0.0, 0.0, 10.0, &rx, &ry,
            0.0, 0.0, 1.0, 10, 10, 254, 255,
            0.0, 0.0, 1.0, 10, 10, &row_start, &run_a, &run_b, &mass, &dropped,
            &zs_at, &zs_a, &zs_b, &zs_z,
            2, 2, 10.0, 10, &d_t,
            &mut d, &mut dm, &mut near_t,
        );
        assert_eq!(d[5 * 10 + 5], 1); // zone 0 + 1
        assert_eq!(d[5 * 10 + 0], 0); // water
        assert_eq!(dm[5 * 10 + 5], 1); // mass 0 + 1
        assert_eq!(near_t[5 * 10 + 5], 1);

        // past_edge_fill: mark outer column OUT=254 and fill from adjacent big water
        for j in 0..10 {
            d[j * 10 + 9] = 254;
        }
        past_edge_fill_u8(&mut d, 10, 10, 254, 255, 5, 2, 1, 1);
        assert_ne!(d[5 * 10 + 9], 254);
    }

    #[test]
    fn thin_pass_and_edge_extractors_work() {
        // 30x20 grid: land=1 everywhere except a thin 3-cell-wide water channel across row 9..=11
        let (w, h) = (30usize, 20usize);
        let mut d = vec![1u8; w * h];
        for j in 9..=11 {
            for i in 4..26 {
                d[j * w + i] = 0;
            }
        }
        let pill = vec![0u8; w * h];
        let mut band = vec![0u8; w * h];
        let st = thin_pass_u8(&mut d, &pill, &mut band, w as u32, h as u32, 1.0, 0.0, 0.0, 254, 255, true, 8.0, 6.0, 1.5, 0.85);
        assert_eq!(st[0], 1, "one thin water piece");
        assert!(st[1] >= 1, "at least one band drawn");
        assert!(band.iter().any(|&v| v == 1));

        // coast edges around the water channel
        let mut wm = vec![0u8; w * h];
        let coast = extract_coast_edges_u8(&d, &mut wm, w as u32, h as u32, 254);
        assert!(coast.len() >= 20 && coast.len() % 2 == 0);

        // border edges between zone 1 (left) and zone 2 (right)
        let mut d2 = vec![1u8; 64];
        for j in 0..8 {
            for i in 4..8 {
                d2[j * 8 + i] = 2;
            }
        }
        let near_t = vec![1u8; 64];
        let mut held = vec![0u8; 255];
        held[1] = 1;
        held[2] = 1;
        let mut tot = vec![0.0; 255];
        let mut got = vec![0.0; 255];
        let mut whole = vec![0u8; 255];
        let b_edges = extract_border_edges_u8(&d2, &near_t, &held, 8, 8, 254, false, 0.5, &mut tot, &mut got, &mut whole);
        assert_eq!(b_edges.len(), 16); // 8 vertical edges * 2 vertices
        assert_eq!(whole[1], 1);
        assert_eq!(whole[2], 1);
    }

    #[test]
    fn bound_field_and_sheet_prob_solver_work() {
        // bound_field_wasm propagates a high peak to its neighbours
        let mut f = vec![0.0; 25];
        f[12] = 2.0;
        let mut dirty = vec![1u8; 25];
        bound_field_wasm(&mut f, &mut dirty, 5, 5, 1.0, 40.0, 1.6);
        assert!(f[11] > 1.0 && f[13] > 1.0 && f[7] > 1.0 && f[17] > 1.0);

        // 1x1 cell (4 free vertices, 2 triangles) on a single level
        let tv = [0i32, 1, 3, 0, 3, 2];
        let tside = [1.0, 1.0];
        let cell_a = [4.0];
        let cell_s = [1.0];
        let cell_k0 = [1.0];
        let size_t = [2.0];
        let kx = [1.0];
        let ky = [1.0];
        let e_s = [0i32, 3, 6];
        let e_c = [0i32, 1, 2, 0, 1, 2];
        let e_f = [0i32, 1, 3, 0, 3, 2];
        let e_w = [1.0; 6];
        // dense 4x4 BSR pattern
        let a_rs = [0i32, 4, 8, 12, 16];
        let a_col = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
        let a_dg = [0i32, 5, 10, 15];
        let s_s = [0i32, 9, 18];
        let mut s_slot = Vec::with_capacity(18);
        for t in 0..2 {
            for p in 0..3 {
                let fp = e_f[t * 3 + p];
                for q in 0..3 {
                    let fq = e_f[t * 3 + q];
                    s_slot.push(fp * 4 + fq);
                }
            }
        }
        let mut solver = SheetProbSolver::new(
            4, 2, 1.0, 0, 0, 10.0, 0.3, 0.4, false, 0.0,
            &tv, &tside, &cell_a, &cell_s, &cell_k0, &size_t, &kx, &ky,
            &e_s, &e_c, &e_f, &e_w, &s_s, &s_slot, &a_rs, &a_col, &a_dg,
        );
        let qx = [0.0, 1.0, 0.0, 1.0];
        let qy = [0.0, 0.0, 1.0, 1.0];
        solver.assemble(&qx, &qy, 0.3, true, true);
        solver.galerkin();
        let mut xy = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let it = solver.pcg(&mut xy, 1e-6, 10);
        assert!(it >= 1 && it <= 10);
        // cell should scale up from 1.0 toward target size 2.0
        let dx = xy[2] - xy[0];
        let dy = xy[5] - xy[1];
        assert!((dx - 2.0).abs() < 1e-3 && (dy - 2.0).abs() < 1e-3, "expected ~2.0, got ({dx}, {dy})");
    }
}
