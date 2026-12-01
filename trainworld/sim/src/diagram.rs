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
            if o0 == zero_t && w <= 3 {
                let mut runs = 0u8;
                let ci = c as isize;
                for q in 0..8 {
                    let a0 = old[(ci + ring[q]) as usize] == zero_t;
                    let a1 = old[(ci + ring[(q + 1) & 7]) as usize] == zero_t;
                    if a0 != a1 {
                        runs += 1;
                    }
                }
                if runs >= 4 {
                    continue;
                }
                let mut m = 0usize;
                for b in [-gwi, 0, gwi] {
                    let base = (c as isize + b) as usize;
                    for a in [base - 1, base, base + 1] {
                        let v = old[a];
                        if v == zero_t || v == out_t {
                            continue;
                        }
                        let mut k = 0;
                        while k < m && lab[k] != v {
                            k += 1;
                        }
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
            } else if o0 != zero_t && w >= 6 {
                d[c] = zero_t;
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
            // fillZones(G, fresh)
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
                if fresh[c] != 0 && d[c] == noz_t && zoned_by(c, d, &fresh) >= 0 {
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
                let u0 = zoned_by(c, d, &fresh);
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
        // majority_clean: isolated land speck in water becomes water; isolated water speck in land becomes land
        let mut d = vec![1u8; 25];
        d[12] = 0; // isolated water in land
        let pill = vec![0u8; 25];
        majority_clean_u8(&mut d, &pill, 5, 5, 254);
        assert_eq!(d[12], 1);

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
}
