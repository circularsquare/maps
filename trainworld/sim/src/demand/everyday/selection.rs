use super::*;
use crate::demand::api::{chosen_cells, inside_legs};

pub(super) struct SelectionPeriod<T> {
    pub(super) probability: T,
    pub(super) part: (u32, u32),
}

#[wasm_bindgen]
impl EverydayApi {
    /// `cell_modes_of_day` with the none blocks after (as `cell_unreach_day`'s), the airport's terminals alone at
    /// the activity end (T-4658): what finds them, with no visitor ends counted the other way round.
    pub fn cell_modes_of_day_terminals(&self, kind: u32, day: u32) -> Vec<f32> {
        self.modes_flow(None, Some(kind as usize), day as usize, None, false)
    }
    /// `cell_modes_of_day_terminals` over the periods in `mask`, as `cell_modes_of_mask_day`.
    pub fn cell_modes_of_mask_day_terminals(&self, kind: u32, mask: u32, day: u32) -> Vec<f32> {
        self.modes_flow(None, Some(kind as usize), day as usize, Some(mask), false)
    }
    pub fn shown_cell_modes_of_day_terminals(&self, kind: u32, day: u32) -> Vec<f32> {
        let Some(h) = &self.shown else { return vec![] };
        self.modes_flow(Some(h), Some(kind as usize), day as usize, None, false)
    }

    /// The kept final's `cell_modes_day` (`kind` negative: every purpose's) or `cell_modes_of_day`, with the two blocks
    /// of `cell_unreach_day` after.
    pub fn shown_cell_modes_day(&self, kind: i32, day: u32) -> Vec<f32> {
        let Some(h) = &self.shown else { return vec![] };
        self.modes_flow(Some(h), usize::try_from(kind).ok(), day as usize, None, true)
    }

    pub fn keep_shown(&mut self, sig: String) {
        self.shown = Some(Shown {
            sig, mask: self.solved_mask(), edge_pair: self.edge_pair.clone(),
            periods: std::array::from_fn(|q| self.per[q].as_ref().map(|p| SelectionPeriod {
                probability: p.probability.clone(), part: p.part,
            })),
        });
    }

    pub fn drop_shown(&mut self) {
        self.shown = None;
    }

    pub fn shown_sig(&self) -> String {
        self.shown.as_ref().map_or_else(String::new, |h| h.sig.clone())
    }

    pub fn shown_mask(&self) -> u32 {
        self.shown.as_ref().map_or(0, |h| h.mask)
    }

    /// Each enabled purpose: 30 timing values + 4 far-cell mode blocks (rail, walk, drive, no way). All legs; no cut.
    pub fn selection(&self, end: u32, cells: &[u32]) -> Vec<f32> {
        self.selection_day(end, cells, WEEKDAY as u32)
    }
    /// `selection_day` packed for the demand worker (T-285, T-2256): only the far cells some sample of
    /// the selection reaches, the same numbers. Per purpose kind: 30 timing values, `m`, then `m`
    /// far cells (ascending), their rail, walking, driving and no-way legs, then the four legs among
    /// them whose far cell is selected too.
    pub fn selection_sparse_day(&self, end: u32, cells: &[u32], day: u32) -> Vec<f32> {
        self.selection_sparse_mask_day(end, cells, u32::MAX, day)
    }
    /// `selection_sparse_day` over the solved periods in `mask` alone (bit q = period q; T-336),
    /// as `cell_modes_mask_day`: a zone held by the auxiliary worker alone answers for each
    /// solving worker's periods in turn.
    pub fn selection_sparse_mask_day(&self, end: u32, cells: &[u32], mask: u32, day: u32) -> Vec<f32> {
        self.selection_sparse_in(None, end, cells, day, mask)
    }

    pub fn shown_selection_sparse_day(&self, end: u32, cells: &[u32], day: u32) -> Vec<f32> {
        self.shown.as_ref().map_or_else(Vec::new, |h| self.selection_sparse_in(Some(h), end, cells, day, h.mask))
    }

    fn selection_sparse_in(&self, shown: Option<&Shown>, end: u32, cells: &[u32], day: u32, mask: u32) -> Vec<f32> {
        let mut out = vec![];
        for (timing, far, legs, inside) in self.selection_parts(shown, end, cells, day, mask) {
            out.extend_from_slice(&timing);
            out.push(far.len() as f32);
            out.extend(far.iter().map(|&c| c as f32));
            for m in 0..4 {
                out.extend((0..far.len()).map(|i| legs[4 * i + m]));
            }
            out.extend(inside);
        }
        out
    }
}

impl EverydayApi {
    pub(super) fn selection_figures<'a>(&'a self, shown: Option<&'a Shown>) -> (&'a [u32], [Option<SelectionPeriod<&'a [[f32; 2]]>>; PERIODS]) {
        let edge_pair = shown.map_or(&self.edge_pair, |h| &h.edge_pair);
        let periods = std::array::from_fn(|q| match shown {
            Some(h) => h.periods[q].as_ref().map(|p| SelectionPeriod { probability: p.probability.as_slice(), part: p.part }),
            None => self.per[q].as_ref().map(|p| SelectionPeriod { probability: p.probability.as_slice(), part: p.part }),
        });
        (edge_pair, periods)
    }

    /// `selection` on a kind of day (T-260): that day's trips and period shares.
    pub fn selection_day(&self, end: u32, cells: &[u32], day: u32) -> Vec<f32> {
        let n = self.engine.city.len();
        let stride = 30 + 4 * n;
        let mut out = vec![0.0; self.totals.len() * stride];
        for (kind, (timing, far, legs, _)) in self.selection_parts(None, end, cells, day, u32::MAX).into_iter().enumerate() {
            let base = kind * stride;
            out[base..base + 30].copy_from_slice(&timing);
            for (i, &c) in far.iter().enumerate() {
                for m in 0..4 {
                    out[base + 30 + m * n + c as usize] = legs[4 * i + m];
                }
            }
        }
        out
    }

    /// Per purpose kind: the selection's 30 timing values, the far cells its samples reach
    /// (ascending) and their rail, walking, driving and no-way legs (4 per cell; T-2256). T-285: only the
    /// selection's samples are visited and weighed. A purpose whose samples are laid out by the
    /// selected end (homes for outings, sites for schools) reads their ranges directly; at the
    /// other end the sample list is scanned for selected cells, and only those are weighed. The
    /// samples are taken in the order of the whole list, so every sum is the same as visiting all.
    fn selection_parts(&self, shown: Option<&Shown>, end: u32, cells: &[u32], day: u32, mask: u32) -> Vec<([f32; 30], Vec<u32>, Vec<f32>, [f32; 4])> {
        let day = day as usize;
        let n = self.engine.city.len();
        let (edge_pair, periods) = self.selection_figures(shown);
        let selected = chosen_cells(n, cells);
        let sorted: Vec<usize> = (0..n).filter(|&c| selected[c]).collect();
        // a far cell's slot in this kind's lists
        let mut slot = vec![NONE; n];
        let kinds = self.totals.len();
        let mut parts = Vec::with_capacity(kinds);
        for kind in 0..kinds {
            let (a, b) = (self.start[kind], self.start[kind + 1]);
            let mut timing = [0f32; 30];
            let mut far_cells: Vec<u32> = vec![];
            let mut legs: Vec<f32> = vec![];
            // an airport's visitor share (T-4658) is counted with its ends the other way round (`flipped`)
            let mut visit = |k: usize, flipped: bool| {
                let Some((kind, c, d, w, pw)) = self.edge(k) else { return };
                let f = if self.flips(kind) { self.airport_visitor[c] } else { 0.0 };
                let w = w * if flipped { f } else { 1.0 - f };
                let (near, far) = if (end == 0) != flipped { (c, d) } else { (d, c) };
                if !selected[near] || (flipped && !(f > 0.0)) {
                    return;
                }
                let s = if slot[far] == NONE {
                    slot[far] = far_cells.len() as u32;
                    far_cells.push(far as u32);
                    legs.extend([0.0; 4]);
                    far_cells.len() - 1
                } else {
                    slot[far] as usize
                };
                let pi = edge_pair.get(k).copied().unwrap_or(NONE);
                let apart = self.apart(c, d);
                for q in 0..5 {
                    if mask >> q & 1 == 0 {
                        continue;
                    }
                    if let Some(st) = &periods[q] {
                        let prs = st.probability;
                        for direction in 0..2 {
                            let share = if direction == 0 { share_out(day, everyday(kind), q) } else { share_ret(day, everyday(kind), q) };
                            let pr = if pi == NONE { 0.0 } else { prs[pi as usize][direction] };
                            let rail = w * share * pr;
                            let walk = (w * share - rail) * pw;
                            let rest = (w * share - walk - rail).max(0.0);
                            let (drive, none) = if apart { (0.0, rest) } else { (rest, 0.0) };
                            for (m, v) in [rail, walk, rest].into_iter().enumerate() {
                                timing[direction * 15 + m * 5 + q] += v;
                            }
                            for (m, v) in [rail, walk, drive, none].into_iter().enumerate() {
                                legs[4 * s + m] += v;
                            }
                        }
                    }
                }
            };
            // the samples' fixed end: the home for outings, the site for purposes drawn from it
            let fixed_is_near = (end == 0) != (ev(kind).draw == Draw::Site);
            if self.flips(kind) {
                // either end of a sample can be the selected one: every sample is looked at, both ways
                for k in a..b {
                    if self.destinations[k] != NONE {
                        visit(k, false);
                        visit(k, true);
                    }
                }
            } else if fixed_is_near {
                for &c in &sorted {
                    if let Ok(i) = self.live[kind].binary_search(&(c as u32)) {
                        for k in self.first[kind][i] as usize..self.first[kind][i + 1] as usize {
                            visit(k, false);
                        }
                    }
                }
            } else {
                for k in a..b {
                    let d = self.destinations[k];
                    if d != NONE && selected[d as usize] {
                        visit(k, false);
                    }
                }
            }
            // ascending far cells, as the dense layout reads them
            let mut order: Vec<usize> = (0..far_cells.len()).collect();
            order.sort_unstable_by_key(|&i| far_cells[i]);
            let cells_out: Vec<u32> = order.iter().map(|&i| far_cells[i]).collect();
            let legs_out: Vec<f32> = order.iter().flat_map(|&i| [legs[4 * i], legs[4 * i + 1], legs[4 * i + 2], legs[4 * i + 3]]).collect();
            for &c in &far_cells {
                slot[c as usize] = NONE;
            }
            let inside = inside_legs(&selected, cells_out.iter().copied().zip(legs_out.chunks_exact(4).map(|l| [l[0], l[1], l[2], l[3]])));
            parts.push((timing, cells_out, legs_out, inside));
        }
        parts
    }
}
