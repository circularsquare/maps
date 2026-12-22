//! Where every line is drawn: line tracks, spatial neighbour search, bundle detection, each bundle's order,
//! its two looks and the zoom between them, and the table of places they come to, in the sim's plane.
//!
//! Input is packed `line_polylines` rows (no `Network`) and the widths at each layout zoom.
//! Ground-distance work (`chainsOf`, `wander`, `strands`) runs once per save; zoom-dependent
//! neighbour queries run in the sim's Mercator plane with `merc_k(y)` converting ground metres.

pub mod bundle;
pub mod near;
pub mod order;
pub mod slots;
pub mod table;

use crate::track::frame::WORLD_W;

use bundle::{chain_order, find_bundles, strands, BundleParams, BundleResult};
use near::{Grid, PolylineLayout, Tracks};
use order::{carry_order, order_bundles, BundleOrder};
use slots::{opening_zooms, own_looks, OwnLook, Piece};
use table::{Table, View};

/// Constants kept from the L0 mock-up (`f.mjs` `P` and `rule.mjs`).
pub const REACH_PX: f64 = 200.0;
pub const COS_MIN: f64 = 0.85;
pub const SPINE_PX: f64 = 45.0;
pub const SPINE_M: f64 = 45.0;
pub const FILL_PX: f64 = 90.0;
pub const SHORT_PX: f64 = 70.0;
pub const ONE_M: f64 = 40.0;

pub const JOINT_M: f64 = 3.0;
pub const JOINT_COS: f64 = -0.7;
pub const DD_SLOPE: f64 = 0.08;
pub const TOL_PX: f64 = 0.6;

/// Bundle clustering, run extraction, and stray-absorption thresholds (`f.mjs`).
pub const CLUSTER_EPS_PX: f64 = 0.05;
pub const OWN_COS_MIN: f64 = 0.7;
pub const OWN_MAX_D_PX: f64 = 40.0;
pub const MIN_CHAIN_PX: f64 = 24.0;
pub const MIN_RUN_PX: f64 = 12.0;
pub const TWICE_MAX_PX: f64 = 350.0;
pub const TWICE_MAX_D_M: f64 = 40.0;
pub const TWICE_MAX_D_PX: f64 = 40.0;
pub const SAME_TRACK_D_PX: f64 = 1.5;
pub const OWN_LINK_PX: f64 = 36.0;
pub const STRAY_MAX_M: f64 = 80.0;
pub const STRAY_SEARCH_PX: f64 = 135.0;
pub const STRAY_MARGIN_PX: f64 = 15.0;
pub const REFINE_MARGIN_M: f64 = 200.0;
/// Precision (m) for locating membership changes, `OwnerMap` slots, and `Grid` thinning at every zoom.
pub const JOIN_STEP_M: f64 = 10.0;

/// Which way a line leaves a bundle, and what a pair of lines' order weighs (`f.mjs` `P`, `orders`, `solve`).
pub const LEAVE_NEAR_PX: f64 = 60.0;
pub const LEAVE_NEAR_M: f64 = 60.0;
/// How far past where a line leaves a bundle its track is read: about 870 m in New York at zoom 15.
pub const LEAVE_REACH_PX: f64 = 480.0;
pub const LEAVE_GAP_PX: f64 = 18.0;
pub const LEAVE_MIN_PX: f64 = 24.0;
/// Two tracks nearer than this count as one (ground metres).
pub const SAME_TRACK_M: f64 = 2.5;
/// Tracks further apart than `APART_M` vote for the side they lie on, `APART_WEIGHT` per `APART_BIN_PX`.
pub const APART_M: f64 = 100.0;
pub const APART_BIN_PX: f64 = 30.0;
pub const APART_WEIGHT: f64 = 3.0;
/// A line that splits in the bundle: a cut across the others there looks worst.
pub const SPLIT_WEIGHT: f64 = 1.1;
pub const TURN_COST: f64 = 1.02;
/// A vote's worth of tracks lying apart, and the most it counts.
pub const LEAN_PX: f64 = 500.0;
pub const LEAN_MAX: f64 = 2.5;
pub const FREE_WEIGHT: f64 = 0.002;
/// Changes of side this near each other in a bundle happen at one place.
pub const TOGETHER_PX: f64 = 135.0;

/// The two looks and the zoom between them (`f.mjs` `P`, `g.mjs` `Q`).
pub const CENTRE_PX: f64 = 70.0;
pub const CENTRE_M: f64 = 120.0;
/// Two tracks of one line nearer than this are drawn once on their own tracks (ground metres).
pub const OWN_SAME_M: f64 = 1.2;
/// Zoomed in, two lines change sides and back within `OWN_BACK_M` only if their tracks go more than `OWN_OVER_M` past each
/// other in between (ground metres). That is one line width in New York at zoom 16.5, and more than two tracks' spacing.
pub const OWN_OVER_M: f64 = 5.5;
pub const OWN_BACK_M: f64 = 300.0;
/// Two lines on their own tracks close up over this far before they change sides.
pub const SIDE_RAMP_PX: f64 = 60.0;
pub const OPEN_COMPARE_ZOOM: f64 = 16.5;
pub const OPEN_SHARE: f64 = 0.1;
pub const OPEN_FIRST_ZOOM: f64 = 15.5;
pub const OPEN_LAST_ZOOM: f64 = 17.0;
pub const OPEN_LINK_PX: f64 = 100.0;

/// `strands` ground-metre thresholds (`f.mjs`).
pub const STRAND_STEP_M: f64 = 10.0;
pub const STRAND_REACH_M: f64 = ONE_M + 5.0;
pub const STRAND_MIN_M: f64 = 60.0;
pub const STRAND_MORE_M: f64 = 100.0;
pub const STRAND_GAP_M: f64 = 1.5;
pub const STRAND_EPS_M: f64 = 0.3;
pub const STRAND_TOL_M: f64 = 1.0;
pub const STRAND_STRIDE: u32 = 4096;

/// Two lines that leave a bundle this near each other go on together (px).
#[inline]
pub fn leave_near_px(per_m: f64) -> f64 {
    LEAVE_NEAR_PX.max(LEAVE_NEAR_M * per_m)
}

/// CSS px per sim plane unit at map zoom `zoom` (512 * 2^zoom px round the world).
#[inline]
pub fn px_per_unit(zoom: f64) -> f64 {
    512.0 * 2.0_f64.powf(zoom) / WORLD_W
}

/// Fine sample step in ground metres for `zoom` (10 m at z15, 20 m at z14, 40 m at z13).
#[inline]
pub fn fine_step_m(zoom: f64) -> f64 {
    10.0 * 2.0_f64.powf(15.0 - zoom)
}

/// Far sample step in ground metres for `zoom` (100 m at z15, 200 m at z14, 400 m at z13).
#[inline]
pub fn far_step_m(zoom: f64) -> f64 {
    100.0 * 2.0_f64.powf(15.0 - zoom)
}

/// Sideways movement threshold in ground metres that triggers fine refinement (1.5 m at z15, 3 m at z14, 6 m at z13).
#[inline]
pub fn sideways_tol_m(zoom: f64) -> f64 {
    1.5 * 2.0_f64.powf(15.0 - zoom)
}

/// The zooms with a layout of their own, nearest first. The first decides every order and the others copy it, and it
/// is drawn from there in, since a slot has one width from zoom 15.
pub const LAYOUT_ZOOMS: [f64; 3] = [15.0, 14.0, 13.0];

/// What the drawing's widths are at a layout zoom (CSS px), all from the app (`strokeWidth.ts`, `bandConstants.ts`).
#[derive(Clone, Copy, Debug)]
pub struct Widths {
    /// The width moves are stored in (`lineRampPx`).
    pub line_px: f64,
    /// Slot pitch per line in a bundle (`BAND_SHARE` of it).
    pub slot_px: f64,
    /// A line alone on its track (`LINE_K` of it).
    pub lone_px: f64,
}

/// One layout zoom's bundles and their orders, one order per bundle.
pub struct LaidZoom {
    pub zoom: f64,
    pub res: BundleResult,
    pub orders: Vec<BundleOrder>,
}

/// Every bundle at every layout zoom, and what is drawn from them.
pub struct Laid {
    pub tracks: Tracks,
    /// `chain_order`.
    pub chains: Vec<usize>,
    pub widths: [Widths; 3],
    /// By `LAYOUT_ZOOMS`.
    pub zooms: Vec<LaidZoom>,
    /// The nearest layout's own-track looks and opening zooms, by bundle.
    pub looks: Vec<OwnLook>,
    pub opens: Vec<Vec<Piece>>,
}

impl Laid {
    /// The zoom bundle `run` opens at round place `j`.
    pub fn opens_at(&self, run: usize, j: usize) -> f64 {
        let v = &self.opens[run];
        v[v.partition_point(|p| p.from <= j) - 1].opens
    }

    /// Find the bundles of packed `line_polylines` rows, with nothing settled in them yet.
    fn find(polylines: &[f64], layout: PolylineLayout, widths: [Widths; 3]) -> Laid {
        let mut tracks = Tracks::from_polylines(polylines, layout);
        let chains = chain_order(&tracks);
        strands(&mut tracks);
        let zooms: Vec<LaidZoom> = LAYOUT_ZOOMS
            .iter()
            .zip(&widths)
            .map(|(&zoom, w)| {
                let px_u = px_per_unit(zoom);
                // 50 px squares walk ~8-12 squares across the 400 px (-200..+200) reach.
                let grid = Grid::new(&tracks, 50.0 / px_u, JOIN_STEP_M, TOL_PX / px_u);
                let params = BundleParams {
                    zoom,
                    px_u,
                    slot_w_px: w.slot_px,
                    lone_w_px: w.lone_px,
                    fine_step_m: fine_step_m(zoom),
                    far_step_m: far_step_m(zoom),
                    sideways_tol_m: sideways_tol_m(zoom),
                    s0_offset_m: 0.0,
                    keeps_far: zoom == LAYOUT_ZOOMS[0],
                };
                let res = find_bundles(&tracks, &chains, &grid, &params);
                let orders = vec![BundleOrder::default(); res.runs.len()];
                LaidZoom { zoom, res, orders }
            })
            .collect();
        let n = zooms[0].res.runs.len();
        Laid { tracks, chains, widths, zooms, looks: vec![OwnLook::default(); n], opens: vec![Vec::new(); n] }
    }

    /// Settle the order, looks and opening zooms of the bundles `lists` (indices, by `LAYOUT_ZOOMS`).
    fn settle(&mut self, lists: &[Vec<usize>; 3]) {
        let (near, further) = self.zooms.split_at_mut(1);
        let (list, near) = (&lists[0], &mut near[0]);
        let orders = order_bundles(&self.tracks, &near.res, list, px_per_unit(near.zoom));
        for (&r, o) in list.iter().zip(&orders) {
            near.orders[r] = o.clone();
        }
        for (z, list) in further.iter_mut().zip(&lists[1..]) {
            let carried = carry_order(&self.tracks, near, z, list, px_per_unit(z.zoom));
            for (&r, o) in list.iter().zip(carried) {
                z.orders[r] = o;
            }
        }
        let looks = own_looks(&self.tracks, &near.res, list, &orders);
        let opens = opening_zooms(&self.tracks, &near.res, list, &orders, &looks, near.zoom, &self.widths[0]);
        for ((&r, look), pieces) in list.iter().zip(looks).zip(opens) {
            self.looks[r] = look;
            self.opens[r] = pieces;
        }
    }
}

/// Lay out every line of packed `line_polylines` rows. `widths` goes with `LAYOUT_ZOOMS`.
pub fn lay_out(polylines: &[f64], layout: PolylineLayout, widths: [Widths; 3]) -> Laid {
    let mut laid = Laid::find(polylines, layout, widths);
    let all = [0, 1, 2].map(|z: usize| (0..laid.zooms[z].res.runs.len()).collect());
    laid.settle(&all);
    laid
}

/// Where every line is drawn: the rows with points added where a place bends, and the place table. With `riders`, each
/// packed row's width in Traffic (line widths), the table has Traffic's places too. The bundles, their orders and the
/// zooms they open at are the same in both views, so `riders` changes none of them.
pub fn place_lines(polylines: &[f64], layout: PolylineLayout, widths: [Widths; 3], riders: Option<&[f64]>) -> Table {
    // The bundles are let go before the rows are written, which is when the most memory is held.
    let (tracks, places) = {
        let laid = lay_out(polylines, layout, widths);
        let mut views = vec![View::line(&laid)];
        views.extend(riders.map(|r| View::traffic(&laid, r)));
        let places = table::places(&laid, &views);
        (laid.tracks, places)
    };
    table::write(&tracks, &widths, &places, polylines, layout)
}
