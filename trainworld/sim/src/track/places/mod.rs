//! Redraw 1a and 1b: line tracks, spatial neighbour search, bundle detection, each bundle's order, its
//! two looks and the zoom between them, in the sim's plane.
//!
//! Input is packed `line_polylines` rows (no `Network`), zoom levels, and per-zoom widths/gaps.
//! Ground-distance work (`chainsOf`, `wander`, `strands`) runs once per save; zoom-dependent
//! neighbour queries run in the sim's Mercator plane with `merc_k(y)` converting ground metres.

pub mod bundle;
pub mod near;
pub mod order;
pub mod slots;

use crate::track::frame::WORLD_W;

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
pub const LEAVE_PAST_PX: f64 = 60.0;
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
/// The same for the order at the next zoom in.
pub const NEARER_PX: f64 = 200.0;
pub const NEARER_MAX: f64 = 1.5;
pub const NEARER_WEIGHT: f64 = 1.5;
pub const FREE_WEIGHT: f64 = 0.002;
/// Changes of side this near each other in a bundle happen at one place.
pub const TOGETHER_PX: f64 = 135.0;

/// The two looks and the zoom between them (`f.mjs` `P`, `g.mjs` `Q`).
pub const CENTRE_PX: f64 = 70.0;
pub const CENTRE_M: f64 = 120.0;
/// Two tracks of one line nearer than this are drawn once on their own tracks (ground metres).
pub const OWN_SAME_M: f64 = 1.2;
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

/// How far past where a line leaves a bundle its track is read (px): `Run.far` holds this much past both ends.
#[inline]
pub fn leave_reach_px(per_m: f64) -> f64 {
    leave_near_px(per_m) + LEAVE_PAST_PX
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
