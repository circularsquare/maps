//! The demand model (SPEC 4.3, 4.4), everything flat structure-of-arrays. Where each part lives
//! is `docs/code-map.md`; the stages of one city and one period are:
//!
//! - `pack`: city pack format 1 loader (notes/T-004.md) and writer (synthetic packs, and the
//!   pipeline's gravity step `bin/pack_gravity.rs`).
//! - `synth`: a New York-sized synthetic city and a hand-made network.
//! - `kernel`: gravity between coarse zones, per-cell station access, access subzones,
//!   station-to-station search, mode choice over subzone pairs, assignment, crowding (MSA).
//! - `api`, `everyday` and `intercity`: the three populations the demand workers solve, commutes,
//!   everyday outings and the regional market.
//! - `bench`: runs the stages with timings and heap figures (`src/bin/demand_bench.rs`).
//!
//! Design and numbers: notes/T-005.md.

/// The counting allocator and the benchmark that reads it: native only, so the workers' wasm does
/// not count every allocation.
#[cfg(not(target_arch = "wasm32"))]
pub mod alloc;
/// T-026: the demand workers' API (`DemandApi`), in the app's wasm build.
pub mod api;
/// T-4094: a line's consecutive bus stops within 300 m as one demand station, figures split back.
pub(crate) mod busmerge;
pub mod intercity;
pub mod everyday;
#[cfg(not(target_arch = "wasm32"))]
pub mod bench;
/// T-5451: a pack's bare walk and no-trip shares, for the pipeline's `zone_summary`; native only.
#[cfg(not(target_arch = "wasm32"))]
pub mod bare_split;
/// Fixed border-commuter slice for cross-border job-magnet hubs (`joint_solve`); native only.
#[cfg(not(target_arch = "wasm32"))]
pub mod border_slice;
pub use crate::clock;
/// T-1175: everyday outings across a zone line, worked out offline (`bin/cross_everyday.rs`).
#[cfg(not(target_arch = "wasm32"))]
pub mod cross;
/// T-260: kinds of day (weekday, weekend), worked out from the weekday's solve.
pub mod days;
/// Furness + Anderson balancing with per-pack pull cap (`joint_solve`); native only.
#[cfg(not(target_arch = "wasm32"))]
pub mod joint_balance;
/// Joint commute gravity solver run by `bin/joint_gravity.rs`; native only.
#[cfg(not(target_arch = "wasm32"))]
pub mod joint_solve;
pub mod kernel;
/// T-036: four f32 lanes (wasm simd128, SSE2) for the commute pair loop.
pub mod lanes;
/// T-3160: 16-bit tables for figures only a view reads.
pub(crate) mod half;
/// T-2365: trips by length (the city view's trip-length graph).
pub mod lengths;
/// T-1222: a zone's level of detail.
pub mod lod;
/// T-2496: heap bytes by structure (`mem_report`).
pub(crate) mod mem;
pub mod network;
pub mod pack;
/// T-5990: every fact about a trip purpose, once, in one table.
pub mod purpose;
/// T-275: routed walks (around water, over bridges) and drives (OSM roads) from the pack.
pub mod routes;
pub mod synth;
/// T-195: the trip explorer's query (one trip's route, costs and mode chances).
pub mod trip;
#[cfg(test)]
mod t720;
/// T-173: the everyday warm-up a demand worker runs at startup.
pub mod warm;

#[cfg(target_arch = "wasm32")]
pub mod wasm;
