//! Simulation core, compiled to WebAssembly and run in Web Workers: the track model for the
//! clock worker, and the demand kernel for the demand workers.

/// Milliseconds on the page's clock (`performance.now()` in wasm), for the laps the DEV timing reads.
pub mod clock;

/// T-6179: a load's inner steps, posted to the page while `TrackApi::load` runs.
#[cfg(feature = "track-api")]
pub mod progress;

/// What demand reads, and what must stay beside it (T-6463): constants, small functions and world frames shared by both models.
pub mod shared;

/// The demand kernel and the demand workers' API. Behind the `demand` feature; the app's demand
/// module enables it (`wasm:demand`), the clock worker's module leaves it out.
#[cfg(feature = "demand")]
pub mod demand;

/// The wasm memory grown ahead of need, and the clock worker's module's allocator (T-2699).
#[cfg(target_arch = "wasm32")]
pub mod heap;

/// T-2589: the network diagram's carry solve (`diagram::CarrySolver`), for the diagram worker.
#[cfg(feature = "diagram")]
pub mod diagram;

/// T-040 track model: geometry, validity, costs, edits, run-time profiles, capacity. The clock
/// worker's API is `track::wasm::TrackApi`.
#[cfg(feature = "track-api")]
pub mod track;

#[cfg(all(feature = "track-api", any(test, not(target_arch = "wasm32"))))]
pub mod real_finish;

#[cfg(all(feature = "track-api", any(test, not(target_arch = "wasm32"))))]
pub mod real_join;

/// T-8193: naming a real network's joined stations by their main trains (`realsave`).
#[cfg(feature = "track-api")]
pub mod joined_names;

#[cfg(all(test, feature = "track-api"))]
mod app_tables;
