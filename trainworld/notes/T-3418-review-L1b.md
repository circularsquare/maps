# T-3418 landing 1, second review (12-29)

Opus and Neon, each on its own: all earlier findings settled, one fix left, the same in both.

1. `sim/src/demand/travel_time.rs` around 133, `travel_pin`: a pin on a cell with no commuters can get the longer of two walks to one station. `cell_walks` lists a station twice when a bus stop is merged into a rail station (once by its rail walk, once by its bus route, which has 100 m added), and `walks.insert` keeps the last. Keep the smaller value per station, as the origin side does (around 175). Add a test with such a station, and one where `travel_pin` lists several snapshot stations for one merged station (neither review found one).

Passenger figures: same by reading; the full Rust suite confirms it at the landing.
