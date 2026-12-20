//! T-276: one commute gravity for every zone pack together (docs/zones.md 4).
//!
//!   cargo run --release --features demand --bin joint_gravity -- --packs a,b,.. --out FILE [--root ..]
//!       [--cut-km 150] [--tol 1e-8] [--threads 3] [--dry] [--check] [--report data/work/joint_report.json]
//!       [--dump factors.json] [--anderson 12] [--max-iters 500]
//!       [--admin1 F]  (F in place of borders.json's domestic line factor, for fitting it)
//!       [--taper-km L]  (near-line domestic commute taper decay length in km, 0 disables; US off)
//!       [--no-seamless]  (borders.json's `seamless` pairs take the ordinary factor, for comparing)
//!       [--fixed c,d [--init F] [--hold-report F [--new a,b]]]
//!
//! `--packs` (T-463) names the packs to solve (a group: Japan's, the Northeast's, ...), and
//! `--out` is where their cross-pack commutes go, by 6 km squares of each pack's own frame, for
//! pipeline/market_zones.py.
//!
//! `--fixed c,d` (T-786, with `--packs`): packs held at their factors (the pack's gravity block, or
//! `--init F`, a `--dump` of an earlier solve), a neighbouring country's: their zones take part in
//! the solved packs' sums across the cut but are not balanced or written. `--out` then holds every
//! commute with an end in a solved pack (listed under `solved`), from the fixed packs' homes too;
//! pipeline/market_zones.py takes each pair of packs from the newest file covering it.
//!
//! `--hold-report F [--new a,b]` (T-928, with `--fixed`): for each fixed pack, how far this solve
//! moved its zones' row and column sums from what its old neighbours gave them (the solved packs at
//! their old factors, the `--new` ones absent), and whether it has any pair with a solved pack: how
//! far holding a pack fixed leaves it off its own margins (notes/T-928.md).
//!
//! Reads the named zone packs (and the `--fixed` ones) and solves the doubly constrained work gravity
//! over all their 2 km zones at once: every zone's commuters (the pack's home weights, scaled so the union's homes equal its
//! jobs) are shared over every job in reach, in their own pack or another.
//!
//! - A pair inside one pack uses the pack's own decay table and border factor, exactly as the pack
//!   does at runtime, so the factors written back rebuild the within-pack part to the bit.
//! - A pair across packs uses the straight-line distance between the two zones' squares in the
//!   world frame (a conformal conic, true to 0.4% within 5 degrees of latitude of New York), the home
//!   pack's curve, cut at `--cut-km`, and a border factor per region pair (`pipeline/borders.json`):
//!   a hand-listed pair of the two regions' packs (`pipeline/border_pairs.json`, T-2984), else the factor of the pack holding both regions, else a `seamless` pair's (a line through one
//!   continuous city, T-1192), else the country's line factor, and a national factor across a
//!   national border.
//!
//! Writes each pack's gravity (new balancing factors, `zone_home` and `zone_work`: the trips each
//! zone keeps in the pack, and a `joint` block), and the `--out` file: the
//! cross-pack part spread over 6 km zones by each gravity zone's homes and jobs in them. `--dry` writes nothing. Prints commuters between each pair of packs.
//!
//! T-1000: the balance's pull is capped per pack (`kernel::PULL_CAP`; `--pull-cap X`, 0 none), and
//! `LONG_SHARE` of every zone's workers (`--long-share`) commute to jobs `LONG_KM` away outside the
//! balance, listed with the cross-pack commutes, their own pack's included.
//!
//! Each solved pack takes its country's commute reach (`commute_reach_km`, else `commute_reach_default_km`) with power one,
//! no flat near end, and its domestic line factor inside the pack and across packs. Fixed packs keep their curves and border factors.
//!
//! The balance (T-297) runs per group of packs joined by any pair within the cut, each to `--tol`
//! on every column (rows exact), with Anderson mixing; `--check` re-measures both after the solve,
//! and `--dump` writes the factors and kept trips for comparing two solves.

fn main() {
    trainworld_sim::demand::joint_solve::solve(std::env::args().skip(1).collect());
}
