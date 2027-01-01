//! docs/demand-runtime.md "Which packs a worker holds": an attraction on an island with no cell of the pack's own.

use std::collections::{BTreeMap, BTreeSet};

use super::kernel::Parts;
use super::pack::City;
use super::routes::{Land, WalkGrid};
use super::trip::NEAR_CELL_M;

/// Gives each attraction over `NEAR_CELL_M` from a cell whose land, on the walking raster, joins no cell a part of its own in `part` (one per cell, the
/// attractions' their nearest cell's until now), and returns those islands as `Parts::islands`. One whose land the raster
/// doesn't hold to its end is taken out of `city` and `part`: it may be across the sea.
pub(crate) fn parts(city: &mut City, walk: &mut WalkGrid, part: &mut Vec<u16>) -> Vec<(u32, u16)> {
    let real = city.real_cells();
    // The Statue of Liberty: a cell this near is the same place, and the stations of its part must reach it
    let same_place = |c: usize| {
        let near = city.attractions[c - real].near as usize;
        (city.x[c] - city.x[near]).hypot(city.y[c] - city.y[near]) <= NEAR_CELL_M
    };
    // every attraction's land before any pixel is raised, so that the list's order changes nothing
    let asked: Vec<(usize, Vec<u32>)> = (real..city.len()).filter(|&c| !same_place(c)).map(|c| (c, walk.land_of(city.x[c], city.y[c]))).collect();
    if asked.is_empty() {
        return vec![];
    }
    let mut lived: Vec<u32> = vec![];
    for c in 0..real {
        let land = walk.land_of(city.x[c], city.y[c]);
        if land.is_empty() {
            lived.extend(walk.pixel(city.x[c], city.y[c]));
        }
        lived.extend(land);
    }
    lived.sort_unstable();
    lived.dedup();
    // Alcatraz: the raster has no land there, so it stands on a pixel of its own, unless a cell lies as far out
    let mut raised: BTreeSet<u32> = BTreeSet::new();
    for (c, _) in asked.iter().filter(|(_, land)| land.is_empty()) {
        if let Some(at) = walk.pixel(city.x[*c], city.y[*c]) {
            if walk.rows_around(at).all(|r| lived.partition_point(|p| p < r.start()) == lived.partition_point(|p| p <= r.end())) {
                raised.insert(at);
            }
        }
    }
    for &at in &raised {
        walk.raise(at);
    }
    let mut next = part.iter().max().map_or(1, |&p| p + 1);
    let mut islands: BTreeMap<u32, u16> = BTreeMap::new();
    let mut unsure = vec![];
    for (c, mut land) in asked {
        if land.is_empty() {
            match walk.pixel(city.x[c], city.y[c]) {
                Some(at) if raised.contains(&at) => land = together(walk, &raised, at),
                Some(_) => continue,
                None => {}
            }
        }
        match walk.island(&land, |p| lived.binary_search(&p).is_ok()) {
            Land::Joined => {}
            Land::Unsure => unsure.push(c),
            Land::Island(land) => {
                let q = land.iter().find_map(|p| islands.get(p).copied()).unwrap_or_else(|| {
                    next += 1;
                    next - 1
                });
                part[c] = q;
                for p in land {
                    islands.entry(p).or_insert(q);
                }
            }
        }
    }
    for c in unsure.into_iter().rev() {
        city.drop_attraction(c);
        part.remove(c);
    }
    islands.into_iter().collect()
}

/// Raised pixel `at` and those within a station's walk onto land of it, or of one another: one island the raster lacks.
fn together(walk: &WalkGrid, raised: &BTreeSet<u32>, at: u32) -> Vec<u32> {
    let (mut all, mut i) = (vec![at], 0);
    while i < all.len() {
        for p in walk.rows_around(all[i]).flat_map(|r| raised.range(r)) {
            if !all.contains(p) {
                all.push(*p);
            }
        }
        i += 1;
    }
    all
}

impl Parts {
    /// The attraction's island whose land is the nearest to (x, y), if it is one: its part, and how far squared.
    pub(crate) fn island_at(&self, walk: &WalkGrid, x: f32, y: f32) -> Option<(f32, u16)> {
        if self.islands.is_empty() {
            return None;
        }
        let at = *walk.land_of(x, y).first()?;
        let i = self.islands.binary_search_by_key(&at, |e| e.0).ok()?;
        let (px, py) = walk.middle(at);
        Some(((px - x).powi(2) + (py - y).powi(2), self.islands[i].1))
    }
}
