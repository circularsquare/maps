use crate::track::lv::Lv;
use super::frame::{merc_k, FrameKind};
use super::geom::{self, Pi};
use super::net::Network;
use super::params::*;
use super::world::TrackWorld;

fn world_in(kind: FrameKind) -> TrackWorld {
    TrackWorld::new(Network::new_in(kind, -73.985, 40.758, true))
}

#[test]
fn t6145_a_clamped_corner_stored_back_keeps_its_arc() {
    let w = world_in(FrameKind::Merc);
    let (x, y) = w.net.frame().from_lonlat(-73.985, 40.758);
    let mut v = [
        Pi::new(x, y, 0.0, Lv::GROUND),
        Pi::new(x + 5000.0, y, 9000.0, Lv::GROUND),
        Pi::new(x + 10000.0, y + 6000.0, 0.0, Lv::GROUND),
    ];
    let midpoint = |f: &geom::Fit| {
        let arc = f.pieces.iter().find(|p| p.k != 0.0).unwrap();
        arc.at(arc.len / 2.0)
    };
    let f = geom::fit_in(&v, true);
    assert_eq!(f.clamped, [1]);
    v[1].radius = floor_mm(f.radius[1]);
    let g = geom::fit_in(&v, true);
    let (x0, y0, _) = midpoint(&f);
    let (x1, y1, _) = midpoint(&g);
    let gap = (x1 - x0).hypot(y1 - y0) / merc_k(y0);
    assert!(gap < QUANT, "arc middle moved {gap} m");
    assert!((g.tangent[1] - 5000.0).abs() < QUANT, "tangent {} m", g.tangent[1]);
}
