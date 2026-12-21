//! World-data exports: frames, running side, time zones, water masks, terrain, streets and roads.

use super::*;

/// A pack's water raster and the origin of the pack's own frame.
pub(super) struct PackWater {
    pub(super) mask: Arc<RunMask>,
    pub(super) lon: f64,
    pub(super) lat: f64,
    /// the raster seen from the network's frame and its bounds there, made again only when the
    /// frame changes (T-1039)
    pub(super) seen: (Arc<dyn WaterMask>, [f64; 4]),
}

/// A pack raster seen from `frame`, and its bounds there (`[xmin, ymin, xmax, ymax]`).
pub(super) fn pack_mask_in(frame: crate::track::frame::Frame, mask: &Arc<RunMask>, lon: f64, lat: f64) -> (Arc<dyn WaterMask>, [f64; 4]) {
    if frame.kind == FrameKind::Equirect {
        let rad = PI / 180.0;
        let offset = [EARTH_R * (lon - frame.lon0) * rad * (frame.lat0 * rad).cos(), EARTH_R * (lat - frame.lat0) * rad];
        let scale = [(frame.lat0 * rad).cos() / (lat * rad).cos(), 1.0];
        let (x1, y1) = (mask.x0 + mask.w as f64 * mask.cell, mask.y0 + mask.h as f64 * mask.cell);
        let b = [offset[0] + scale[0] * mask.x0, offset[1] + scale[1] * mask.y0, offset[0] + scale[0] * x1, offset[1] + scale[1] * y1];
        (Arc::new(TransformedMask { mask: mask.clone(), offset, scale }), b)
    } else {
        let g = GeoMask::new(mask.clone(), frame, lon, lat);
        let b = g.bounds;
        (Arc::new(g), b)
    }
}

#[wasm_bindgen]
impl TrackApi {
    /// Make the network empty and put it in a frame (`frame_kind` numbers: 0 legacy, 1 conic, 2
    /// Mercator, `frame.rs`). False, changing nothing, if anything is drawn or the kind is not
    /// known: a network's metres cannot be
    /// reinterpreted, only converted (`convert_save_frame`).
    pub fn set_empty_frame(&mut self, kind: u8) -> bool {
        let n = &self.w.net;
        if (0..n.node_count() as u32).any(|i| n.node_ok(i)) || (0..n.line_count() as u32).any(|l| n.line_ok(l)) || n.buildings.iter().any(Option::is_some) {
            return false;
        }
        let Some(kind) = FrameKind::from_u8(kind) else { return false };
        let mut net = Network::new_in(kind, n.origin_lon, n.origin_lat, n.right_hand);
        std::mem::swap(&mut net.water_mask, &mut self.w.net.water_mask);
        net.time_zones = self.w.net.time_zones.clone();
        net.terrain = self.w.net.terrain.clone();
        net.roads = self.w.net.roads.clone();
        net.streets = self.w.net.streets.clone();
        self.w = TrackWorld::new(net);
        self.placed_turnbacks.clear();
        self.crossover_offer = None;
        self.touched.everything();
        self.kept.everything();
        self.rebuild_water();
        true
    }

    /// T-3297: the running side of an empty network (a new game's). False, changing nothing, once
    /// anything is drawn: what a player laid for one side (flyovers, single track joined to one
    /// track) is wrong on the other.
    pub fn set_right_hand(&mut self, right_hand: bool) -> bool {
        let n = &self.w.net;
        if (0..n.node_count() as u32).any(|i| n.node_ok(i)) || (0..n.line_count() as u32).any(|l| n.line_ok(l)) {
            return false;
        }
        self.w.net.right_hand = right_hand;
        true
    }
    /// T-3297: true when trains keep right (the saved running side).
    pub fn right_hand(&self) -> bool {
        self.w.net.right_hand
    }

    /// Each region's local time (T-309, `localtime.rs`): the game clock's UTC offset (h), the
    /// reach of a zone's centre (m), then per registered zone its centre's lon, lat and UTC offset
    /// (h). Kept across loads; every line's periods follow it from now.
    pub fn set_time_zones(&mut self, table: &[f64]) {
        self.w.net.time_zones = crate::track::localtime::TimeZones::from_table(table);
        self.w.svc.reshift(&self.w.net);
        self.w.retime();
    }
    /// Seconds a line's local time runs ahead of the game clock (T-309); 0 for no such line.
    pub fn line_shift(&self, line: u32) -> f64 {
        self.svc_line(line).map_or(0.0, |s| s.shift)
    }
    /// The local times the running lines run on, seconds ahead of the game clock, each once,
    /// ascending (T-309: money settles each one's hours by its own periods).
    pub fn running_shifts(&self) -> Vec<f64> {
        let mut v: Vec<f64> = self.w.svc.lines.iter().filter(|s| s.running).map(|s| s.shift).collect();
        v.sort_by(f64::total_cmp);
        v.dedup();
        v
    }

    /// The frame of the loaded network: 0 legacy equirectangular, 1 the Northeast conic (T-125),
    /// 2 the Mercator world (T-306).
    pub fn frame_kind(&self) -> u8 {
        self.w.net.frame_kind as u8
    }
    /// The frame's origin: [lon, lat] in degrees.
    pub fn frame_origin(&self) -> Vec<f64> {
        vec![self.w.net.origin_lon, self.w.net.origin_lat]
    }

    /// Reset coverage before installing the region's pack rasters (the world's coarse water stays).
    pub fn clear_water(&mut self) {
        self.rasters.clear();
        let set = self.mask_set();
        self.w.net.set_water_mask(Box::new(set));
        self.reload_paid();
    }

    /// Append a pack raster transformed into the fixed network frame by an offset and scale
    /// (the legacy frame only; `add_pack_water` serves every frame).
    pub fn append_water(&mut self, cell: f64, x0: f64, y0: f64, w: u32, h: u32, row: &[u32], xs: &[u16], offset_x: f64, offset_y: f64, scale_x: f64, scale_y: f64) {
        assert!(scale_x.is_finite() && scale_x > 0.0 && scale_y.is_finite() && scale_y > 0.0);
        let m = TransformedMask {
            mask: Arc::new(RunMask::pack(cell, x0, y0, w, h, row.to_vec(), xs.to_vec())),
            offset: [offset_x, offset_y], scale: [scale_x, scale_y],
        };
        let previous = std::mem::replace(&mut self.w.net.water_mask, Box::new(NoWater));
        self.w.net.set_water_mask(Box::new(UnionMask(previous, Box::new(m))));
        self.reload_paid();
    }

    /// Add a pack's water raster (T-125). `pack_lon`, `pack_lat` are the origin of the pack's own
    /// equirectangular frame, in which the raster's grid is laid out. The mask follows the loaded
    /// network's frame and is rebuilt when a save in another frame is loaded.
    pub fn add_pack_water(&mut self, cell: f64, x0: f64, y0: f64, w: u32, h: u32, row: &[u32], xs: &[u16], pack_lon: f64, pack_lat: f64) {
        let mask = Arc::new(RunMask::pack(cell, x0, y0, w, h, row.to_vec(), xs.to_vec()));
        let seen = pack_mask_in(self.w.net.frame(), &mask, pack_lon, pack_lat);
        let b = seen.1;
        self.rasters.push(PackWater { mask, lon: pack_lon, lat: pack_lat, seen });
        let set = self.mask_set();
        self.w.net.add_water(Box::new(set), b);
    }

    /// `index.bin` of the terrain blocks (T-2901, `cost::BlockIndex`): which blocks have a file. False
    /// if the bytes are not one.
    pub fn set_terrain_index(&mut self, bytes: &[u8]) -> bool {
        let Some(i) = BlockIndex::decode(bytes) else { return false };
        self.w.net.terrain.set_index(i);
        true
    }

    /// `[west, south, east, north]` degrees of a block in the network frame, with a margin the sampled
    /// curve never leaves.
    fn terrain_box(&self, [w, s, e, n]: [f64; 4]) -> [f64; 4] {
        let frame = self.w.net.frame();
        let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        const STEPS: usize = 32;
        for i in 0..=STEPS {
            let t = i as f64 / STEPS as f64;
            let (lon, lat) = (w + (e - w) * t, s + (n - s) * t);
            for (lo, la) in [(lon, s), (lon, n), (w, lat), (e, lat)] {
                let (x, y) = frame.from_lonlat(lo, la);
                b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
            }
        }
        // the boundary's sampled curve bows inward by far less than this between samples
        let m = 0.01 * (b[2] - b[0]).max(b[3] - b[1]) + 1000.0;
        [b[0] - m, b[1] - m, b[2] + m, b[3] + m]
    }

    /// Add a terrain block (T-1270, T-2901: a `.terrain` file's bytes, `cost::ClassGrid`, inside one
    /// degree block): the blueprint and built track it reaches is priced again. False if the bytes are
    /// not one.
    pub fn add_terrain(&mut self, bytes: &[u8]) -> bool {
        let Some(g) = ClassGrid::decode(bytes) else { return false };
        let [w, s, e, n] = g.bounds();
        if e > w.floor() + 1.0 + 1e-9 || n > s.floor() + 1.0 + 1e-9 {
            return false;
        }
        let b = self.terrain_box([w, s, e, n]);
        self.w.net.add_terrain(Arc::new(g), b);
        true
    }

    /// Take a terrain block out of the model, to free its memory (T-2901). False if an edge reaches
    /// into it: it stays, so the edge prices the same at its next re-derive.
    pub fn drop_terrain(&mut self, key: i32) -> bool {
        let (la, lo) = (key.div_euclid(360) - 90, key.rem_euclid(360) - 180);
        let b = self.terrain_box([lo as f64, la as f64, lo as f64 + 1.0, la as f64 + 1.0]);
        self.w.net.drop_terrain(key, b)
    }

    /// The blocks asked for by a price since the last call and not installed, by `cost::block_key`;
    /// nothing until the index is in.
    pub fn take_terrain_wanted(&self) -> Vec<i32> {
        self.w.net.terrain.take_wanted()
    }

    pub fn ground_edges(&self) -> Vec<u32> {
        self.w.net.blueprint_edges()
    }

    pub fn terrain_blocks_under(&self) -> Vec<i32> {
        self.w.net.terrain_blocks_under()
    }

    pub fn blueprint_ground(&mut self) -> Vec<f64> {
        // Bus route records need no track ground.
        self.build_ground(self.construct_blueprint_ops(&[]), vec![], vec![])
    }

    pub fn selection_ground(&mut self, edges: &[u32], stations: &[u32]) -> Vec<f64> {
        self.build_ground(self.construct_ops(edges, stations, &[]), vec![], vec![])
    }

    pub fn line_ground(&mut self, line: u32) -> Vec<f64> {
        self.build_ground(self.construct_line_ops(line).unwrap_or_default(), vec![], vec![])
    }

    pub fn move_group_ground(&mut self, root: u32) -> Vec<f64> {
        self.build_ground(self.move_group_ops(root).0, vec![], vec![])
    }

    pub fn rebuild_ground(&mut self, edges: &[u32], stations: &[u32], level: f64, kind: i32, tracks: i32) -> Vec<f64> {
        let (plan, mut changed, _, charged) = self.rebuild_plan(edges, &[], stations, level, kind, tracks);
        changed.extend(plan.beyond.iter().map(|x| x.0));
        let ground = self.build_ground(plan.take, changed, charged);
        self.release(&plan.fresh.0, &plan.fresh.1);
        ground
    }
    /// Add a pack's street speeds (T-1577, `streets::StreetGrid::from_zones`): a bus runs at its
    /// share of the car's street speed where zones say so, and the bus lines are timed again. The
    /// arrays are the pack's (`pop`, `jobs`, `zone` per cell; `zone_gx`, `zone_gy`, `zone_size`
    /// (or none), `zone_cells9` per zone), its grid from `gravity` in the header, and its origin.
    /// -1 if they do not fit each other, else how many bus lines were timed again: T-4155, only those whose route
    /// meets the new speeds (all of them with the first speeds, which every bus samples from then on).
    #[allow(clippy::too_many_arguments)]
    pub fn add_pack_streets(&mut self, zone_m: f64, x0: f64, y0: f64, w: u32, h: u32, pop: &[f32], jobs: &[f32], zone: &[u32], gx: &[u16], gy: &[u16], size: &[u8], cells9: &[u32], pack_lon: f64, pack_lat: f64) -> i32 {
        let Some(g) = StreetGrid::from_zones(zone_m, x0, y0, w, h, pop, jobs, zone, gx, gy, size, cells9, pack_lon, pack_lat) else { return -1 };
        let area = (!self.w.net.streets.is_empty()).then(|| g.lonlat_box());
        // T-4272: the bus lines are settled again, so what answered edits owe is worked out and paid first, as for a reload
        self.pay_owed();
        self.w.net.streets.grids.push(Arc::new(g));
        self.w.rework_buses(area) as i32
    }

    /// T-3913: the in-town squares of the street speeds last added (`add_pack_streets`), as polygons for the bus tool's
    /// road hint (`streets::StreetGrid::town_outline` has the layout).
    pub fn last_town_outline(&self) -> Vec<f64> {
        self.w.net.streets.last_town_outline()
    }

    /// Metres of the last route or edge preview in each terrain class where it is charged (flat,
    /// rolling, hilly, mountain; T-1270) and over water (T-1887), then the roads it crosses at
    /// ground level, weighted, and their price, US$M (T-1929), for the track tool's tag.
    pub fn preview_ground(&self) -> Vec<f64> {
        self.preview_ground.to_vec()
    }

    /// Add a zoom 14 road tile (T-1929, `roads::RoadTile::new`: `pts` x, y pairs in units of
    /// `extent` across the tile, line `i` from point `starts[i]`, weighted `weights[i]`): the
    /// blueprint and built track it reaches is priced again. A tile already in is kept as it is.
    pub fn add_road_tile(&mut self, tx: u32, ty: u32, extent: f64, pts: &[i32], starts: &[u32], weights: &[u8]) -> bool {
        let key = Roads::key(tx, ty);
        if self.w.net.roads.tiles.contains_key(&key) || tx >= roads::TILES || ty >= roads::TILES {
            return false;
        }
        let tile = Arc::new(RoadTile::new(extent, pts, starts, weights));
        let [w, s, e, n] = roads::tile_bounds(tx, ty);
        let frame = self.w.net.frame();
        let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        for (lon, lat) in [(w, s), (w, n), (e, s), (e, n), (0.5 * (w + e), s), (0.5 * (w + e), n)] {
            let (x, y) = frame.from_lonlat(lon, lat);
            b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
        }
        let m = 100.0;
        self.w.net.add_roads(key, tile, [b[0] - m, b[1] - m, b[2] + m, b[3] + m]);
        true
    }

    /// Install the world's coarse water mask (T-1285, a `world.water` file's bytes,
    /// `cost::WorldWater`): every edge's water and price is worked out again. False if the bytes are
    /// not one.
    pub fn add_world_water(&mut self, bytes: &[u8]) -> bool {
        let Some(m) = WorldWater::decode(bytes) else { return false };
        self.world_water = Some(Arc::new(m));
        let set = self.mask_set();
        self.w.net.add_water(Box::new(set), [f64::NEG_INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY]);
        true
    }

    /// T-3691, T-4711: the app's setting for track levels, as the highest level up or down its level buttons offer
    /// (3, 5 or `MAX_LEVEL`): the game's own tools may go there too.
    pub fn set_level_reach(&mut self, reach: i8) {
        self.level_reach = reach.clamp(BASE_REACH, MAX_LEVEL);
    }
}

impl TrackApi {
    pub(super) fn mask_set(&self) -> MaskSet {
        self.mask_set_in(self.w.net.frame())
    }
    pub(super) fn mask_set_in(&self, frame: crate::track::frame::Frame) -> MaskSet {
        MaskSet {
            rasters: self.rasters.iter().map(|r| r.seen.clone()).collect(),
            world: self.world_water.as_ref().map(|m| Arc::new(WorldWater { mask: m.clone(), frame }) as Arc<dyn WaterMask>),
        }
    }

    /// Compose the water mask from the pack rasters for the loaded network's frame. In the legacy
    /// frame each raster is the affine `TransformedMask` earlier builds used (same arithmetic as
    /// the clock worker's, so the costs of legacy saves are unchanged); in the world frame it is
    /// a `GeoMask` through longitude and latitude.
    pub(super) fn rebuild_water(&mut self) {
        let frame = self.w.net.frame();
        for r in &mut self.rasters {
            r.seen = pack_mask_in(frame, &r.mask, r.lon, r.lat);
        }
        let set = self.mask_set();
        self.w.net.set_water_mask(Box::new(set));
        self.reload_paid();
    }

    /// T-4272: `TrackWorld::reload` mid-game (the water arriving), which drops what is owed: worked out and paid first.
    pub(super) fn reload_paid(&mut self) {
        self.pay_owed();
        self.w.reload();
    }

    /// Plane metres to [lon, lat] in the loaded network's frame.
    pub fn to_lonlat(&self, x: f64, y: f64) -> Vec<f64> {
        let (lon, lat) = self.w.net.frame().to_lonlat(x, y);
        vec![lon, lat]
    }
    /// [lon, lat] to plane metres in the loaded network's frame.
    pub fn from_lonlat(&self, lon: f64, lat: f64) -> Vec<f64> {
        let (x, y) = self.w.net.frame().from_lonlat(lon, lat);
        vec![x, y]
    }
    /// The pack's water mask (notes/T-004.md): header `cell_m`, `origin_m`, `size`, and the
    /// `water_row` (u32) and `water_x` (u16) arrays.
    pub fn set_water(&mut self, cell: f64, x0: f64, y0: f64, w: u32, h: u32, row: &[u32], xs: &[u16]) {
        let m = RunMask::pack(cell, x0, y0, w, h, row.to_vec(), xs.to_vec());
        self.rasters.clear();
        self.w.net.set_water_mask(Box::new(m));
        self.reload_paid();
    }
}

impl TrackApi {
    fn build_ground(&mut self, ops: Vec<Op>, mut edges: Vec<u32>, mut nodes: Vec<u32>) -> Vec<f64> {
        let net = &self.w.net;
        let mut moved = false;
        for op in &ops {
            match op {
                Op::Edge { id, data: Some(_) } => edges.push(*id),
                Op::Split { edge, new_edge, .. } => edges.extend([*edge, *new_edge]),
                Op::Station { node, data: Some(_) } => nodes.push(*node),
                Op::Node { id, data: Some(_) } => {
                    nodes.push(*id);
                    if net.node_ok(*id) {
                        edges.extend(net.node_ports[*id as usize].ends().iter().map(|c| c >> 1));
                    }
                }
                Op::MovePlan(_) => moved = true,
                _ => {}
            }
        }
        edges.sort_unstable();
        edges.dedup();
        nodes.sort_unstable();
        nodes.dedup();
        // A pending move can cross a tile boundary. Read its new geometry, including stations
        // following the track, without changing the laid network or settling services.
        let inv = if moved { self.w.sketch_followed(Op::Batch(ops), false).ok() } else { None };
        let net = &self.w.net;
        let blocks = net.terrain_blocks_for(edges.iter().copied());
        // Counted blocks, counted water-mask points, then each road polyline with its point count.
        let mut out = vec![blocks.len() as f64];
        out.extend(blocks.into_iter().map(f64::from));
        nodes.retain(|&n| net.node_ok(n));
        out.push(nodes.len() as f64);
        for n in nodes {
            out.extend([net.node_x[n as usize], net.node_y[n as usize]]);
        }
        for e in edges {
            if !net.edge_ok(e) { continue; }
            let line = self.edge_render(e);
            out.push((line.len() / 3) as f64);
            for p in line.chunks_exact(3) { out.extend_from_slice(&p[..2]); }
        }
        if let Some(inv) = inv { self.w.unsketch(inv); }
        out
    }
}
