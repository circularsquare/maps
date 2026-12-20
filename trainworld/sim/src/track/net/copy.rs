//! Whole-network copier for save-size scaling tests (T-7239, landing 3a of notes/edit-speed-guard-plan.md).

use super::*;
use crate::track::building::Building;
use crate::track::bus::keep::{KeepLink, KeptStop};
use crate::track::bus::BusRoute;
use crate::track::ferry::FerryRoute;
use crate::track::geom::Pi;
use crate::track::lateral::TrackEase;
use crate::track::moves::Move;
use crate::track::runs::RunStop;
use crate::track::tracks::{BlueprintNode, TrackRec};
use crate::track::vias::Via;

fn copy_width(net: &Network) -> f64 {
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut see = |x: f64| {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
    };
    for n in 0..net.node_count() {
        if net.node_alive[n] {
            see(net.node_x[n]);
        }
    }
    for b in net.buildings.iter().flatten() {
        for p in &b.corners {
            see(p[0]);
        }
    }
    for k in net.keeps.iter().flatten() {
        see(k.x);
    }
    for r in net.line_bus.iter().flatten() {
        for p in &r.points {
            see(p[0]);
        }
    }
    for r in net.line_ferry.iter().flatten() {
        for p in &r.points {
            see(p[0]);
        }
    }
    ((max_x - min_x + 20_000.0) / 1000.0).ceil() * 1000.0
}

fn shift_pi(p: Pi, dx: f64) -> Pi {
    let Pi { x, y, radius, level } = p;
    Pi { x: x + dx, y, radius, level }
}

fn copy_sparse<T: Clone>(dst: &mut Vec<T>, src: &[T], k: usize, stride: usize, default: T, map: impl Fn(&T) -> T) {
    if src.is_empty() {
        return;
    }
    dst.resize(k * stride, default);
    dst.extend(src.iter().map(map));
}

/// Copy `src` `copies` times side by side (same `y`, shifted in `x`), remapping every id table
/// and destructuring `Network` and every id-bearing record by name so a new field fails to compile.
pub(crate) fn copy_network(src: &Network, auto_xos: &[u32], copies: usize) -> (Network, Vec<u32>) {
    let Network {
        origin_lon,
        origin_lat,
        frame_kind,
        frame: _,
        right_hand,
        node_alive,
        node_x,
        node_y,
        node_level,
        node_flying,
        stations,
        station_free: _,
        node_station,
        platforms,
        platform_free: _,
        node_platforms,
        node_ports: _,
        dg: _,
        dedges: _,
        stubs: _,
        stub_parts: _,
        node_heading: _,
        node_free: _,
        edge_alive,
        edge_a,
        edge_b,
        edge_tracks,
        edge_built,
        edge_day,
        edge_off,
        edge_pis,
        edge_thru,
        edge_kind,
        edge_sep,
        edge_recs,
        edge_limit,
        edge_ramp,
        edge_bundle,
        bundle_members,
        next_bundle,
        bundles_known,
        loaded_crossovers,
        auto_turnbacks,
        cycle_lenient: _,
        edge_infer: _,
        edge_len: _,
        edge_pieces: _,
        edge_vert: _,
        edge_water: _,
        edge_terrain: _,
        edge_roads: _,
        edge_cost: _,
        edge_time: _,
        edge_free: _,
        pis,
        pieces: _,
        verts: _,
        water: _,
        terrain_spans: _,
        road_spans: _,
        line_alive,
        line_day,
        line_exact,
        line_runs,
        line_vias,
        line_xo_drops,
        line_ones: _,
        line_beside: _,
        line_plats: _,
        load_table,
        line_only,
        line_back,
        line_one_way,
        line_kind,
        line_limit,
        line_fare_dist,
        line_weekend,
        line_tph_rest,
        rest_solved,
        settle_kept_rest,
        line_name,
        line_symbol,
        next_line_number,
        today,
        line_colour,
        line_stops,
        line_path,
        line_tph,
        line_trains,
        line_auto,
        rates_settled,
        rates_from_save,
        pace_from_save,
        settle_kept,
        line_dwell,
        line_turn,
        line_cars,
        line_fast,
        line_bus,
        line_ferry,
        line_group,
        line_group_name,
        line_group_look,
        line_group_outer,
        line_rank,
        node_rank,
        line_phase,
        line_split,
        line_pace,
        line_phase_rest,
        line_split_rest,
        line_pace_rest,
        line_offset,
        line_offset_rest,
        line_hold_rest,
        line_moves,
        line_autospace,
        line_daily,
        placing_rest: _,
        phases_placed,
        period_slot,
        slot_list,
        rows_default,
        line_rows,
        line_x,
        hours_default,
        line_mix: _,
        mix_moved: _,
        #[cfg(test)]
        slots_pinned: _,
        line_broken: _,
        line_free: _,
        stops,
        paths,
        links,
        apart,
        node_conns,
        next_end,
        buildings,
        keeps,
        keep_free: _,
        keep_epoch: _,
        crossings: _,
        grid: _,
        edge_lines_off: _,
        edge_lines: _,
        water_mask: _,
        terrain: _,
        roads: _,
        streets: _,
        time_zones: _,
        touch: _,
        track_changes: _,
        names_changed: _,
        names_all: _,
        repriced: _,
        priced: _,
        node_wet: _,
        mask_epoch: _,
        wet_cache: _,
        brt_lanes: _,
        busways: _,
        busways_planned: _,
        spread_index: _,
        spreads_known,
        ends_state,
        axes_old: _,
        axes_turned: _,
        faces_old: _,
        balloons_old: _,
        single_balloons_old: _,
        legacy_old: _,
        conns_old: _,
        links_old: _,
        move_plan,
        unmarked_crossovers: _,
        unmarked_branches: _,
    } = src;

    let step_x = copy_width(src);
    let n_nodes = node_alive.len() as u32;
    let n_stations = stations.len() as u32;
    let n_platforms = platforms.len() as u32;
    let n_edges = edge_alive.len() as u32;
    let n_lines = line_alive.len() as u32;
    let n_keeps = keeps.len() as u32;
    let end_stride = (*next_end).max(1);
    let bundle_stride = (*next_bundle).max(1);
    let group_stride = line_group
        .iter()
        .copied()
        .chain(line_group_outer.iter().flat_map(|v| v.iter().map(|g| g.group)))
        .max()
        .unwrap_or(0)
        + 1;
    let line_rank_stride = line_rank.iter().copied().max().unwrap_or(0);
    let node_rank_stride = node_rank.iter().copied().max().unwrap_or(0);

    let mut out = Network::new_in(*frame_kind, *origin_lon, *origin_lat, *right_hand);
    out.today = *today;
    out.bundles_known = *bundles_known;
    out.spreads_known = *spreads_known;
    out.ends_state = *ends_state;
    out.rest_solved = *rest_solved;
    out.rates_settled = *rates_settled;
    out.rates_from_save = *rates_from_save;
    out.pace_from_save = *pace_from_save;
    out.phases_placed = *phases_placed;
    out.period_slot = *period_slot;
    out.slot_list = *slot_list;
    out.rows_default = *rows_default;
    out.hours_default = *hours_default;
    out.next_end = if copies == 1 { *next_end } else { end_stride * copies as u32 };
    out.next_bundle = if copies == 1 { *next_bundle } else { bundle_stride * copies as u32 };
    out.next_line_number = if copies == 1 { *next_line_number } else { (*next_line_number).max(1) * copies as u32 };

    let mut out_auto_xos = Vec::with_capacity(auto_xos.len() * copies);

    for k in 0..copies {
        let ku = k as u32;
        let dx = k as f64 * step_x;
        let n_off = ku * n_nodes;
        let s_off = ku * n_stations;
        let p_off = ku * n_platforms;
        let e_off = ku * n_edges;
        let l_off = ku * n_lines;
        let k_off = ku * n_keeps;
        let end_off = ku * end_stride;
        let b_off = ku * bundle_stride;
        let g_off = ku * group_stride;
        let remap_end = |id: u32| if id == 0 { 0 } else { id + end_off };
        let remap_bundle = |id: u32| if id == 0 { 0 } else { id + b_off };
        let remap_group = |id: u32| if id == 0 { 0 } else { id + g_off };

        out.node_alive.extend_from_slice(node_alive);
        out.node_x.extend(node_x.iter().map(|&x| x + dx));
        out.node_y.extend_from_slice(node_y);
        out.node_level.extend_from_slice(node_level);
        out.node_flying.extend_from_slice(node_flying);
        out.node_station.extend(node_station.iter().map(|&s| if s == NO_STATION { NO_STATION } else { s + s_off }));
        out.node_platforms.extend(node_platforms.iter().map(|ps| ps.iter().map(|&p| p + p_off).collect()));
        copy_sparse(&mut out.node_conns, node_conns, k, n_nodes as usize, vec![], |cs| {
            cs.iter().map(|&(a, b)| (remap_end(a), remap_end(b))).collect()
        });
        copy_sparse(&mut out.node_rank, node_rank, k, n_nodes as usize, 0, |&r| {
            if r == 0 { 0 } else { r + ku * node_rank_stride }
        });

        out.stations.extend(stations.iter().map(|st| {
            st.as_ref().map(|s| {
                let Station { nodes, name, named, built, off, upgrades, berth, day, fare, own, road, spread, legacy } = s;
                Station {
                    nodes: nodes.iter().map(|&n| n + n_off).collect(),
                    name: name.clone(),
                    named: *named,
                    built: *built,
                    off: *off,
                    upgrades: *upgrades,
                    berth: berth.map(|[x, y]| [x + dx, y]),
                    day: *day,
                    fare: *fare,
                    own: own.clone(),
                    road: *road,
                    spread: spread.iter().map(|p| {
                        let Push { piece, key, s, d, l, v } = *p;
                        Push { piece: piece + e_off, key, s, d, l, v }
                    }).collect(),
                    legacy: *legacy,
                }
            })
        }));

        out.platforms.extend(platforms.iter().map(|pl| {
            pl.map(|p| {
                let Platform { node, len, place } = p;
                let place = match place {
                    PlatformPlace::Axis(a) => PlatformPlace::Axis(a),
                    PlatformPlace::Track(PlatformAt::On { piece, key, along, face }) => {
                        PlatformPlace::Track(PlatformAt::On { piece: piece + e_off, key, along, face })
                    }
                };
                Platform { node: node + n_off, len, place }
            })
        }));

        out.edge_alive.extend_from_slice(edge_alive);
        out.edge_a.extend(edge_a.iter().map(|&n| n + n_off));
        out.edge_b.extend(edge_b.iter().map(|&n| n + n_off));
        out.edge_tracks.extend_from_slice(edge_tracks);
        out.edge_built.extend_from_slice(edge_built);
        out.edge_day.extend_from_slice(edge_day);
        out.edge_off.extend_from_slice(edge_off);
        for &sp in edge_pis {
            let shifted: Vec<_> = pis.get(sp).iter().map(|&p| shift_pi(p, dx)).collect();
            let new_sp = out.pis.put(&shifted);
            out.edge_pis.push(new_sp);
        }
        out.edge_thru.extend(edge_thru.iter().map(|v| v.iter().map(|&p| shift_pi(p, dx)).collect()));
        out.edge_kind.extend_from_slice(edge_kind);
        out.edge_sep.extend_from_slice(edge_sep);
        out.edge_recs.extend(edge_recs.iter().enumerate().map(|(ei, tr)| {
            let mut tr = tr.clone();
            for r in tr.recs_mut() {
                let TrackRec { key: _, way: _, partner: _, join: _, end, planned: _, held: _, set: _, off: _ } = r;
                *end = [remap_end(end[0]), remap_end(end[1])];
            }
            for e in tr.eases() {
                let TrackEase { key: _, d: _, pos: _, len: _, win: _, shape: _ } = e;
            }
            let bps: Vec<BlueprintNode> = tr
                .blueprint_nodes()
                .iter()
                .map(|bp| {
                    let BlueprintNode { s, node, ends } = bp;
                    let mapped_node = *node + n_off;
                    if edge_alive[ei] {
                        out.dedges.bp_hosts.insert(mapped_node, ei as u32 + e_off);
                    }
                    BlueprintNode {
                        s: *s,
                        node: mapped_node,
                        ends: ends.iter().map(|&(key, [a, b])| (key, [remap_end(a), remap_end(b)])).collect(),
                    }
                })
                .collect();
            if !bps.is_empty() {
                tr.set_blueprint_nodes(bps);
            }
            tr
        }));
        out.edge_limit.extend_from_slice(edge_limit);
        out.edge_ramp.extend_from_slice(edge_ramp);
        out.edge_bundle.extend(edge_bundle.iter().map(|&b| {
            let Bundle { id, slot } = b;
            Bundle { id: remap_bundle(id), slot }
        }));
        for (&bid, members) in bundle_members {
            out.bundle_members.insert(remap_bundle(bid), members.iter().map(|&e| e + e_off).collect());
        }
        out.loaded_crossovers.extend(loaded_crossovers.iter().map(|&e| e + e_off));
        out.auto_turnbacks.extend(auto_turnbacks.iter().map(|&e| e + e_off));
        out_auto_xos.extend(auto_xos.iter().map(|&e| e + e_off));

        out.line_alive.extend_from_slice(line_alive);
        out.line_day.extend_from_slice(line_day);
        out.line_exact.extend_from_slice(line_exact);
        out.line_runs.extend(line_runs.iter().map(|runs| {
            runs.each_ref().map(|run| {
                run.iter()
                    .map(|&rs| {
                        let RunStop { node, side, place, pin, one, serves } = rs;
                        RunStop { node: node + n_off, side, place, pin, one, serves: serves + n_off }
                    })
                    .collect()
            })
        }));
        out.line_vias.extend(line_vias.iter().map(|vs| {
            vs.iter()
                .map(|&v| {
                    let Via { piece, key, s, hop: (ha, hb), hop_idx, run } = v;
                    Via { piece: piece + e_off, key, s, hop: (ha + n_off, hb + n_off), hop_idx, run }
                })
                .collect()
        }));
        out.line_xo_drops.extend(line_xo_drops.iter().map(|ds| ds.iter().map(|&[x, y]| [x + dx, y]).collect()));
        let LoadTable { lines: lt_lines, stations: lt_stations } = load_table;
        out.load_table.lines.extend(lt_lines.iter().map(|ss| {
            let SavedStops { ones, picks, plats } = ss;
            SavedStops {
                ones: ones.iter().map(|&(n, s)| (n + n_off, s)).collect(),
                picks: picks.iter().map(|&(a, b)| (a + n_off, b + n_off)).collect(),
                plats: plats.iter().map(|&(n, s, p)| (n + n_off, s, p)).collect(),
            }
        }));
        for (&n, slots) in lt_stations {
            out.load_table.stations.insert(n + n_off, slots.clone());
        }
        out.line_only.extend(line_only.iter().map(|os| os.iter().map(|&(n, kind)| (n + n_off, kind)).collect()));
        out.line_back.extend(line_back.iter().map(|b| {
            b.as_ref().map(|rb| {
                let RoutedBack { stops, path } = rb;
                RoutedBack {
                    stops: stops.iter().map(|&n| n + n_off).collect(),
                    path: path.iter().map(|&p| with_piece(p, path_edge(p) + e_off)).collect(),
                }
            })
        }));
        out.line_one_way.extend_from_slice(line_one_way);
        out.line_kind.extend_from_slice(line_kind);
        out.line_limit.extend_from_slice(line_limit);
        out.line_fare_dist.extend_from_slice(line_fare_dist);
        out.line_weekend.extend_from_slice(line_weekend);
        copy_sparse(&mut out.line_tph_rest, line_tph_rest, k, n_lines as usize, [0.0; SLOTS], |&v| v);
        out.settle_kept_rest.extend(settle_kept_rest.iter().map(|&(l, lv, r, rt, tr)| (l + l_off, lv, r, rt, tr)));
        out.line_name.extend(line_name.iter().cloned());
        out.line_symbol.extend(line_symbol.iter().cloned());
        out.line_colour.extend_from_slice(line_colour);
        for &sp in line_stops {
            let shifted: Vec<u32> = stops.get(sp).iter().map(|&n| n + n_off).collect();
            let new_sp = out.stops.put(&shifted);
            out.line_stops.push(new_sp);
        }
        for &sp in line_path {
            let shifted: Vec<_> = paths.get(sp).iter().map(|&p| with_piece(p, path_edge(p) + e_off)).collect();
            let new_sp = out.paths.put(&shifted);
            out.line_path.push(new_sp);
        }
        out.line_tph.extend_from_slice(line_tph);
        out.line_trains.extend_from_slice(line_trains);
        out.line_auto.extend_from_slice(line_auto);
        out.settle_kept.extend(settle_kept.iter().map(|&(l, lv, r, rt, tr)| (l + l_off, lv, r, rt, tr)));
        out.line_dwell.extend_from_slice(line_dwell);
        out.line_turn.extend_from_slice(line_turn);
        out.line_cars.extend_from_slice(line_cars);
        out.line_fast.extend_from_slice(line_fast);
        out.line_bus.extend(line_bus.iter().map(|b| {
            b.as_ref().map(|br| {
                let BusRoute { points, kinds, built, spacing, hand, hand_kept, exact, first_off, brt, brt_bp, only, size } = br;
                BusRoute {
                    points: points.iter().map(|&[x, y]| [x + dx, y]).collect(),
                    kinds: kinds.clone(),
                    built: *built,
                    spacing: *spacing,
                    hand: hand.as_ref().map(|h| h.iter().map(|&[x, y]| [x + dx, y]).collect()),
                    hand_kept: hand_kept.iter().map(|&[x, y]| [x + dx, y]).collect(),
                    exact: exact.iter().map(|&[x, y]| [x + dx, y]).collect(),
                    first_off: *first_off,
                    brt: *brt,
                    brt_bp: *brt_bp,
                    only: only.iter().map(|&([x, y], kind)| ([x + dx, y], kind)).collect(),
                    size: *size,
                }
            })
        }));
        out.line_ferry.extend(line_ferry.iter().map(|f| {
            f.as_ref().map(|fr| {
                let FerryRoute { points, kinds, v, built, boat } = fr;
                FerryRoute {
                    points: points.iter().map(|&[x, y]| [x + dx, y]).collect(),
                    kinds: kinds.clone(),
                    v: v.clone(),
                    built: *built,
                    boat: *boat,
                }
            })
        }));
        out.line_group.extend(line_group.iter().map(|&g| remap_group(g)));
        out.line_group_name.extend(line_group_name.iter().cloned());
        out.line_group_look.extend(line_group_look.iter().cloned());
        out.line_group_outer.extend(line_group_outer.iter().map(|gs| {
            gs.iter()
                .map(|g| {
                    let OuterGroup { group, name, look } = g;
                    OuterGroup { group: remap_group(*group), name: name.clone(), look: look.clone() }
                })
                .collect()
        }));
        copy_sparse(&mut out.line_rank, line_rank, k, n_lines as usize, 0, |&r| {
            if r == 0 { 0 } else { r + ku * line_rank_stride }
        });
        copy_sparse(&mut out.line_phase, line_phase, k, n_lines as usize, [0.0; SLOTS], |&v| v);
        copy_sparse(&mut out.line_split, line_split, k, n_lines as usize, [0.5; SLOTS], |&v| v);
        copy_sparse(&mut out.line_pace, line_pace, k, n_lines as usize, [0.0; SLOTS], |&v| v);
        copy_sparse(&mut out.line_phase_rest, line_phase_rest, k, n_lines as usize, [0.0; SLOTS], |&v| v);
        copy_sparse(&mut out.line_split_rest, line_split_rest, k, n_lines as usize, [0.5; SLOTS], |&v| v);
        copy_sparse(&mut out.line_pace_rest, line_pace_rest, k, n_lines as usize, [0.0; SLOTS], |&v| v);
        copy_sparse(&mut out.line_offset, line_offset, k, n_lines as usize, [None; SLOTS], |&v| v);
        copy_sparse(&mut out.line_offset_rest, line_offset_rest, k, n_lines as usize, [None; SLOTS], |&v| v);
        copy_sparse(&mut out.line_hold_rest, line_hold_rest, k, n_lines as usize, [0.0; SLOTS], |&v| v);
        copy_sparse(&mut out.line_moves, line_moves, k, n_lines as usize, std::sync::Arc::from([]), |ms| {
            ms.iter()
                .map(|&m| {
                    let Move { run, at, secs, kind, row, other_line, other_at } = m;
                    let other_line = if other_line == u32::MAX { u32::MAX } else { other_line + l_off };
                    Move { run, at, secs, kind, row, other_line, other_at }
                })
                .collect::<Vec<_>>()
                .into()
        });
        copy_sparse(&mut out.line_autospace, line_autospace, k, n_lines as usize, false, |&v| v);
        copy_sparse(&mut out.line_daily, line_daily, k, n_lines as usize, None, Clone::clone);
        copy_sparse(&mut out.line_rows, line_rows, k, n_lines as usize, 0, |&v| v);
        copy_sparse(&mut out.line_x, line_x, k, n_lines as usize, Default::default(), |&v| v);

        out.links.extend(links.iter().map(|&[a, b]| [a + n_off, b + n_off]));
        out.apart.extend(apart.iter().map(|&[a, b]| [a + n_off, b + n_off]));
        out.buildings.extend(buildings.iter().map(|b| {
            b.as_ref().map(|bldg| {
                let Building { name, corners } = bldg;
                Building { name: name.clone(), corners: corners.iter().map(|&[x, y]| [x + dx, y]).collect() }
            })
        }));
        out.keeps.extend(keeps.iter().map(|kp| {
            kp.as_ref().map(|keep| {
                let KeptStop { x, y, name, links } = keep;
                KeptStop {
                    x: *x + dx,
                    y: *y,
                    name: name.clone(),
                    links: links
                        .iter()
                        .map(|&lk| match lk {
                            KeepLink::Station(n) => KeepLink::Station(n + n_off),
                            KeepLink::Keep(id) => KeepLink::Keep(id + k_off),
                        })
                        .collect(),
                }
            })
        }));
        let MovePlan { nodes: mp_nodes, edges: mp_edges, anchors: mp_anchors, off: mp_off } = move_plan;
        for (&n, &(x, y, lv)) in mp_nodes {
            out.move_plan.nodes.insert(n + n_off, (x + dx, y, lv));
        }
        for (&e, (ep, kind)) in mp_edges {
            out.move_plan.edges.insert(e + e_off, (ep.iter().map(|&p| shift_pi(p, dx)).collect(), *kind));
        }
        for (&n, &mid) in mp_anchors {
            out.move_plan.anchors.insert(n + n_off, mid);
        }
        for &root in mp_off {
            let shifted = if root & 1 == 0 {
                ((root >> 1) + n_off) << 1
            } else {
                (((root >> 1) + e_off) << 1) | 1
            };
            out.move_plan.off.insert(shifted);
        }
    }

    let tn = out.node_alive.len();
    let te = out.edge_alive.len();
    let tl = out.line_alive.len();
    out.node_ports = vec![Ports::default(); tn];
    out.node_heading = vec![0.0; tn];
    out.node_free = (0..tn as u32).filter(|&i| !out.node_alive[i as usize]).collect();
    out.station_free = (0..out.stations.len() as u32).filter(|&i| out.stations[i as usize].is_none()).collect();
    out.platform_free = (0..out.platforms.len() as u32).filter(|&i| out.platforms[i as usize].is_none()).collect();
    out.edge_infer = vec![0; te];
    out.edge_len = vec![0.0; te];
    out.edge_pieces = vec![Default::default(); te];
    out.edge_vert = vec![Default::default(); te];
    out.edge_water = vec![Default::default(); te];
    out.edge_terrain = vec![Default::default(); te];
    out.edge_roads = vec![Default::default(); te];
    out.edge_cost = vec![0.0; te];
    out.edge_time = vec![0.0; te];
    out.edge_free = (0..te as u32).filter(|&i| !out.edge_alive[i as usize]).collect();
    out.line_ones = vec![vec![]; tl];
    out.line_beside = vec![false; tl];
    out.line_plats = vec![vec![]; tl];
    out.line_mix = vec![None; tl];
    out.line_broken = vec![false; tl];
    out.line_free = (0..tl as u32).filter(|&i| !out.line_alive[i as usize]).collect();
    out.keep_free = (0..out.keeps.len() as u32).filter(|&i| out.keeps[i as usize].is_none()).collect();

    out.touch_all();
    let touch = out.take_touch();
    out.derive(&touch);
    (out, out_auto_xos)
}
