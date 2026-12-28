//! What a click on the map would do to a rail line, for the hover to draw: the click's own edit as a dry run (R36).

use super::lines::drawn_edges;
use super::route_search::turn_nodes;
use super::*;
use crate::track::hover::Pointed;

/// What a click puts on the line.
#[derive(Clone, Copy)]
pub(super) enum Adds {
    Nothing,
    Stop(u32),
    /// A waypoint on this piece.
    Via(u32),
}

pub(super) struct DryClick {
    pub code: u32,
    pub offer: bool,
    pub issues: Vec<Issue>,
    /// `last_click_tier` after the click.
    pub taken: (f64, f64),
    /// The click leaves the line without a route, and no track joins what it adds to the stop before or after it.
    pub unjoined: bool,
    pub edges: Vec<u32>,
    pub rows: Vec<f64>,
}

#[wasm_bindgen]
impl TrackApi {
    /// T-5875 (R36): dry-run preview of a plain click (`toggle_stop`) on `station`: `[tier, a, b]` on refusal or no
    /// line, else `[tier, a, unjoined, n, edges(n), rows...]`. `tier` is 1, 2 or 4 (`insert_tier`; `a` is the reversal
    /// node) when the dry click added a stop or a waypoint, or a refusal tier (`refusal_tier`), else `-1` so the bulk tier
    /// stands. `unjoined` is 1 or -1 (`DryClick`). `edges` are the existing edges the click leaves drawn; `rows` are
    /// `line_polylines` of the line in the dry state. Every `*_path` here answers in this form.
    pub fn click_path(&mut self, line: u32, station: u32) -> Vec<f64> {
        self.path_after(Pointed::Station { line, station }, line, Adds::Stop(station), |a| a.toggle_stop(line, station))
    }

    /// `add_line_via`'s.
    pub fn via_path(&mut self, line: u32, edge: u32, slot: u32, at: f64) -> Vec<f64> {
        self.path_after(Pointed::Track { line, edge, slot, at }, line, Adds::Via(edge), |a| a.add_line_via(line, edge, slot, at))
    }

    /// `drop_line_via`'s.
    pub fn drop_via_path(&mut self, line: u32, k: u32) -> Vec<f64> {
        self.path_after(Pointed::Via { line, k }, line, Adds::Nothing, |a| a.drop_line_via(line, k))
    }

    /// `remove_exact_stop`'s.
    pub fn drop_stop_path(&mut self, line: u32, run: u32, idx: u32) -> Vec<f64> {
        self.path_after(Pointed::Stop { line, run, idx }, line, Adds::Nothing, |a| a.remove_exact_stop(line, run, idx))
    }

    /// Whether the last `*_path` or `platform_reach_at` stopped on the way (`Hover`): what it gave is no answer, and asked
    /// again it goes on.
    pub fn pointer_paused(&self) -> bool {
        self.w.net.hover.left_off()
    }
}

impl TrackApi {
    fn path_after(&mut self, at: Pointed, line: u32, adds: Adds, edit: impl Fn(&mut Self) -> u32) -> Vec<f64> {
        self.pointed(at, |a| {
            if a.preview_rail_line(line).is_none() { return vec![]; }
            pack_path(&a.dry_click(line, true, adds, &edit))
        })
    }

    pub(super) fn dry_click(&mut self, line: u32, with_rows: bool, adds: Adds, edit: impl FnOnce(&mut Self) -> u32) -> DryClick {
        let out = self.dry(false, |a| {
            // (an edit that adds nothing records none)
            a.last_click_tier = (-1.0, -1.0);
            let code = edit(a);
            let taken = a.last_click_tier;
            let Some(ld) = (code == 0).then(|| a.w.net.line_data(line)).flatten() else {
                return (code, (-1.0, -1.0), false, vec![], vec![]);
            };
            if !with_rows || (taken == (-1.0, -1.0) && !a.dry.as_ref().is_some_and(|d| d.tried)) {
                return (0, taken, false, vec![], vec![]);
            }
            let edges = drawn_edges(&a.w.net, line, &ld);
            let rows = super::polylines::rows_after(a, line);
            (0, taken, unjoined(&a.w.net, line, &ld, adds), edges, rows)
        });
        let (code, taken, unjoined, edges, rows) = out.value;
        let edges = edges.into_iter().filter(|&e| self.w.net.edge_ok(e)).collect();
        DryClick { code, offer: out.offer, issues: out.issues, taken, unjoined, edges, rows }
    }

    pub(super) fn click_snapshot(&self, id: u32) -> Option<(LineData, Vec<u32>, Vec<u32>)> {
        let d = self.preview_rail_line(id)?;
        let prev_app = crate::track::net::app_path(&d.path);
        let prev_turns = turn_nodes(&self.w.net, &d);
        Some((d, prev_app, prev_turns))
    }

    pub(super) fn record_click_tier(
        &mut self,
        id: u32,
        r: u32,
        snap: Option<(LineData, Vec<u32>, Vec<u32>)>,
        added: impl FnOnce(&LineData, &LineData) -> bool,
    ) {
        self.last_click_tier = if r == 0 {
            snap.and_then(|(before, prev_app, prev_turns)| {
                let ld = self.w.net.line_data(id)?;
                added(&before, &ld).then(|| insert_tier(&self.w.net, &prev_app, &prev_turns, &ld))
            }).unwrap_or((-1.0, -1.0))
        } else {
            (-1.0, -1.0)
        };
    }

    /// `edit`, which adds a stop or a waypoint to line `id` where it goes through, with its tier recorded.
    pub(super) fn recorded(&mut self, id: u32, edit: impl FnOnce(&mut Self) -> u32) -> u32 {
        let snap = self.click_snapshot(id);
        let r = edit(self);
        self.record_click_tier(id, r, snap, |_, _| true);
        r
    }
}

fn refusal_tier(issues: &[Issue]) -> (f64, f64, f64) {
    issues.iter().find_map(|i| match i {
        Issue::LinePath { .. } => Some((3.0, -1.0, -1.0)),
        Issue::TramTrack { .. } => Some((9.0, -1.0, -1.0)),
        Issue::OneWayReach { .. } | Issue::NoWayBack { .. } | Issue::NoLapBack { .. } => Some((11.0, -1.0, -1.0)),
        Issue::NoRoomForCrossovers { from, to, .. } => Some((12.0, *from as f64, *to as f64)),
        Issue::ViaFull { .. } => Some((13.0, -1.0, -1.0)),
        _ => None,
    }).unwrap_or((-1.0, -1.0, -1.0))
}

pub(super) fn put_tail(out: &mut Vec<f64>, click: &DryClick) {
    if click.code != 0 || click.rows.is_empty() {
        return;
    }
    out.reserve(1 + click.edges.len() + click.rows.len());
    out.push(click.edges.len() as f64);
    out.extend(click.edges.iter().map(|&e| e as f64));
    out.extend_from_slice(&click.rows);
}

fn pack_path(click: &DryClick) -> Vec<f64> {
    if click.code != 0 {
        let (tier, a, b) = refusal_tier(&click.issues);
        return vec![tier, a, b];
    }
    let mut out = vec![click.taken.0, click.taken.1, if click.unjoined { 1.0 } else { -1.0 }];
    put_tail(&mut out, click);
    out
}

/// `DryClick::unjoined` of line `line` as the click left it (`ld`). False with no stop before or after.
fn unjoined(net: &Network, line: u32, ld: &LineData, adds: Adds) -> bool {
    if !ld.path.is_empty() {
        return false;
    }
    let runs = ld.circuit.runs();
    let node = |r: usize, i: usize| runs[r].get(i).map(|s| s.node);
    let place = match adds {
        Adds::Nothing => None,
        Adds::Stop(station) => (0..2).find_map(|r| {
            let i = runs[r].iter().position(|s| s.node == station || s.serves == station)?;
            Some((runs[r][i].node, [i.checked_sub(1).and_then(|i| node(r, i)), node(r, i + 1)]))
        }),
        Adds::Via(piece) => ld.circuit.all_vias().find(|v| v.2.piece == piece)
            .map(|(r, hop, _)| (net.edge_a[piece as usize], [node(r, hop), node(r, hop + 1)])),
    };
    let Some((added, beside)) = place else { return false };
    let tram = net.line_tram(line);
    beside.iter().any(Option::is_some) && !beside.into_iter().flatten().any(|n| net.joined_by(added, n, tram))
}

/// Tier 4 with the first new partway reversal node, else 1 if `app_path(new.path)` keeps `prev_app`, else 2.
fn insert_tier(net: &Network, prev_app: &[u32], prev_turns: &[u32], new: &LineData) -> (f64, f64) {
    match turn_nodes(net, new).into_iter().find(|t| !prev_turns.contains(t)) {
        Some(t) => (4.0, t as f64),
        None if prev_app.is_empty() || crate::track::net::app_path(&new.path).windows(prev_app.len()).any(|w| w == prev_app) => (1.0, -1.0),
        None => (2.0, -1.0),
    }
}
