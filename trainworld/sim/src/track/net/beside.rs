//! T-6554: laying new tracks beside placed ones (spacing, platform clearance, stored ramp copy, short-piece 10 m
//! carry, and station push copy/prune on track-set edits).

use super::*;
use crate::track::tracks::TrackEase;

impl Network {
    /// T-6554: update `spread` for a track-set change on piece `piece` from `old_tracks` to `new_tracks`: drop pushes on
    /// removed keys, and copy the nearest old track's pushes (in `new_tracks` slot order) onto every newly added track.
    pub(crate) fn pushes_for_tracks(spread: &[Push], piece: u32, old_tracks: Option<&Tracks>, new_tracks: &Tracks) -> Vec<Push> {
        let mut next: Vec<Push> = spread
            .iter()
            .copied()
            .filter(|p| p.piece != piece || new_tracks.slot_of(p.key).is_some())
            .collect();
        if let Some(ot) = old_tracks {
            let recs = new_tracks.recs();
            for (slot, r) in recs.iter().enumerate() {
                if ot.slot_of(r.key).is_some() {
                    continue;
                }
                if let Some((_, o)) = recs
                    .iter()
                    .enumerate()
                    .filter(|(_, o)| ot.slot_of(o.key).is_some())
                    .min_by_key(|&(j, _)| slot.abs_diff(j))
                {
                    for &p in spread {
                        if p.piece == piece && p.key == o.key {
                            next.push(Push { key: r.key, ..p });
                        }
                    }
                }
            }
        }
        next
    }

    /// Whether a track added outside `old` on `left_side` of piece `e` needs a `PLATFORM_STRIP_M` gap (10 m instead of
    /// 4 m) to clear a station platform facing outward on that outer track. Single-to-double (`old.n() < 2`) joins into
    /// the pair at 4 m. When `unfaced_strip` is false (passing tracks), legacy unfaced stations (`face == 0`) stay at
    /// `pitch_m()`.
    fn needs_platform_strip(&self, e: u32, old: &Tracks, left_side: bool, unfaced_strip: bool, only_node: Option<u32>) -> bool {
        let n = old.n() as usize;
        if n < 2 || !self.edge_ok(e) {
            return false;
        }
        let outer_slot = if left_side { 0 } else { n - 1 };
        let outer_key = old.recs()[outer_slot].key;
        for p in self.platforms_on(e, 0.0) {
            if only_node.is_some_and(|node| p.node != node) {
                continue;
            }
            let Some(idx) = p.keys.iter().position(|&k| k == outer_key) else { continue };
            let own_key = p.own[idx];
            let Some((pe, _)) = self.anchor_of(p.node) else { continue };
            for (_, q) in self.node_platforms(p.node) {
                if let Some(PlatformAt::On { piece, key, face, .. }) = q.at() {
                    if piece == pe && key == own_key {
                        let raw = (face & FACE_SIDES) | (face_plan(face) & FACE_SIDES);
                        let all_faces = if p.flip { spread_face_swap(raw) } else { raw };
                        let outward = if left_side {
                            (all_faces & FACE_LEFT) != 0 || (unfaced_strip && all_faces == 0)
                        } else {
                            (all_faces & FACE_RIGHT) != 0 || (unfaced_strip && all_faces == 0)
                        };
                        if outward {
                            return true;
                        }
                    }
                }
            }
        }
        if unfaced_strip {
            for m in [self.edge_a[e as usize], self.edge_b[e as usize]] {
                if self.platform_len(m) == 0 || self.node_ports[m as usize].n == 0 {
                    continue;
                }
                if !self.node_ports[m as usize].ends().iter().any(|&c| c >> 1 == e) {
                    continue;
                }
                let covered = !self.by_track(m)
                    || self.piece_tracks(e).find(|&t| self.track(t).key == outer_key).is_some_and(|t| self.platform_on(m, t).is_some());
                if covered {
                    return true;
                }
            }
        }
        false
    }

    /// T-6554: for new tracks in `tracks` laid beside `old` on piece `e` (only before the first old track or after the
    /// last), keeps the piece's own `pitch_m()` spacing (at least 10 m where a station platform faces outward on that
    /// outer old track) and copies the adjacent old track's stored ramps onto each new track. Returns `(tracks, widened)`
    /// where `widened[0]` (left) and `widened[1]` (right) report whether that side was widened past `pitch_m()` for a
    /// platform.
    pub fn beside(&self, e: u32, old: &Tracks, tracks: Tracks) -> (Tracks, [bool; 2]) {
        self.beside_in(e, old, tracks, true, None)
    }

    /// T-6554: `beside` for passing tracks at station `node`: only `node`'s own faced outward platform edges widen to
    /// 10 m; unfaced stations and other stations on the same uncut piece keep `pitch_m()`.
    pub fn beside_faced(&self, e: u32, old: &Tracks, tracks: Tracks, node: Option<u32>) -> (Tracks, [bool; 2]) {
        self.beside_in(e, old, tracks, false, node)
    }

    fn beside_in(&self, e: u32, old: &Tracks, mut tracks: Tracks, unfaced_strip: bool, only_node: Option<u32>) -> (Tracks, [bool; 2]) {
        let (old_n, new_n) = (old.n() as usize, tracks.n() as usize);
        if old_n == 0 || new_n <= old_n {
            return (tracks, [false, false]);
        }
        let left = old.recs().first().and_then(|f| tracks.slot_of(f.key)).unwrap_or(0) as usize;
        let right = new_n.saturating_sub(left + old_n);
        if left + old_n > new_n {
            return (tracks, [false, false]);
        }
        let pitch = old.pitch_m();
        let strip_min = TRACK_PITCH_M + PLATFORM_STRIP_M;
        let def_m = |slot: usize| ((new_n - 1) as f64 / 2.0 - slot as f64) * TRACK_PITCH_M;
        let set_off = |r: &mut TrackRec, slot: usize, off: f64| {
            let (off_cm, def_cm) = ((off * 100.0).round() as i16, (def_m(slot) * 100.0).round() as i16);
            r.off = (off_cm != def_cm).then_some(off_cm);
        };
        let mut widened = [false, false];
        if left > 0 && pitch < strip_min - 1e-6 && self.needs_platform_strip(e, old, true, unfaced_strip, only_node) {
            let outer_off = old.slot_off_m(0);
            for i in 0..left {
                let s = left - 1 - i;
                set_off(&mut tracks.recs_mut()[s], s, outer_off + strip_min + i as f64 * pitch);
            }
            widened[0] = true;
        }
        if right > 0 && pitch < strip_min - 1e-6 && self.needs_platform_strip(e, old, false, unfaced_strip, only_node) {
            let outer_off = old.slot_off_m(old_n - 1);
            for i in 0..right {
                let s = left + old_n + i;
                set_off(&mut tracks.recs_mut()[s], s, outer_off - strip_min - i as f64 * pitch);
            }
            widened[1] = true;
        }
        let mut eases = tracks.eases().to_vec();
        if left > 0 {
            let adj_key = old.recs()[0].key;
            for s in 0..left {
                let new_key = tracks.recs()[s].key;
                for r in old.eases().iter().filter(|r| r.key == adj_key) {
                    eases.push(TrackEase { key: new_key, ..*r });
                }
            }
        }
        if right > 0 {
            let adj_key = old.recs()[old_n - 1].key;
            for s in left + old_n..new_n {
                let new_key = tracks.recs()[s].key;
                for r in old.eases().iter().filter(|r| r.key == adj_key) {
                    eases.push(TrackEase { key: new_key, ..*r });
                }
            }
        }
        if eases.len() != tracks.eases().len() {
            tracks.set_eases(eases);
        }
        (tracks, widened)
    }

    /// T-6554: carry a platform-widened 10 m spacing across shared joints onto any adjacent widened piece shorter than
    /// `EASE_M` (used by both Add a track and the panel), so the next piece with room carries the spacing ramp.
    pub fn carry_platform_strip(&self, items: &mut [(u32, &mut EdgeData, [bool; 2])]) {
        self.carry_platform_strip_under(items, crate::track::params::EASE_M);
    }

    /// T-6554: carry a platform-widened 10 m spacing to every part of a passing-track stretch, regardless of length.
    pub fn carry_platform_strip_all(&self, items: &mut [(u32, &mut EdgeData, [bool; 2])]) {
        self.carry_platform_strip_under(items, f64::INFINITY);
    }

    fn carry_platform_strip_under(&self, items: &mut [(u32, &mut EdgeData, [bool; 2])], max_len: f64) {
        if !items.iter().any(|x| x.2[0] || x.2[1]) {
            return;
        }
        let strip_min = TRACK_PITCH_M + PLATFORM_STRIP_M;
        loop {
            let mut changed = false;
            for i in 0..items.len() {
                let (e, strip) = (items[i].0, items[i].2);
                if !self.edge_ok(e) || self.edge_len[e as usize] >= max_len {
                    continue;
                }
                let old = &self.edge_recs[e as usize];
                let (old_n, new_n) = (old.n() as usize, items[i].1.tracks.n() as usize);
                if old_n < 2 || new_n <= old_n {
                    continue;
                }
                let pitch = old.pitch_m();
                if pitch >= strip_min - 1e-6 {
                    continue;
                }
                let left = old.recs().first().and_then(|f| items[i].1.tracks.slot_of(f.key)).unwrap_or(0) as usize;
                let right = new_n.saturating_sub(left + old_n);
                if left + old_n > new_n {
                    continue;
                }
                let (ea, eb) = (self.edge_a[e as usize], self.edge_b[e as usize]);
                let mut want = [false; 2];
                for &(f, _, f_strip) in items.iter() {
                    if f == e || (!f_strip[0] && !f_strip[1]) || !self.edge_ok(f) {
                        continue;
                    }
                    let (fa, fb) = (self.edge_a[f as usize], self.edge_b[f as usize]);
                    for (we, en) in [(0usize, ea), (1usize, eb)] {
                        let Some(wf) = (if fa == en { Some(0usize) } else if fb == en { Some(1usize) } else { None }) else { continue };
                        let flip = we == wf;
                        for side_e in 0..2 {
                            let side_f = if flip { 1 - side_e } else { side_e };
                            if f_strip[side_f] {
                                want[side_e] = true;
                            }
                        }
                    }
                }
                let add_l = want[0] && left > 0 && !strip[0];
                let add_r = want[1] && right > 0 && !strip[1];
                if !add_l && !add_r {
                    continue;
                }
                let delta = strip_min - pitch;
                let def_m = |slot: usize| ((new_n - 1) as f64 / 2.0 - slot as f64) * TRACK_PITCH_M;
                let shift = |tracks: &mut Tracks, s: usize, d_off: f64| {
                    let off = tracks.slot_off_m(s) + d_off;
                    let (off_cm, def_cm) = ((off * 100.0).round() as i16, (def_m(s) * 100.0).round() as i16);
                    tracks.recs_mut()[s].off = (off_cm != def_cm).then_some(off_cm);
                };
                if add_l {
                    for s in 0..left {
                        shift(&mut items[i].1.tracks, s, delta);
                    }
                    items[i].2[0] = true;
                }
                if add_r {
                    for s in new_n - right..new_n {
                        shift(&mut items[i].1.tracks, s, -delta);
                    }
                    items[i].2[1] = true;
                }
                changed = true;
            }
            if !changed {
                break;
            }
        }
    }
}
