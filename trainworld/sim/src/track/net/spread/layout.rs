//! A layout is an index of every station's pushes (`Spreads`). Reading in another one than today's asks where the tracks
//! are once some stations are laid, without storing their pushes or the piece ends laid again for them.

use super::*;
use crate::track::ends::LaidEnds;
use crate::track::lateral::TrackEase;
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::sync::Arc;

/// A platform's piece and key, from and to, m.
pub(super) type Span = (u32, u8, f64, f64);

/// Which platform sides of a station another station's solve counts.
pub(crate) enum Sides {
    /// The station isn't there, nor its pushes.
    Gone,
    Laid,
    /// The planned ones too.
    Planned,
    /// Laid later in the same edit: those on the tracks it had platforms on before.
    Before(Vec<Span>),
}

impl Sides {
    pub(super) fn has(&self, piece: u32, key: u8, face: u16) -> bool {
        match self {
            Self::Gone => false,
            Self::Laid => face_laid(face),
            Self::Planned => true,
            Self::Before(plats) => plats.iter().any(|p| (p.0, p.1) == (piece, key)),
        }
    }
}

impl Spreads {
    fn add_slow(&mut self, net: &Network, p: &Push) {
        let len = net.edge_len[p.piece as usize];
        for (a, b, v) in [(p.s[0] - p.l[0], p.s[0], p.v[0]), (p.s[1], p.s[1] + p.l[1], p.v[1])] {
            let (a, b) = (a.max(0.0), b.min(len));
            if b > a {
                self.slow.entry((p.piece, p.key)).or_default().push((a, b, v));
            }
        }
    }

    /// Adds the pushes held at station `owner` whose tracks are there.
    pub(super) fn add(&mut self, net: &Network, owner: u32, pushes: &[Push]) {
        let (mut first, mut many) = (None, false);
        for p in pushes.iter().filter(|p| net.edge_ok(p.piece) && net.edge_recs[p.piece as usize].slot_of(p.key).is_some()) {
            many |= *first.get_or_insert(p.piece) != p.piece;
            self.pieces.insert(p.piece);
            self.add_slow(net, p);
            self.by_piece.entry(p.piece).or_default().push(self.pushes.len());
            self.pushes.push((owner, *p));
        }
        if many {
            self.multi_piece_owners.push(owner);
        }
    }

    fn lay(&mut self, net: &Network, stations: &[u32], pushes: &[Push]) {
        let Some(&owner) = stations.first() else { return };
        let mut old = BTreeSet::new();
        for &m in stations {
            match self.relaid.insert(m, (owner, vec![])) {
                Some((_, pieces)) => old.extend(pieces),
                None => old.extend(net.stored_spread(m).iter().map(|p| p.piece)),
            }
        }
        for &e in &old {
            let Some(on) = self.by_piece.get_mut(&e) else { continue };
            on.retain(|&i| !stations.contains(&self.pushes[i].0));
            let left: Vec<Push> = on.iter().map(|&i| self.pushes[i].1).collect();
            if left.is_empty() {
                self.by_piece.remove(&e);
                self.pieces.remove(&e);
            }
            for r in net.edge_recs[e as usize].recs() {
                self.slow.remove(&(e, r.key));
            }
            for p in &left {
                self.add_slow(net, p);
            }
        }
        if old.len() > 1 {
            self.multi_piece_owners.retain(|o| !stations.contains(o));
        }
        self.add(net, owner, pushes);
        let pieces: BTreeSet<u32> = pushes.iter().map(|p| p.piece).collect();
        self.relaid.insert(owner, (owner, pieces.into_iter().collect()));
    }
}

impl Network {
    /// `read` with every push read from `layout`.
    pub(crate) fn in_layout<'a, T>(&'a self, layout: Arc<Spreads>, read: impl FnOnce(&'a Network) -> T) -> T {
        struct PutBack<'n>(&'n Network, Option<Arc<Spreads>>);
        impl Drop for PutBack<'_> {
            fn drop(&mut self) {
                self.0.spread_index.replace(self.1.take());
            }
        }
        let _was = PutBack(self, self.spread_index.replace(Some(layout)));
        read(self)
    }

    /// Puts `pushes` in `layout` in place of those `stations` have there. The first of them holds the pushes.
    pub(crate) fn lay_over(&self, layout: &mut Arc<Spreads>, stations: &[u32], pushes: &[Push]) {
        Arc::make_mut(layout).lay(self, stations, pushes);
    }

    /// Lays the ends `laid` again in `layout`, as Construct does (`TrackWorld::end_ops`).
    pub(crate) fn ease_over(&self, layout: &mut Arc<Spreads>, laid: &LaidEnds) {
        if laid.is_empty() { return; }
        let eases = self.in_layout(layout.clone(), |net| net.end_eases(laid));
        if !eases.is_empty() {
            Arc::make_mut(layout).eases.extend(eases.into_iter().map(|(e, eases)| (e, eases.into())));
        }
    }

    /// Piece `e`'s eases where the layout being read has laid its ends again. Never builds the index (`node_rail`).
    pub(crate) fn eases_laid(&self, e: u32) -> Option<Arc<[TrackEase]>> {
        self.spread_index.borrow().as_ref()?.eases.get(&e).cloned()
    }

    /// The pushes held at station `owner` in `layout`.
    pub(super) fn pushes_in<'a>(&'a self, layout: &Spreads, owner: u32) -> Cow<'a, [Push]> {
        match layout.relaid.get(&owner) {
            Some((_, pieces)) => pieces.iter().flat_map(|&e| layout.on(e)).map(|&i| layout.pushes[i]).filter(|x| x.0 == owner).map(|x| x.1).collect(),
            None => Cow::Borrowed(self.stored_spread(owner)),
        }
    }

    /// `station_spread` in the layout being read.
    pub(super) fn station_pushes(&self, n: u32) -> Vec<Push> {
        let all = self.spread_all();
        match all.relaid.get(&self.spread_node(n)) {
            Some(&(owner, _)) => self.pushes_in(&all, owner).into_owned(),
            None => self.station_spread(n).unwrap_or_default(),
        }
    }

    /// The stations with a push under one of the platforms `plats`. They give way: their curves are laid again after.
    pub(super) fn pushes_under(&self, plats: &[Span]) -> Vec<u32> {
        let all = self.spread_all();
        let mut out: Vec<u32> = plats.iter().flat_map(|&(e, key, lo, hi)| {
            all.on(e).iter().map(|&i| all.pushes[i]).filter(move |(_, q)| q.key == key && q.is_under(lo, hi)).map(|x| x.0)
        }).collect();
        out.sort_unstable();
        out.dedup();
        out
    }
}
