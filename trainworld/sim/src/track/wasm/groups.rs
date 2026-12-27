//! Line groups (T-1791, T-3423) and hand list order (T-1813).

use super::*;

#[wasm_bindgen]
impl TrackApi {
    // ---- line groups (T-1791): a grouping for the Lines tab; no service edit
    /// A group number no live line has, at any depth.
    pub fn new_line_group(&self) -> u32 {
        let n = &self.w.net;
        (0..n.line_count()).filter(|&l| n.line_ok(l as u32)).flat_map(|l| std::iter::once(n.line_group[l]).chain(n.line_group_outer[l].iter().map(|o| o.group))).max().unwrap_or(0) + 1
    }
    /// T-3423: the groups a line's own group sits in, nearest first.
    pub fn line_group_outer(&self, id: u32) -> Vec<u32> {
        if self.w.net.line_ok(id) { self.w.net.line_group_outer[id as usize].iter().map(|o| o.group).collect() } else { vec![] }
    }
    /// The name of the `k`th group around a line's own (`line_group_outer`), empty for the default.
    pub fn line_group_outer_name(&self, id: u32, k: u32) -> String {
        self.outer_at(id, k).map_or_else(String::new, |o| o.name.clone())
    }
    /// The bullet text of the `k`th group around a line's own, empty for none set.
    pub fn line_group_outer_symbol(&self, id: u32, k: u32) -> String {
        self.outer_at(id, k).map_or_else(String::new, |o| o.look.symbol.clone())
    }
    /// The bullet colour of the `k`th group around a line's own, -1 for none set.
    pub fn line_group_outer_colour(&self, id: u32, k: u32) -> i32 {
        self.outer_at(id, k).and_then(|o| o.look.colour).map_or(-1, |c| c as i32)
    }
    /// T-3423: put `lines` and the groups `groups` straight in `group` (0: in no group), one undoable
    /// edit. A group no line is in yet is made inside `parent` (0: at the top). Refused for a group put
    /// in itself or in a group inside it.
    pub fn set_group_members(&mut self, lines: &[u32], groups: &[u32], group: u32, parent: u32) -> u32 {
        let n = &self.w.net;
        if let Some(&l) = lines.iter().find(|&&l| !n.line_ok(l)) {
            return self.refuse(Issue::NoSuchLine { line: l });
        }
        let mut chains = group_chains(n);
        let target = if group == 0 {
            vec![]
        } else {
            let at = chain_from(&chains, group);
            if !at.is_empty() { at } else if parent == group { return self.refuse(Issue::NoSuchLine { line: u32::MAX }); } else {
                let up = chain_from(&chains, parent);
                if parent != 0 && up.is_empty() { return self.refuse(Issue::NoSuchLine { line: u32::MAX }); }
                std::iter::once(OuterGroup { group, ..Default::default() }).chain(up).collect()
            }
        };
        for &g in groups {
            if g == 0 || target.iter().any(|o| o.group == g) || chain_from(&chains, g).is_empty() {
                return self.refuse(Issue::NoSuchLine { line: u32::MAX });
            }
        }
        for (l, c) in chains.iter_mut() {
            if lines.contains(l) {
                *c = target.clone();
            } else if let Some(k) = c.iter().position(|o| groups.contains(&o.group)) {
                c.truncate(k + 1);
                c.extend(target.iter().cloned());
            }
        }
        self.run_chains(chains)
    }
    /// Put `lines` in `group` (0: out of any group), one undoable edit; a group no line is in yet is
    /// made at the top. A line joining takes the group's name.
    pub fn set_line_group(&mut self, lines: &[u32], group: u32) -> u32 {
        self.set_group_members(lines, &[], group, 0)
    }
    /// A line's group, 0 for none.
    pub fn line_group(&self, id: u32) -> u32 {
        if self.w.net.line_ok(id) { self.w.net.line_group[id as usize] } else { 0 }
    }
    /// A line's group's name as the player set it, empty for the default.
    pub fn line_group_name(&self, id: u32) -> String {
        if self.w.net.line_ok(id) { self.w.net.line_group_name[id as usize].clone() } else { String::new() }
    }
    /// Name a group (empty: its oldest line's name again), one undoable edit.
    pub fn set_line_group_name(&mut self, group: u32, name: String) -> u32 {
        self.edit_group(group, |o| o.name = name.clone())
    }
    /// T-1813: a group's bullet text (empty: from its name) and colour (negative: the colour most
    /// of its lines share), one undoable edit.
    pub fn set_line_group_look(&mut self, group: u32, symbol: String, colour: i32) -> u32 {
        let look = GroupLook { symbol, colour: u32::try_from(colour).ok().map(|c| c & 0xff_ffff) };
        self.edit_group(group, |o| o.look = look.clone())
    }
    /// A group's bullet text set by hand, empty for none.
    pub fn line_group_symbol(&self, id: u32) -> String {
        if self.w.net.line_ok(id) { self.w.net.line_group_look[id as usize].symbol.clone() } else { String::new() }
    }
    /// A group's bullet colour set by hand, -1 for none.
    pub fn line_group_colour(&self, id: u32) -> i32 {
        if self.w.net.line_ok(id) { self.w.net.line_group_look[id as usize].colour.map_or(-1, |c| c as i32) } else { -1 }
    }
    // ---- T-1813: the Lines and Stations tabs' hand order, a setting outside the undo history
    /// Set the hand order of lines (`kind` 0) or stations (1) to `ids`, first first; empty: none.
    pub fn set_list_order(&mut self, kind: u8, ids: &[u32]) {
        let n = &mut self.w.net;
        let len = if kind == 0 { n.line_count() } else { n.node_count() };
        let rank = if kind == 0 { &mut n.line_rank } else { &mut n.node_rank };
        rank.clear();
        rank.resize(len, 0);
        for (i, &id) in ids.iter().enumerate() {
            if (id as usize) < len && rank[id as usize] == 0 { rank[id as usize] = i as u32 + 1; }
        }
    }
    /// The hand order of lines (`kind` 0) or stations (1): the live ids with a place, first first.
    pub fn list_order(&self, kind: u8) -> Vec<u32> {
        let n = &self.w.net;
        let (rank, ok): (&[u32], &dyn Fn(u32) -> bool) = if kind == 0 { (&n.line_rank, &|l| n.line_ok(l)) } else { (&n.node_rank, &|k| n.node_ok(k)) };
        let mut v: Vec<(u32, u32)> = rank.iter().enumerate().filter(|&(id, &r)| r > 0 && ok(id as u32)).map(|(id, &r)| (r, id as u32)).collect();
        v.sort_unstable();
        v.into_iter().map(|x| x.1).collect()
    }
}

impl TrackApi {
    /// Change a group's name or bullet on every line in it, at any depth (T-1791, T-1813, T-3423), in
    /// one undoable edit.
    fn edit_group(&mut self, group: u32, f: impl Fn(&mut OuterGroup)) -> u32 {
        let n = &self.w.net;
        let mut chains = group_chains(n);
        let mut any = false;
        for (_, c) in chains.iter_mut() {
            if let Some(o) = c.iter_mut().find(|o| group != 0 && o.group == group) {
                f(o);
                any = true;
            }
        }
        if !any {
            return self.refuse(Issue::NoSuchLine { line: u32::MAX });
        }
        self.run_chains(chains)
    }
    fn run_chains(&mut self, chains: Vec<(u32, Vec<OuterGroup>)>) -> u32 {
        let ops = chain_ops(&self.w.net, chains);
        if ops.is_empty() {
            return 0;
        }
        self.run(Op::Batch(ops))
    }
    fn outer_at(&self, id: u32, k: u32) -> Option<&OuterGroup> {
        if self.w.net.line_ok(id) { self.w.net.line_group_outer[id as usize].get(k as usize) } else { None }
    }
    /// T-7839: if deleting `gone` leaves one line directly in the outermost group of `gone`'s
    /// chain and that group has no name or custom bullet, return the op that ungroups that line.
    pub(super) fn lone_group_op(&self, gone: u32) -> Option<Op> {
        let n = &self.w.net;
        if !n.line_ok(gone) {
            return None;
        }
        let i = gone as usize;
        let (g, name, look) = match n.line_group_outer[i].last() {
            Some(o) => (o.group, o.name.as_str(), &o.look),
            None => (n.line_group[i], n.line_group_name[i].as_str(), &n.line_group_look[i]),
        };
        if g == 0 || !name.is_empty() || *look != GroupLook::default() {
            return None;
        }
        let mut lone = None;
        for l in 0..n.line_count() as u32 {
            if l == gone || !n.line_ok(l) {
                continue;
            }
            let j = l as usize;
            let own = n.line_group[j] == g;
            let nested = n.line_group_outer[j].iter().any(|o| o.group == g);
            if !own && !nested {
                continue;
            }
            if !own || lone.is_some() {
                return None;
            }
            lone = Some(l);
        }
        chain_ops(n, vec![(lone?, vec![])]).into_iter().next()
    }
}

/// T-3423: every live line with its chain: its own group first, then the groups around it (empty for
/// a line in no group).
fn group_chains(n: &Network) -> Vec<(u32, Vec<OuterGroup>)> {
    (0..n.line_count() as u32).filter(|&l| n.line_ok(l)).map(|l| {
        let i = l as usize;
        if n.line_group[i] == 0 { return (l, vec![]); }
        let own = OuterGroup { group: n.line_group[i], name: n.line_group_name[i].clone(), look: n.line_group_look[i].clone() };
        (l, std::iter::once(own).chain(n.line_group_outer[i].iter().cloned()).collect())
    }).collect()
}

/// The chain from group `g` outward, `g` first, as its lines have it; empty for 0 or no such group.
fn chain_from(chains: &[(u32, Vec<OuterGroup>)], g: u32) -> Vec<OuterGroup> {
    if g == 0 { return vec![]; }
    chains.iter().find_map(|(_, c)| c.iter().position(|o| o.group == g).map(|k| c[k..].to_vec())).unwrap_or_default()
}

fn chain_ops(n: &Network, chains: Vec<(u32, Vec<OuterGroup>)>) -> Vec<Op> {
    chains.into_iter().filter_map(|(l, c)| {
        let i = l as usize;
        let (own, outer) = c.split_first().map_or((OuterGroup::default(), &[][..]), |(a, b)| (a.clone(), b));
        if n.line_group[i] == own.group && n.line_group_name[i] == own.name && n.line_group_look[i] == own.look && n.line_group_outer[i] == outer {
            return None;
        }
        let mut d = n.line_data(l).unwrap();
        d.group = own.group;
        d.group_name = own.name;
        d.group_look = own.look;
        d.outer = outer.to_vec();
        Some(Op::Line { id: l, data: Some(d) })
    }).collect()
}
