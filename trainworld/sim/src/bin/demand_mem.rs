//! T-2496: what a solving demand worker's heap holds on the real New York network, stage by stage, natively
//! (the counting allocator). Opens the real save's zones fine with their everyday layers, the regional
//! market of the market packs around New York, gives every population the real network and solves the
//! five periods with crowding rounds, as `demand.worker.ts` does.
//!
//!   cargo run --release --features demand --bin demand_mem -- [--zones nyc,nhv,hfd,lck]
//!       [--market nyc,phl,pvd,nhv,spf,wor,hfd,lhg,lck] [--rounds 2] [--parts] [--net nyc] [--network FILE] [--lines FILE]
//!
//! `--net tyo` reads `data/work/realnet/tyo_real_track.json` in Tokyo's frame (an empty `--market ""` is a phone's
//! solve, which has no market).
//!
//! `--network FILE` solves a save's network as the game packs it (`checks/figure-net.mjs` writes the file): its open cities
//! for `--zones` and no market unless they are given, and the run times, connections, service hours, stairs and the rest
//! the game gives demand, including each population's fares. It prints each input's entries and hash first, so where two runs differ the
//! input that differs is named.
//!
//! `--parts` prints each population's structures (`mem_parts`) after the solve; `--stages` marks each population's
//! solve and each crowding round inside a period.
//!
//! `--app-order` solves as the game's worker does a cluster with no market (a phone's start): round by round over
//! the five periods, the skims released after each period's stage (period by period without it, which keeps
//! fewer periods held at a round's peak). Its rail trips differ from the default order's (it crowds on the
//! boardings too and holds the last round to the trains' room), so compare totals within one order.
//! T-3160: on the Tokyo real-network start (`--zones tyo,tcg,gnm,yns,szo --market "" --net tyo --app-order`)
//! the peak is a crowding round's period 4: every period held, the crowded graph's skims, one pass's working set.

use serde_json::Value;
use trainworld_sim::demand::alloc;
use trainworld_sim::demand::api::{release_skims, DemandApi};
use trainworld_sim::demand::clock::now_ms;
use trainworld_sim::demand::everyday::EverydayApi;
use trainworld_sim::demand::intercity::{world_json, IntercityApi, MarketPacks};
use trainworld_sim::demand::network::{hash_words, GameNet, LineKind, RealNet, SetOn, PERIODS};
use trainworld_sim::demand::pack;
use trainworld_sim::track::frame::Frame;

struct Stage {
    last: usize,
    t: f64,
}

impl Stage {
    fn mark(&mut self, what: &str) {
        let (now, peak) = (alloc::current(), alloc::peak());
        println!(
            "{what:<44} live {:>7.1} MB  {:>+7.1}  peak since last {:>7.1} MB  {:>6.0} ms",
            alloc::mb(now),
            alloc::mb(now) - alloc::mb(self.last),
            alloc::mb(peak),
            now_ms() - self.t
        );
        self.last = now;
        self.t = now_ms();
        alloc::reset_peak();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str| -> Option<String> {
        let i = args.iter().position(|a| a == k)?;
        match args.get(i + 1) {
            Some(v) if !v.starts_with("--") => Some(v.clone()),
            _ => {
                let what = match k {
                    "--lines" | "--network" => "a FILE argument",
                    _ => "a value",
                };
                eprintln!("error: {k} requires {what}");
                std::process::exit(2);
            }
        }
    };
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    // T-5046: `agent_cargo.py figures` points this at master's committed game json, so a tree's figures are master's (a tree's own copies
    // are the main tree's uncommitted world-run json, which moves the market's rows)
    let game = std::env::var("TW_GAME_JSON").unwrap_or(format!("{root}/app/src/game"));
    let packed = get("--network").map(|p| {
        GameNet::from_json(serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap()).unwrap_or_else(|why| {
            eprintln!("error: {p}: {why}");
            std::process::exit(2);
        })
    });
    let (own_zones, own_market) = packed.as_ref().map_or(("nyc,nhv,hfd,lck".into(), "nyc,phl,pvd,nhv,spf,wor,hfd,lhg,lck"), |n| (n.zones.join(","), ""));
    let zones: Vec<String> = get("--zones").unwrap_or(own_zones).split(',').filter(|s| !s.is_empty()).map(String::from).collect();
    if let Some(n) = &packed {
        n.require_fares(&zones).unwrap_or_else(|why| {
            eprintln!("error: {why}");
            std::process::exit(2);
        });
    }
    let markets: Vec<String> = get("--market").unwrap_or(own_market.into()).split(',').filter(|s| !s.is_empty()).map(String::from).collect();
    let rounds: usize = get("--rounds").map_or(2, |v| v.parse().unwrap());
    let parts = args.iter().any(|a| a == "--parts");
    let lines_out = get("--lines");
    let set_arg = get("--set");
    let mut st = Stage { last: alloc::current(), t: now_ms() };
    st.mark("start");

    let reg: Value = serde_json::from_str(&std::fs::read_to_string(format!("{game}/registry.json")).unwrap()).unwrap();
    let origin = |id: &str| {
        let c = reg["cities"].as_array().unwrap().iter().find(|c| c["id"] == id).unwrap();
        (c["origin"]["lon"].as_f64().unwrap(), c["origin"]["lat"].as_f64().unwrap())
    };
    let att_rows = pack::parse_attractions(&std::fs::read_to_string(format!("{game}/attractions.json")).unwrap()).unwrap();
    st.mark("registry, attractions read");

    // the zones, fine, each with its everyday layer
    let mut pops: Vec<(String, DemandApi, Option<EverydayApi>)> = vec![];
    for id in &zones {
        let (h, b) = pack::load_raw(&format!("{root}/data/packs/{id}.json")).unwrap();
        let a = DemandApi::at_level(&h, &b, 0).unwrap();
        st.mark(&format!("{id}: commutes (DemandApi)"));
        let (lon0, lat0) = origin(id);
        let near = pack::project_attractions(&att_rows, lon0, lat0, 400_000.0);
        let e = EverydayApi::beside_with(&a, &h, &b, &near).ok();
        drop((h, b));
        st.mark(&format!("{id}: everyday (EverydayApi)"));
        pops.push((id.clone(), a, e));
    }

    // the market: the world's rows, then the market packs, then the composition
    let mut ic: Option<IntercityApi> = None;
    if !markets.is_empty() {
        let by_id: Value = serde_json::from_str(&std::fs::read_to_string(format!("{game}/market-rows.json")).unwrap()).unwrap();
        let world = world_json(&reg, &by_id, &att_rows).unwrap();
        drop(by_id);
        let mut h = MarketPacks::new(&world).unwrap();
        drop(world);
        st.mark("market: world rows (MarketPacks)");
        for id in &markets {
            h.add(&std::fs::read_to_string(format!("{root}/data/packs/{id}.market.json")).unwrap(), &[]).unwrap();
        }
        st.mark(&format!("market: {} packs added", markets.len()));
        let a = h.market().unwrap();
        st.mark("market: composed (IntercityApi)");
        if parts { println!("\nmarket packs held:\n{}", h.mem_report()); }
        ic = Some(a);
        std::mem::forget(h);
    }

    // the network, in each pack's frame and (the market) in longitude and latitude
    let game_net = match packed {
        Some(n) => {
            println!("cities solved: {}", zones.join(", "));
            for (name, entries, hash) in n.inputs.iter().filter(|i| i.1 > 0) {
                println!("input {name:<12} {entries:>8} entries, hash {hash:016x}");
            }
            let none: Vec<&str> = n.inputs.iter().filter(|i| i.1 == 0).map(|i| i.0.as_str()).collect();
            println!("Not in this save: {}", none.join(", "));
            println!("Not used: {}", n.unused.join(", "));
            println!("network hash {:016x}", hash_words(n.inputs.iter().map(|i| i.2)));
            n
        }
        None => {
            let net = get("--net").unwrap_or("nyc".into());
            let (real, _) = RealNet::load(&format!("{root}/data/work/realnet/{net}_real_track.json"));
            let home = Frame::equirect(origin(&net).0, origin(&net).1);
            let ll = real.st_xy.chunks(2).flat_map(|p| { let (lon, lat) = home.to_lonlat(p[0] as f64, p[1] as f64); [lon, lat] }).collect();
            let (hop_km, lines) = (real.hop_km(), (0..real.line_n.len()).map(|l| l.to_string()).collect());
            GameNet { lines, ll, line_n: real.line_n, stops: real.stops, times: real.times, tph: real.tph, cars: real.cars, hop_km, ..Default::default() }
        }
    };
    let GameNet { ref ll, ref bus_ll, ref line_n, ref stops, ref times, ref tph, ref cars, ref hop_km, .. } = game_net;
    let kinds = &game_net.extra.kind;
    let ferry: Vec<u8> = if kinds.contains(&(LineKind::Ferry as u8)) {
        kinds.iter().map(|&k| (k == LineKind::Ferry as u8) as u8).collect()
    } else { vec![] };
    println!("network: {} stations, {} lines, {} stops, {} bus stretch points", ll.len() / 2, line_n.len(), stops.len(), bus_ll.len() / 2);
    st.mark("network read");
    for (id, a, e) in pops.iter_mut() {
        let f = Frame::equirect(origin(id).0, origin(id).1);
        let xy: Vec<f32> = ll.chunks(2).flat_map(|p| { let (x, y) = f.from_lonlat(p[0], p[1]); [x as f32, y as f32] }).collect();
        let net_in = || game_net.net_in(bus_ll.chunks(2).flat_map(|p| { let (x, y) = f.from_lonlat(p[0], p[1]); [x, y] }).collect());
        // T-921: `--set name=value,..` on the commutes' parameters (commute_chunk_day=0 is today's chunking)
        if let Some(s) = set_arg.as_deref() {
            for kv in s.split(',').filter(|x| !x.is_empty()) {
                let (k, v) = kv.split_once('=').expect("--set name=value");
                a.params_mut().set_extra(k, v.parse().unwrap()).unwrap();
            }
        }
        a.set_network(&xy, line_n, stops, times, tph, cars, net_in()).unwrap();
        a.set_ferry(&ferry).unwrap();
        let fares = game_net.fares_for(id);
        fares.set_on(a, hop_km).unwrap();
        st.mark(&format!("{id}: commutes set_network"));
        if let Some(e) = e {
            e.set_network(&xy, line_n, stops, times, tph, cars, net_in()).unwrap();
            e.set_ferry(&ferry).unwrap();
            fares.set_on(e, hop_km).unwrap();
            st.mark(&format!("{id}: everyday set_network"));
        }
    }
    if let Some(a) = ic.as_mut() {
        a.set_network_ll(ll, line_n, stops, times, tph, cars, game_net.net_in(bus_ll.clone())).unwrap();
        game_net.fares_for("market").set_on(a, hop_km).unwrap();
        st.mark("market: set_network_ll");
    }

    drop(game_net.fares);

    // the periods: a free-flow solve, then the crowding rounds on every population's loads together
    let t_solve = now_ms();
    let mut peak_all = 0usize;
    let stages = args.iter().any(|a| a == "--stages");
    // `--app-order`: as `demand.worker.ts` `step` solves one cluster with no market: round by round over
    // the five periods, the skims released after each period's stage, the crowding priced on the
    // segment loads, boardings and alightings, and the last round's riders held to the trains' room
    let app_order = args.iter().any(|a| a == "--app-order");
    if app_order {
        let blocks = |pops: &Vec<(String, DemandApi, Option<EverydayApi>)>, q: usize| {
            let mut t: Vec<f32> = vec![];
            let mut put = |v: Vec<f32>, b: usize, n: usize| {
                if t.len() < 3 * n { t.resize(3 * n, 0.0); }
                for (k, x) in v.into_iter().enumerate() { t[b * n + k] += x; }
            };
            for (_, a, e) in pops.iter() {
                let n = a.seg(q).len();
                put(a.seg(q), 0, n); put(a.board(q), 1, n); put(a.alight(q), 2, n);
                if let Some(e) = e { put(e.seg(q), 0, n); put(e.board(q), 1, n); put(e.alight(q), 2, n); }
            }
            t
        };
        for round in 0..=rounds {
            for q in 0..PERIODS {
                let total = if round > 0 { Some(blocks(&pops, q)) } else { None };
                for (id, a, e) in pops.iter_mut() {
                    match &total { None => { a.solve(q); } Some(t) => assert!(a.crowd_with_external(q, t)) }
                    if stages { peak_all = peak_all.max(alloc::peak()); st.mark(&format!("  round {round} period {q}: {id} commutes")); }
                    if let Some(e) = e {
                        match &total { None => { e.solve(q); } Some(t) => assert!(e.crowd_with_external(q, t)) }
                        if stages { peak_all = peak_all.max(alloc::peak()); st.mark(&format!("  round {round} period {q}: {id} everyday")); }
                    }
                }
                if round == rounds && round > 0 {
                    let fin = blocks(&pops, q);
                    let n = fin.len() / 3;
                    let mut four = fin.clone();
                    four.extend_from_slice(&fin[n..2 * n]);
                    for (_, a, e) in pops.iter_mut() {
                        assert!(a.cap_with_external(q, &four));
                        if let Some(e) = e { assert!(e.cap_with_external(q, &four)); }
                    }
                }
                peak_all = peak_all.max(alloc::peak());
                release_skims();
                st.mark(&format!("round {round} period {q}: skims released"));
            }
        }
    }
    for q in 0..if app_order { 0 } else { PERIODS } {
        for (id, a, e) in pops.iter_mut() {
            a.solve(q);
            if stages { peak_all = peak_all.max(alloc::peak()); st.mark(&format!("  period {q}: {id} commutes solved")); }
            if let Some(e) = e {
                e.solve(q);
                if stages { peak_all = peak_all.max(alloc::peak()); st.mark(&format!("  period {q}: {id} everyday solved")); }
            }
        }
        if let Some(a) = ic.as_mut() {
            a.solve(q);
        }
        for _ in 0..rounds {
            let mut total: Vec<f32> = vec![];
            let mut put = |v: Vec<f32>| {
                if total.len() < v.len() { total.resize(v.len(), 0.0); }
                for (t, x) in total.iter_mut().zip(v) { *t += x; }
            };
            for (_, a, e) in pops.iter() {
                put(a.seg(q));
                if let Some(e) = e { put(e.seg(q)); }
            }
            if let Some(a) = ic.as_ref() { put(a.seg(q)); }
            for (_, a, e) in pops.iter_mut() {
                assert!(a.crowd_with_external(q, &total));
                if let Some(e) = e { assert!(e.crowd_with_external(q, &total)); }
            }
            if let Some(a) = ic.as_mut() { assert!(a.crowd_with_external(q, &total)); }
            if stages { peak_all = peak_all.max(alloc::peak()); st.mark(&format!("  period {q}: a crowding round")); }
        }
        peak_all = peak_all.max(alloc::peak());
        release_skims();
        st.mark(&format!("period {q}: solve + {rounds} rounds, skims released"));
    }
    println!("\nsolve {:.0} ms; highest heap during the periods {:.1} MB, at rest after {:.1} MB", now_ms() - t_solve, alloc::mb(peak_all.max(alloc::peak())), alloc::mb(alloc::current()));
    let (once, each) = trainworld_sim::demand::kernel::held_bytes();
    println!("graph arrays held (kernel::Shared): {:.1} MB, {:.1} MB as each holder's own copy", alloc::mb(once), alloc::mb(each));
    let mut rail = 0f64;
    for q in 0..PERIODS {
        for (_, a, e) in pops.iter() {
            rail += a.summary(q).get(2).copied().unwrap_or(0.0);
            if let Some(e) = e { rail += e.summary(q).get(2).copied().unwrap_or(0.0); }
        }
    }
    println!("rail trips (summary slot 2, every population and period): {rail:.0}");
    // every population's loads to the bit, so two builds can be told apart where the total rounds alike
    let loads = (0..PERIODS).flat_map(|q| pops.iter().flat_map(move |(_, a, e)| {
        let mut vs = vec![a.seg(q), a.board(q), a.alight(q)];
        if let Some(e) = e { vs.extend([e.seg(q), e.board(q), e.alight(q)]); }
        vs.into_iter().flatten()
    }));
    println!("loads hash {:016x}, rail trips {rail:.4}", hash_words(loads.map(|x| x.to_bits() as u64)));
    // the market's loads too (it reads the inter-city starts that `loads hash` does not see)
    if let Some(a) = ic.as_ref() {
        let loads = (0..PERIODS).flat_map(|q| [a.seg(q), a.board(q), a.alight(q)]).flatten();
        println!("market loads hash {:016x}", hash_words(loads.map(|x| x.to_bits() as u64)));
        // T-4721: the market's own rail trips by kind (`part_summary`), which `rail trips` above leaves out
        let days: Vec<Vec<f64>> = (0..PERIODS).map(|q| a.part_summary(q)).collect();
        let of = |rows: std::ops::Range<usize>, c: usize| days.iter().flat_map(|d| rows.clone().map(move |r| d.get(4 * r + c).copied().unwrap_or(0.0))).sum::<f64>();
        println!("market rail trips: longer {:.4} of {:.1}, commutes {:.4} of {:.1}, outings {:.4} of {:.1}", of(8..9, 1), of(8..9, 0), of(0..1, 1), of(0..1, 0), of(1..8, 1), of(1..8, 0));
    }
    // `--lines FILE`: boardings by line over the five periods, the line's id in the game,commutes and everyday,market
    if let Some(path) = lines_out {
        let mut of = vec![];
        for (l, &k) in line_n.iter().enumerate() {
            of.extend(std::iter::repeat(l).take(2 * k as usize));
        }
        let mut per = vec![[0f64; 2]; line_n.len()];
        let mut add = |v: Vec<f32>, k: usize| {
            for (r, x) in v.iter().enumerate() {
                if let Some(&l) = of.get(r) { per[l][k] += *x as f64; }
            }
        };
        for q in 0..PERIODS {
            for (_, a, e) in pops.iter() {
                add(a.board(q), 0);
                if let Some(e) = e { add(e.board(q), 0); }
            }
            if let Some(a) = ic.as_ref() { add(a.board(q), 1); }
        }
        let s: String = game_net.lines.iter().zip(&per).map(|(l, x)| format!("{l},{:.3},{:.3}\n", x[0], x[1])).collect();
        std::fs::write(path, s).unwrap();
    }
    if !game_net.inputs.is_empty() {
        println!("\nComparing this with another run (both must list the same inputs, else the tool changed: rebase and run both again):");
        println!("  network hash and loads hash both the same: no change");
        println!("  only the loads hash differs: the trip model changed");
        println!("  the network hash differs: demand is given something else, and the input lines that differ name it");
        println!("  inputs under \"Not in this save\" and \"Not used\" are not compared: a change to one needs a test");
    }
    if parts {
        for (id, a, e) in pops.iter() {
            println!("\n{id} commutes:\n{}", a.mem_report());
            if let Some(e) = e { println!("{id} everyday:\n{}", e.mem_report()); }
        }
        if let Some(a) = ic.as_ref() { println!("\nmarket:\n{}", a.mem_report()); }
    }
}
