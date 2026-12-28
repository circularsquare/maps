"""T-8004: the tables and the turned settings, worked out from probe.mjs's <folder>/<save>-<run>.json. No game runs.
tables.py <folder> <save> [<save> ...] writes <folder>/<save>-tables.txt for each and <folder>/settings.txt over them all.
Runs: A today's rules on the old trips, B today's on the new, C the next rules, D and E C with close-stop lines switched."""
import json, os, sys
from collections import defaultdict

HERE, SAVES = sys.argv[1], sys.argv[2:]
SMALL = {"d5j8wq9b-r1", "kc6i23y5-r1"}
# name, the $10 a rider, the $50 a train-km, the track cut over C's, running costs: each one step past the one before
LADDER = [("C as it is", 10, 50, 1, 1), ("rider $7.50", 7.5, 50, 1, 1), ("rider $5", 5, 50, 1, 1), ("rider $5, train $40", 5, 40, 1, 1),
          ("rider $5, train $30", 5, 30, 1, 1), ("and track cut x1.25", 5, 30, 1.25, 1), ("and track cut x1.5", 5, 30, 1.5, 1)]


def M(v):
    return f"{v / 1e6:,.2f}M"


def load(save):
    runs = {r: json.load(open(f"{HERE}/{save}-{r}.json", encoding="utf-8")) for r in "ABCDE" if os.path.exists(f"{HERE}/{save}-{r}.json")}
    for d in runs.values():
        d["line"] = {l["id"]: l for l in d["lines"]}
        d["edge"] = {e["id"]: e for e in d["edges"]}
        d["node"] = {n["id"]: n for n in d["nodes"]}
    return runs


def parts(d):
    n = d["network"]
    return {"rides": n["rides"], "trips": n["trips"], "boardings": n["boardings"], "longer": n.get("longer", 0), "fares": n["fares"], "running": n["running"],
            "track": sum(e["here"] for e in d["edges"]), "trains": n.get("upTrains", 0), "stations": sum(x["here"] for x in d["nodes"]),
            "riders": n.get("upRiders", 0), "bus": n["upBus"], "profit": n["profit"]}


def profit(l):
    return l["fares"] - l["running"] - l["upkeep"] - l.get("wear", 0) - l.get("use", 0)


def running(d):
    return {i: l for i, l in d["line"].items() if l["status"] == "running"}


def steps(B, C):
    """C's riders, fares and running costs with B's upkeep, then C's upkeep a part at a time"""
    scaled = lambda kind: sum(x["world"] * C[kind][i]["scale"] for i, x in B[kind[:4]].items() if i in C[kind] and not C[kind][i]["inactive"])
    missing = sum(i not in C["edge"] for i in B["edge"]) + sum(i not in C["node"] for i in B["node"])
    bus = sum(l["busUpkeep"] * C["line"][i]["upkeepFactor"] for i, l in B["line"].items() if i in C["line"])
    edges = sum(x["world"] * C["edge"][i]["scale"] for i, x in B["edge"].items() if i in C["edge"] and not C["edge"][i]["inactive"])
    nodes = sum(x["world"] * C["node"][i]["scale"] for i, x in B["node"].items() if i in C["node"] and not C["node"][i]["inactive"])
    c = parts(C)
    head = c["fares"] - c["running"]
    s1 = head - B["network"]["upkeep"]
    s2 = head - edges - nodes - bus
    s3 = s2 - (c["stations"] - nodes) - c["riders"]
    s4 = s3 - (c["track"] - edges) - c["trains"]
    return [("1 new train, tram and boat numbers", s1), ("2 and upkeep by country", s2), ("3 and stations by riders", s3), ("4 and track by trains", s4)], missing


def cut_saving(C, times):
    """what a track cut `times` C's takes off: the network's, and by line as the flat share splits it (by trains)"""
    w = {i: l["trainsHours"] for i, l in running(C).items()}
    total, by = 0.0, defaultdict(float)
    for e in C["edges"]:
        if not e["cut"]:
            continue
        v = e["here"] * e["cut"] * (times - 1) / (e["rate"] * e["factor"] - e["cut"])
        total += v
        t = sum(w.get(i, 0) for i in e["lines"])
        for i in e["lines"]:
            if t > 0 and i in w:
                by[i] += v * w[i] / t
    return total, by


def turned(C, rider, train, cut, run):
    """C's profit at a setting, the network's and each running line's. Riders pay fares, so no rider moves."""
    total, by = cut_saving(C, cut)
    easier = lambda l: (1 - rider / 10) * l["useTrain"] + (0 if l["type"] == "tram" else (1 - train / 50) * l["wear"]) - (run - 1) * l["running"]
    net = C["network"]["profit"] + total + sum(easier(l) for l in C["lines"])
    return net, {i: profit(l) + easier(l) + by[i] for i, l in running(C).items()}


def lost_over(runs, share, after):
    """lines that lost over that share of their riders to the new trips, A to B, and still run in the later run"""
    A, B = runs["A"], runs["B"]
    return [i for i, l in running(A).items() if i in B["line"] and i in after and B["line"][i]["riders"] < (1 - share) * l["riders"]]


def judge(runs, setting):
    A, C = runs["A"], runs["C"]
    net, by = turned(C, *setting[1:])
    lost = lost_over(runs, 0.01, by)
    held = [i for i in lost if by[i] >= profit(A["line"][i])]
    was = A["network"]["profit"]
    why = []
    # with fewer than five such lines the save says nothing on this
    if len(lost) >= 5 and len(held) * 2 < len(lost):
        why.append("under half of the lines that lost riders earn as much")
    if net < 0.75 * was:
        why.append("profit down more than a quarter")
    if net < 0:
        why.append("a loss")
    return net, was, len(held), len(lost), why


def short(d):
    return [(p["f"], round(p["needed"] - p["owned"]), round((p["needed"] - p["owned"]) * p["price"], 1)) for p in d["pools"] if p["needed"] > p["owned"]]


def show(l):
    return f"{l['name']} ({l['type']}, {l['country']}, {l['trainsDay']:.0f} trains/day)"


def save_tables(save, runs):
    out = []
    p = lambda *a: out.append(" ".join(str(x) for x in a))
    row = lambda *a: p("|", " | ".join(str(x) for x in a), "|")

    p(f"== {save}. Domestic long trips are about a sixth lower in this code than they will be in 0.6: read the counts against run A twice.\n")
    p("== checks")
    for r, d in runs.items():
        n = d["network"]
        lines = sum(l["fares"] - l["running"] for l in d["lines"])
        p(r, "next", d["next"], "| fares - running - all upkeep - profit:", round(lines - n["upkeep"] - n.get("upRiders", 0) - n.get("upTrains", 0) - n["profit"], 2),
          "| flat upkeep parts over total - 1:", n["upkeepOff"], "| riders at stations - riders' part:", round(sum(x.get("use", 0) for x in d["nodes"]) - n.get("upRiders", 0), 2),
          "| notes:", len(d["notes"]), d["notes"][:3], "| inactive:", d["inactive"])

    names = [("rides", "rides"), ("trips", "trips"), ("boardings", "boardings"), ("on longer trips", "longer"), ("fares", "fares"), ("running", "running"),
             ("upkeep: track flat", "track"), ("upkeep: track by trains", "trains"), ("upkeep: stations flat", "stations"), ("upkeep: stations by riders", "riders"),
             ("upkeep: bus routes", "bus"), ("profit", "profit")]
    P = {r: parts(d) for r, d in runs.items()}
    p("\n== network, a weekday")
    row("", *P)
    for label, k in names:
        row(label, *(f"{v[k]:,.0f}" if k in ("rides", "trips", "boardings", "longer") else M(v[k]) for v in P.values()))
    row("rail share of trips", *(f"{100 * v['rides'] / v['trips']:.2f}%" for v in P.values()))
    row("lines at a loss", *(sum(profit(l) < 0 for l in running(d).values()) for d in runs.values()))

    if "C" not in runs:
        return out
    A, B, C = runs["A"], runs["B"], runs["C"]
    got, missing = steps(B, C)
    p("\n== C against B, a cause at a time (pieces of B not in C:", missing, ")")
    row("step", "profit", "change")
    last = B["network"]["profit"]
    row("B", M(last), "")
    for label, v in got:
        row(label, M(v), M(v - last))
        last = v
    p("step 4 minus C's profit:", M(got[-1][1] - C["network"]["profit"]))
    moved = [i for i, l in C["line"].items() if i in B["line"] and abs(l["riders"] - B["line"][i]["riders"]) > 0.001 * max(1, B["line"][i]["riders"])]
    p("lines whose riders differ B to C by over 0.1%:", len(moved), "by type:", {t: sum(C["line"][i]["type"] == t for i in moved) for t in {C["line"][i]["type"] for i in moved}})

    lost, big = lost_over(runs, 0.01, running(C)), lost_over(runs, 0.05, running(C))
    hope = lambda s: f"{sum(profit(C['line'][i]) >= profit(A['line'][i]) for i in s)} of {len(s)}"
    p("\n== her hope: lines that lost over 1% of their riders A to B and earn at least as much in C as in A:", hope(lost), "| of those that lost over 5%:", hope(big))

    ids = [i for i in A["line"] if i in C["line"]]
    for label, key in (("profit falls most, A to C", lambda i: profit(C["line"][i]) - profit(A["line"][i])), ("profit rises most, A to C", lambda i: profit(A["line"][i]) - profit(C["line"][i]))):
        p("\n== " + label)
        row("line", "riders A to C", "on longer trips", "profit", "upkeep")
        for i in sorted(ids, key=key)[:10]:
            a, c = A["line"][i], C["line"][i]
            row(show(c), f"{a['riders']:,.0f} to {c['riders']:,.0f}", f"{a['longer']:,.0f} to {c['longer']:,.0f}", f"{M(profit(a))} to {M(profit(c))}",
                f"{M(a['upkeep'])} to {M(c['upkeep'] + c['wear'] + c['use'])}")

    # a save with no run E has no High speed line close enough to switch: its D stands there
    end = "E" if "E" in runs else "D" if "D" in runs else None
    p("\n== the five most profitable lines of A")
    row("line", "run", "riders", "fares", "running", "upkeep: stations by riders", "upkeep: track by trains", "upkeep: the rest", "profit")
    for i in sorted(running(A), key=lambda i: -profit(A["line"][i]))[:5]:
        for r in ["A", "C"] + ([end] if end else []):
            l = runs[r]["line"].get(i)
            if l:
                row(show(l), r, f"{l['riders']:,.0f}", M(l["fares"]), M(l["running"]), M(l.get("use", 0)), M(l.get("wear", 0)), M(l["upkeep"]), M(profit(l)))

    p("\n== line profit by country (a line across borders under all of its countries)")
    by = defaultdict(lambda: defaultdict(float))
    for r in "ABC":
        for l in runs[r]["lines"]:
            by[l["country"] or "none"][r] += profit(l)
    row("country", "A", "B", "C")
    for c, v in sorted(by.items(), key=lambda x: -abs(x[1]["A"])):
        row(c, M(v["A"]), M(v["B"]), M(v["C"]))

    p("\n== the first day of 0.6 (A to C)")
    for r in "ABC":
        p(r, "cars short (pool, cars, US$M):", short(runs[r]), "| cash US$M:", round(runs[r]["network"]["cash"], 1), "| mode:", runs[r]["network"]["mode"])
    held = lambda d, i: max([int(x + 0.01) for x in d["line"][i]["heldWaits"]] or [0])
    p("trains newly held at stations:", [(C["line"][i]["name"], held(C, i)) for i in ids if held(C, i) > 0 and held(A, i) == 0])
    p("lines set by a headway:", sum(bool(l["auto"]) and not l["daily"] for l in C["lines"]), "| by hand:", sum(not l["auto"] or bool(l["daily"]) for l in C["lines"]))
    both = [i for i in ids if i in running(A) and i in running(C)]
    p("from profit to loss:", [C["line"][i]["name"] for i in both if profit(A["line"][i]) >= 0 > profit(C["line"][i])])
    p("from loss to profit:", [C["line"][i]["name"] for i in both if profit(A["line"][i]) < 0 <= profit(C["line"][i])])
    p("stop running:", [(C["line"][i]["name"], C["line"][i]["status"], C["line"][i].get("issue")) for i in ids if i in running(A) and i not in running(C)])

    for r, base in (("D", "C"), ("E", "D")):
        if r not in runs:
            continue
        a, b = runs[base], runs[r]
        sw = [i for i, l in b["line"].items() if i in a["line"] and l["type"] != a["line"][i]["type"]]
        p(f"\n== {r} against {base}: lines switched {len(sw)}")
        for was in sorted({a["line"][i]["type"] for i in sw}):
            s = [i for i in sw if a["line"][i]["type"] == was]
            tot = lambda d, f: sum(f(d["line"][i]) for i in s)
            p(f"  from {was}: {len(s)} lines | riders {tot(a, lambda l: l['riders']):,.0f} to {tot(b, lambda l: l['riders']):,.0f} | running {M(tot(a, lambda l: l['running']))} to {M(tot(b, lambda l: l['running']))} | profit {M(tot(a, profit))} to {M(tot(b, profit))}")
        p("  cars short:", short(b))
    return out


DATA = {s: load(s) for s in SAVES}
for save, runs in DATA.items():
    out = save_tables(save, runs)
    open(f"{HERE}/{save}-tables.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
    print(f"wrote {save}-tables.txt, {len(out)} lines")

judged = {s: r for s, r in DATA.items() if all(k in r for k in "ABC")}
out, chosen = ["Domestic long trips are about a sixth lower in this code than they will be in 0.6: read the counts against run A twice.", "== settings: profit against A (of the lines that lost over 1% of riders, those that earn as much)","| setting | " + " | ".join(judged) + " | too hard |"], None
for setting in LADDER:
    cells, hard = [], []
    for s, runs in judged.items():
        net, was, held, lost, why = judge(runs, setting)
        cells.append(f"{100 * (net / was - 1):+.1f}% ({held}/{lost})")
        hard += [f"{s}: {w}" for w in why]
    out.append(f"| {setting[0]} | " + " | ".join(cells) + f" | {'; '.join(hard) or 'no'} |")
    if not hard and chosen is None:
        chosen = setting
out.append(f"first setting not too hard: {chosen[0] if chosen else 'none'}")
for s, runs in judged.items():
    if s in SMALL:
        price, cash = sum(x[2] for x in short(runs["C"])), runs["C"]["network"]["cash"]
        out.append(f"{s}: cars short cost US${price}M, cash US${cash:,.1f}M" + (" (CAN'T PAY)" if price > max(0, cash) else ""))
# running costs go up only where every save earns more in C than in A at the setting found, while the lines above still hold
if chosen:
    above = {s: judge(r, chosen) for s, r in judged.items()}
    if all(v[0] > v[1] for v in above.values()):
        for up in (1.1, 1.2):
            got = {s: judge(r, (*chosen[:4], up)) for s, r in judged.items()}
            out.append(f"running x{up}: " + "; ".join(f"{s} {100 * (v[0] / v[1] - 1):+.1f}% ({v[2]}/{v[3]}) {', '.join(v[4])}" for s, v in got.items()))
    else:
        out.append("running costs stay: not every save earns more than in A at this setting: " + ", ".join(s for s, v in above.items() if v[0] <= v[1]))
open(f"{HERE}/settings.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
