"""T-7995, T-8004: the tables, worked out from probe.mjs's <folder>/<save>-<run>.json. No game runs.
tables.py <folder> <save> <run> [<run> ...] writes <folder>/<save>-tables.txt. The line lists compare the last two runs."""
import json, sys
from collections import defaultdict

HERE = sys.argv.pop(1)
E = 100.0  # the economy
CUT = {"regular": 200, "highSpeed": 200, "monorail": 200, "tram": 100, "streetTram": 100, "busway": 0}
FLAT = {"port": (20, 20), "tram": (20, 20), "bus": (10, 10), "train": (100, 400)}  # above ground, under
RIDER = {"port": 0.10, "train": 0.10, "tram": 0.05, "bus": 0.02}
save, runs = sys.argv[1], sys.argv[2:]
out = []


def p(*a):
    out.append(" ".join(str(x) for x in a))


def M(v):
    return f"{v / 1e6:,.2f}M"


D = {r: json.load(open(f"{HERE}/{save}-{r}.json", encoding="utf-8")) for r in runs}
for d in D.values():
    d["node"] = {n["id"]: n for n in d["nodes"]}
    d["line"] = {l["id"]: l for l in d["lines"]}


def split_active(shares, zones):
    act = [(z, s) for z, s in shares if not zones.get(z, {}).get("inactive")]
    t = sum(s for _, s in act)
    return [(z, s / t) for z, s in act] if t > 0 else []


def by_use(d):
    """each part of upkeep now and by use, whole and by line"""
    zones = {x["zone"]: x for x in d["nodes"] + d["edges"]}
    up = {c: v["up"] for c, v in d["scales"].items()}
    w = {l["id"]: (l["trainsHours"] if l["status"] == "running" else 0.0) for l in d["lines"]}
    now, trk, stn = defaultdict(float), defaultdict(float), defaultdict(float)  # world prices, by line
    r = dict(track_now=0.0, track_flat=0.0, trains=0.0, st_now=0.0, st_flat=0.0, riders=0.0, unused_track=0.0, unused_st=0.0)
    c_track, c_st = defaultdict(lambda: [0.0, 0.0]), defaultdict(lambda: [0.0, 0.0])
    for e in d["edges"]:
        if e["inactive"]:
            continue
        keep = 1 - CUT[e["kind"]] / (e["rate"] * e["factor"])
        r["track_now"] += e["here"]
        r["track_flat"] += e["here"] * keep
        c_track[e["country"]][0] += e["here"]
        c_track[e["country"]][1] += e["here"] * keep
        t = sum(w.get(l, 0) for l in e["lines"])
        if t <= 0:
            r["unused_track"] += e["here"]
        for l in e["lines"]:
            if t > 0 and w.get(l, 0) > 0:
                now[l] += e["world"] * w[l] / t
                trk[l] += e["world"] * keep * w[l] / t
    at = defaultdict(set)
    for l in d["lines"]:
        if w[l["id"]] > 0:
            for s in [x[0] for x in l["stops"]] + (l["back"] or []):
                if s in d["node"]:
                    at[s].add(l["id"])
    for n in d["nodes"]:
        if n["inactive"]:
            continue
        hi, lo = FLAT[n["kind"]]
        flat = (hi * (1 - n["under"]) + lo * n["under"]) * E * (0.6 if n["one"] and n["kind"] == "train" else 1)
        r["st_now"] += n["here"]
        r["st_flat"] += (flat + n["ups"]) * n["scale"]
        c_st[n["country"]][0] += n["here"]
        c_st[n["country"]][1] += (flat + n["ups"]) * n["scale"]
        t = sum(w[l] for l in at[n["id"]])
        if t <= 0:
            r["unused_st"] += n["here"]
        for l in at[n["id"]]:
            now[l] += n["world"] * w[l] / t
            stn[l] += (flat + n["ups"]) * w[l] / t
    L = {}
    for l in d["lines"]:
        i, f = l["id"], l["upkeepFactor"]
        if l["busUpkeep"]:
            now[i] += l["upkeepWorld"] - now[i]  # its route: not split here
        trains = 0.0
        if l["trainKm"]:
            for z, s in split_active(l["run"], zones):
                c = zones.get(z, {}).get("country", "")
                v = l["trainKm"] * (25 if l["type"] == "tram" else 50) * s * up.get(c, 1)
                trains += v
                c_track[c][1] += v
        riders, moves = 0.0, 0.0
        total_on = sum(x[1] for x in l["stops"])
        for s, on, off in l["stops"]:
            n = d["node"].get(s)
            if not n or n["inactive"] or (l["type"] == "bus" and n["kind"] != "bus"):
                continue
            m = on + (off if off is not None else on)
            v = m * RIDER[n["kind"]] * E * n["scale"]
            moves += m
            riders += v
            c_st[n["country"]][1] += v
        r["trains"] += trains
        r["riders"] += riders
        # the two parts at the country's prices the way the line panel has them (its share at world prices x its factor)
        tw = sum_track(d, i, trk)
        L[i] = dict(now=l["upkeep"], again=now[i] * f, trk_flat=tw * f, stn_flat=stn[i] * f, trains=trains, riders=riders,
                    on=total_on, off=sum((x[2] or 0) for x in l["stops"]), moves=moves)
        L[i]["bus"] = l["upkeepWorld"] * f if l["busUpkeep"] else 0.0
    r["by"], r["c_track"], r["c_st"] = L, c_track, c_st
    r["track_new"] = r["track_flat"] + r["trains"]
    r["st_new"] = r["st_flat"] + r["riders"]
    return r


def sum_track(d, i, trk):
    return trk[i]


U = {r: by_use(d) for r, d in D.items()}

p("== checks")
for r, d in D.items():
    n, u = d["network"], U[r]
    lf, lr = sum(l["fares"] for l in d["lines"]), sum(l["running"] for l in d["lines"])
    p(r, "| fares - running - upkeep - profit:", round(lf - lr - n["upkeep"] - n["profit"], 2), "| upkeep parts over total - 1:", n["upkeepOff"],
      "| edges, nodes re-added:", round(u["track_now"] - n["upEdges"], 2), round(u["st_now"] - n["upNodes"], 2))
    worst = max(((abs(v["again"] - v["now"]), d["line"][i]["name"], v["again"], v["now"]) for i, v in u["by"].items() if not v["bus"]), default=None)
    p("   lines' upkeep shares made again: worst", worst, "| sum", M(sum(v["again"] for v in u["by"].values())), "of", M(sum(v["now"] for v in u["by"].values())), "| used by no line: track", M(u["unused_track"]), "stations", M(u["unused_st"]))
    bad = [(l["name"], l["riders"], u["by"][l["id"]]["on"], u["by"][l["id"]]["off"]) for l in d["lines"] if l["riders"] > 0 and (abs(u["by"][l["id"]]["on"] / l["riders"] - 1) > 0.002 or abs(u["by"][l["id"]]["off"] / l["riders"] - 1) > 0.002)]
    p("   lines whose riders on or off at stops differ from the line's riders:", len(bad), bad[:3])
    km = [(l["trainKm"] / (l["trainsHours"] * l["lapKm"]), l["name"]) for l in d["lines"] if l["trainKm"] and l["trainsHours"] and l["lapKm"]]
    p("   train-km over trains a day x round trip km: from", min(km), "to", max(km))
    p("   notes:", d["nNotes"] if "nNotes" in d else len(d["notes"]), d["notes"][:3], "| inactive:", d["inactive"])

p("\n== network")
rows = [("rides", lambda n: f"{n['rides']:,.0f}"), ("boardings", lambda n: f"{n['boardings']:,.0f}"), ("of them on longer trips", lambda n: f"{n.get('longer', 0):,.0f}")] + [(k, (lambda k: lambda n: M(n[k]))(k)) for k in ("fares", "running", "upkeep", "profit")]
p("|", " | ".join(["", *runs]), "|")
for k, f in rows:
    p("|", " | ".join([k, *(f(D[r]["network"]) for r in runs)]), "|")
p("cash US$M", {r: round(D[r]["network"]["cash"], 1) for r in runs}, "mode", D[runs[0]]["network"]["mode"])
for r in runs:
    short = [(x["f"], round(x["needed"] - x["owned"], 1), round((x["needed"] - x["owned"]) * x["price"], 1)) for x in D[r]["pools"] if x["needed"] > x["owned"]]
    p(r, "short (vehicles, US$M):", short, "| stock:", [(x["f"], x["owned"], x["needed"]) for x in D[r]["pools"]])


def losses(d, by, run=1.0, trk=False, stn=False):
    n = 0
    names = []
    for l in d["lines"]:
        if l["status"] != "running":
            continue
        if line_profit(l, by[l["id"]], run, trk, stn) < 0:
            n += 1
            names.append(l["name"])
    return n, names


def line_upkeep(l, v, trk, stn):
    if v["bus"]:
        return v["now"] + (v["riders"] if stn else 0)
    x = v["now"]
    if trk:
        x += v["trk_flat"] - v["trk_old"] + v["trains"]
    if stn:
        x += v["stn_flat"] - v["stn_old"] + v["riders"]
    return x


def line_profit(l, v, run=1.0, trk=False, stn=False):
    return l["fares"] - run * l["running"] - line_upkeep(l, v, trk, stn)


# each line's track and station part today
for r, d in D.items():
    w = {l["id"]: (l["trainsHours"] if l["status"] == "running" else 0.0) for l in d["lines"]}
    old = defaultdict(float)
    for e in d["edges"]:
        t = sum(w.get(x, 0) for x in e["lines"])
        if e["inactive"] or t <= 0:
            continue
        for x in e["lines"]:
            if w.get(x, 0) > 0:
                old[x] += e["world"] * w[x] / t
    for l in d["lines"]:
        v = U[r]["by"][l["id"]]
        v["trk_old"] = old[l["id"]] * l["upkeepFactor"]
        v["stn_old"] = v["again"] - v["trk_old"] - 0.0 if not v["bus"] else 0.0

p("\n== profit with each change")
cases = [("as it is", 1, 0, 0), ("station upkeep by riders", 1, 0, 1), ("track upkeep by trains", 1, 1, 0), ("both", 1, 1, 1), ("running +10%", 1.1, 0, 0), ("running +20%", 1.2, 0, 0),
         ("running x1.5", 1.5, 0, 0), ("running x2", 2, 0, 0), ("both, running +10%", 1.1, 1, 1), ("both, running +20%", 1.2, 1, 1)]
p("|", " | ".join(["", *(f"{r} profit | {r} loss lines" for r in runs)]), "|")
for name, rn, t, s in cases:
    cells = []
    for r in runs:
        n, u = D[r]["network"], U[r]
        v = n["fares"] - rn * n["running"] - n["upkeep"] - (u["track_new"] - u["track_now"] if t else 0) - (u["st_new"] - u["st_now"] if s else 0)
        k = losses(D[r], u["by"], rn, t, s)[0]
        cells.append(f"{M(v)} | {k}")
    p("|", " | ".join([name, *cells]), "|")

p("\n== upkeep a day, now and by use")
for r in runs:
    u = U[r]
    p(r, "track", M(u["track_now"]), "->", M(u["track_new"]), f"(flat {M(u['track_flat'])}, trains {M(u['trains'])})", "| stations", M(u["st_now"]), "->", M(u["st_new"]), f"(flat {M(u['st_flat'])}, riders {M(u['riders'])})")
last = runs[-1]
for r in runs[1:]:
    p(r, "by country: country | track now | track new | stations now | stations new")
    cs = sorted(set(U[r]["c_track"]) | set(U[r]["c_st"]), key=lambda c: -(U[r]["c_track"][c][0] + U[r]["c_st"][c][0]))
    for c in cs:
        a, b = U[r]["c_track"][c], U[r]["c_st"][c]
        p("  |", c or "none", "|", M(a[0]), "|", M(a[1]), "|", M(b[0]), "|", M(b[1]), "|")


def show(l):
    au = "exact" if l["daily"] else "headway" if l["auto"] else "count"
    return f"{l['name']} ({l['type']}, {l['country']}, {l['cars']} cars, {l['trainsDay']:.0f} trains/day, {au})"


if len(runs) > 1:
    a, b = runs[-2], runs[-1]
    A, B = D[a]["line"], D[b]["line"]
    pr = lambda r, i: line_profit(D[r]["line"][i], U[r]["by"][i])
    ids = [i for i in A if i in B]
    p(f"\n== lines, {a} to {b}: name | riders | fares | running | upkeep | profit | trains/day | round trip min | trains needed")

    def two(i):
        x, y = A[i], B[i]
        return (f"  | {show(y)} | {x['riders']:,.0f} -> {y['riders']:,.0f} ({100 * (y['riders'] / x['riders'] - 1) if x['riders'] else 0:+.1f}%) | {M(x['fares'])} -> {M(y['fares'])} | {M(x['running'])} -> {M(y['running'])} | {M(x['upkeep'])} -> {M(y['upkeep'])}"
                f" | {M(pr(a, i))} -> {M(pr(b, i))} ({M(pr(b, i) - pr(a, i))}) | {x['trainsDay']:.0f} -> {y['trainsDay']:.0f} | {x['roundTripS'] / 60:.1f} -> {y['roundTripS'] / 60:.1f} | {x['trains']} -> {y['trains']} |")

    for t, key in (("profit falls most", lambda i: pr(b, i) - pr(a, i)), ("profit rises most", lambda i: pr(a, i) - pr(b, i)), ("riders fall most", lambda i: B[i]["riders"] - A[i]["riders"]), ("riders rise most", lambda i: A[i]["riders"] - B[i]["riders"])):
        p(t)
        for i in sorted(ids, key=key)[:10]:
            p(two(i))
    p("by type: type | lines | riders | fares | running | upkeep | profit | trains/day | mean change of round trip")
    for t in sorted({l["type"] for l in B.values()}):
        s = [i for i in ids if B[i]["type"] == t]
        f = lambda k: f"{sum(A[i][k] for i in s) / 1e6:,.3f}M -> {sum(B[i][k] for i in s) / 1e6:,.3f}M"
        g = sum(B[i]["roundTripS"] for i in s) / max(1, sum(A[i]["roundTripS"] for i in s)) - 1
        p("  |", t, "|", len(s), "|", f("riders"), "|", f("fares"), "|", f("running"), "|", f("upkeep"), "|", M(sum(pr(a, i) for i in s)), "->", M(sum(pr(b, i) for i in s)), "|", f"{sum(A[i]['trainsDay'] for i in s):.0f} -> {sum(B[i]['trainsDay'] for i in s):.0f}", "|", f"{100 * g:+.1f}% |")
    p("how trains are set:", {k: sum(1 for l in B.values() if ("exact" if l["daily"] else "headway" if l["auto"] else "count") == k) for k in ("headway", "count", "exact")})
    held = lambda l: max([int(x + 0.01) for x in l["heldWaits"]] or [0])
    p("lines with trains held:", {r: sum(1 for l in D[r]["lines"] if held(l) > 0) for r in runs}, "| most trains held on a line, added up:", {r: sum(held(l) for l in D[r]["lines"]) for r in runs})
    newly = [i for i in ids if held(B[i]) > 0 and held(A[i]) == 0]
    p("newly held:", len(newly), [(show(B[i]), held(B[i])) for i in newly])
    p("held no longer:", [(show(B[i]), held(A[i])) for i in ids if held(B[i]) == 0 and held(A[i]) > 0])
    p("held more:", [(show(B[i]), held(A[i]), held(B[i])) for i in ids if held(B[i]) > held(A[i]) > 0])
    p("trains a day changed on headway lines:", [(B[i]["name"], round(A[i]["trainsDay"]), round(B[i]["trainsDay"])) for i in ids if B[i]["auto"] and abs(A[i]["trainsDay"] - B[i]["trainsDay"]) > 0.5][:12])

p("\n== status")
for r in runs:
    p(r, {s: sum(1 for l in D[r]["lines"] if l["status"] == s) for s in sorted({l["status"] for l in D[r]["lines"]})})
base = D[runs[0]]["line"]
for r in runs[1:]:
    p(r, "changed status:", [(l["name"], base[i]["status"], l["status"], l.get("issue")) for i, l in D[r]["line"].items() if i in base and l["status"] != base[i]["status"]])
p("not running:", [(l["name"], l["status"], l.get("issue")) for l in D[runs[-1]]["lines"] if l["status"] != "running"])
for r in runs:
    k, names = losses(D[r], U[r]["by"])
    p(r, "make a loss:", k, names)
    n = D[r]["network"]
    p("   rider part of station upkeep, share of fares:", f"{100 * U[r]['riders'] / n['fares']:.1f}%", "| both parts by use:", f"{100 * (U[r]['riders'] + U[r]['trains']) / n['fares']:.1f}%", "| all upkeep by use:", f"{100 * (U[r]['track_new'] + U[r]['st_new']) / n['fares']:.1f}%, now {100 * n['upkeep'] / n['fares']:.1f}%")
    if r != runs[0]:
        q = runs[runs.index(r) - 1]
        f = lambda z: {i for i, l in D[z]["line"].items() if l["status"] == "running" and line_profit(l, U[z]["by"][i]) < 0}
        for t, s in (("into loss since " + q, f(r) - f(q)), ("out of loss since " + q, f(q) - f(r))):
            p("  ", t, [(show(D[r]["line"][i]), M(line_profit(D[q]["line"][i], U[q]["by"][i])), M(line_profit(D[r]["line"][i], U[r]["by"][i]))) for i in s])

p("\n== upkeep by use on the day of the change, by line")
for r in runs[1:]:
    d, u = D[r], U[r]
    ch = {l["id"]: line_upkeep(l, u["by"][l["id"]], 1, 1) - l["upkeep"] for l in d["lines"] if l["status"] == "running"}
    p(r, "pay most more:")
    for title, order in (("", sorted(ch, key=lambda i: -ch[i])[:10]), (r + " save most:", sorted(ch, key=lambda i: ch[i])[:10])):
        if title:
            p(title)
        for i in order:
            l, v = d["line"][i], u["by"][i]
            p(f"  | {show(l)} | {l['riders']:,.0f} riders | upkeep {M(l['upkeep'])} -> {M(l['upkeep'] + ch[i])} ({'+' if ch[i] > 0 else ''}{M(ch[i])}) | track {M(v['trk_old'])} -> {M(v['trk_flat'] + v['trains'])} | stations {M(v['stn_old'])} -> {M(v['stn_flat'] + v['riders'])} |")
    n0, n1 = set(losses(d, u["by"])[1]), set(losses(d, u["by"], 1, 1, 1)[1])
    p(r, "from profit to loss:", sorted(n1 - n0), "| from loss to profit:", sorted(n0 - n1))
    for t, s, nm in ((1, 0, "track alone"), (0, 1, "stations alone")):
        n1 = set(losses(d, u["by"], 1, t, s)[1])
        p(r, nm, "| from profit to loss:", sorted(n1 - n0), "| from loss to profit:", sorted(n0 - n1))

open(f"{HERE}/{save}-tables.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
print(f"wrote {save}-tables.txt, {len(out)} lines")
