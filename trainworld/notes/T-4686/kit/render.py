"""T-4686: today against one or more replans for one country: zones grey when unchanged, coloured when they change, white no zone.
usage: render.py <spec.json>   spec: {"iso", "out", "title", "plans": [[label, plan.json], ...], "views": [[name, [w,s,e,n]], ...],
"label_all": false}; a view may carry a third item, its own label_all"""
import json, os, sys, math
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "T-3688", "kit"))
import plan_edit as pe  # noqa
import matplotlib  # noqa
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa
import shapely  # noqa
import shapely.ops  # noqa
import world_plan as wp  # noqa

PAL = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#46c0c0", "#f032e6", "#9acd32", "#d4a017", "#008080",
       "#c58bd9", "#9a6324", "#800000", "#6b8e23", "#1e90ff", "#ff7f50", "#2e8b57", "#b8860b", "#ff69b4", "#556b2f"]
spec = json.load(open(sys.argv[1], encoding="utf-8"))
iso = spec["iso"]
by = pe.load_units(iso)
ll = {k: wp.to_ll(u.geom) for k, u in by.items()}
plans = []
for label, path in spec["plans"]:
    doc = json.load(open(path, encoding="utf-8"))
    rows = {r["id"]: r for r in doc["metros"] if (r.get("units") or {}).get(iso)}
    plans.append((label, rows))
sets = [{frozenset(u for u in r["units"][iso] if u in by): k for k, r in rows.items()} for _, rows in plans]
last = set(sets[-1])
zones = []  # per plan: [(id, name, units, geom ll, changed)]
for n, (label, rows) in enumerate(plans):
    zs = []
    for k, r in rows.items():
        us = frozenset(u for u in r["units"][iso] if u in by)
        if not us:
            continue
        changed = (us not in last) if n == 0 else (us not in sets[0])
        g = shapely.union_all([ll[u] for u in us])
        zs.append((k, r["name"], us, g, changed, r.get("kind")))
    zones.append(zs)
# colours by name across panels, greedy so touching coloured zones differ
names = sorted({z[1] for zs in zones for z in zs if z[4]})
adj = {nm: set() for nm in names}
for zs in zones:
    col = [z for z in zs if z[4]]
    t = shapely.STRtree([z[3] for z in col])
    for a, z in enumerate(col):
        for b in t.query(z[3].buffer(0.02)):
            if int(b) != a:
                adj[z[1]].add(col[int(b)][1])
colour = {}
for nm in sorted(names, key=lambda x: -len(adj[x])):
    used = {colour.get(o) for o in adj[nm]}
    colour[nm] = next((c for c in PAL if c not in used), PAL[hash(nm) % len(PAL)])
held = [set().union(*[z[2] for z in zs]) if zs else set() for zs in zones]
views = spec["views"]
W = spec.get("panel_w", 6.0)
fig, axes = plt.subplots(len(views), len(plans), figsize=(W * len(plans), W * spec.get("aspect", 1.0) * len(views)), squeeze=False)
for vi, (vname, (w, s, e, nn), *vopt) in enumerate(views):
    label_all = vopt[0] if vopt else spec.get("label_all")
    box = shapely.box(w, s, e, nn)
    asp = 1 / max(0.2, math.cos(math.radians((s + nn) / 2)))
    for pi, (label, rows) in enumerate(plans):
        ax = axes[vi][pi]
        ax.set_facecolor("#e4edf4")
        for u, g in ll.items():
            if not g.intersects(box):
                continue
            for part in getattr(g, "geoms", [g]):
                if part.geom_type != "Polygon":
                    continue
                x, y = part.exterior.xy
                ax.fill(x, y, color="white" if u not in held[pi] else "#d0d0d0", ec="#b5b5b5", lw=0.25, zorder=1)
        for k, nm, us, g, changed, kind in zones[pi]:
            if not changed or not g.intersects(box):
                continue
            for part in getattr(g, "geoms", [g]):
                if part.geom_type != "Polygon":
                    continue
                x, y = part.exterior.xy
                ax.fill(x, y, color=colour[nm], alpha=0.85, ec="#222", lw=0.9, zorder=2)
            for u in us:  # unit lines inside the zone, faint
                for part in getattr(ll[u], "geoms", [ll[u]]):
                    if part.geom_type == "Polygon":
                        x, y = part.exterior.xy
                        ax.plot(x, y, color="white", lw=0.2, alpha=0.6, zorder=3)
        for k, nm, us, g, changed, kind in zones[pi]:
            if not (changed or label_all) or not g.intersects(box) or vi == 0 and spec.get("no_country_labels"):
                continue
            lp = g.intersection(box)
            polys = [q for q in getattr(lp, "geoms", [lp]) if q.geom_type == "Polygon"]
            if not polys:
                continue
            pt = shapely.ops.polylabel(max(polys, key=lambda q: q.area), 0.005)
            ax.text(pt.x, pt.y, f"{spec.get('names', {}).get(k, nm)} ({len(us)})", ha="center", va="center", fontsize=6.5 if changed else 5.5,
                    color="#000" if changed else "#555", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        ax.set_xlim(w, e)
        ax.set_ylim(s, nn)
        ax.set_aspect(asp)
        nz = sum(1 for z in zones[pi] if z[5] == "zone")
        ax.set_title(f"{vname}: {label}" + (f"  ({len(zones[pi])} zones)" if vi == 0 else ""), fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
fig.suptitle(spec["title"], fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.985))
fig.savefig(spec["out"], dpi=spec.get("dpi", 90))
print("->", spec["out"])
