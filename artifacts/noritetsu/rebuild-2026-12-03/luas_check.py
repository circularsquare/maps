"""The shipped Luas lines (dist/data/ie): pieces (connected parts of the section graph), the
Green Line's loop through the city centre, and the Fortunestown stations on the Red Line."""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
D = Path(r"C:\Users\anita\projects\maps\noritetsu\dist\data\ie")
L = {l["id"]: l for l in json.loads((D / "lines.json").read_text(encoding="utf-8"))["lines"]}
S = json.loads((D / "stations.json").read_text(encoding="utf-8"))["stations"]
for lid in ("m6975523", "m3616739"):
    l = L[lid]
    adj = defaultdict(set)
    for a, b, *_ in l["sections"]:
        adj[a].add(b)
        adj[b].add(a)
    seen, pieces = set(), 0
    for s in adj:
        if s in seen:
            continue
        pieces += 1
        stack = [s]
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            stack.extend(adj[x] - seen)
    cyc = len(l["sections"]) - len(adj) + pieces            # independent cycles
    print(f"{l['name']}: {l['km']} km, {len(l['sections'])} sections, {pieces} piece(s), {cyc} loop(s)")
    names = sorted({S[s]["n"] for s in adj})
    if lid == "m6975523":
        centre = [n for n in names if any(k in n for k in ("O'Connell", "Westmoreland", "Trinity",
                                                          "Marlborough", "Parnell", "Dawson", "Dominick"))]
        loop = [x for x in adj if len(adj[x]) >= 3]
        print("   city-centre stops:", centre)
        print("   where the loop's arms meet:", [S[x]["n"] for x in loop])
        for a, b, km, *_ in l["sections"]:
            if S[a]["n"] in centre or S[b]["n"] in centre:
                print(f"     {S[a]['n']} - {S[b]['n']} {km}")
    else:
        print("   Fortunestown stations:", [(s, S[s]["n"]) for s in adj if "Fortunestown" in S[s]["n"]])
        print("   Saggart branch:", [(S[a]["n"], S[b]["n"], km) for a, b, km, *_ in l["sections"]
                                    if {"Belgard", "Fettercairn", "Cookstown"} & {S[a]["n"], S[b]["n"]}])
