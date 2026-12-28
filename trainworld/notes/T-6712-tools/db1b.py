"""DB1B Market 2024 Q2 passengers both ways between the New York airports and each destination's, a day (10% sample x 10 / 91)."""
import collections, csv, io, zipfile
Z = "C:/Users/anita/projects/maps/trainworld/data/raw/t142b/Origin_and_Destination_Survey_DB1BMarket_2024_2.zip"
NY = {"JFK", "LGA", "EWR", "HPN", "ISP", "SWF", "TTN"}
TO = {"mim": {"MIA", "FLL", "PBI"}, "orl": {"MCO", "SFB"}, "tap": {"TPA", "PIE"}, "cic": {"ORD", "MDW"}, "lsn": {"LAX", "BUR", "LGB", "ONT", "SNA"}}
of = {a: k for k, v in TO.items() for a in v}
tot = collections.Counter()
with zipfile.ZipFile(Z) as z:
    name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
    with z.open(name) as f:
        for i, r in enumerate(csv.DictReader(io.TextIOWrapper(f, "latin-1"))):
            o, d = r["Origin"], r["Dest"]
            k = of.get(d) if o in NY else of.get(o) if d in NY else None
            if k:
                tot[k] += float(r["Passengers"])
            if i % 2_000_000 == 0:
                print("row", i, flush=True)
for k in TO:
    print(k, "sample", round(tot[k]), "a day", round(tot[k] * 10 / 91))
