"""borders.load / canon cached: same answers, second call fast, copies independent."""
import sys
import time

sys.path.insert(0, r"C:\Users\anita\projects\maps\noritetsu")
import borders  # noqa: E402

t = time.time()
a = borders.load()
t1 = time.time() - t
c = borders.load(canonical_only=True)
k = borders.canon()
t2 = time.time() - t - t1
b = borders.load()
print(f"first {t1:.1f} s, then {t2:.3f} s; {len(a)} points, {len(c)} canonical, {len(k)} dups")
print("canon matches filter:", len(a) - len(c) == sum(1 for p in a if p["id"] in k))
print("explicit canon same:", borders.canon(a) == k)
a[0]["countries"].add("zz")
a[0]["lon"] = 0
print("copies independent:", "zz" not in borders.load()[0]["countries"] and borders.load()[0]["lon"] != 0)
