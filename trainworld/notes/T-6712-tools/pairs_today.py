"""Historical T-6712 pairs on current market rows. Argument: trainworld directory."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]) / "pipeline"))
import longtrip_fit as fit  # noqa: E402

market = fit.Market()
for pair in ("nyc-mim", "nyc-orl", "nyc-tap", "nyc-cic", "nyc-lsn"):
    i, j = (market.at[z] for z in pair.split("-"))
    trips, _ = market.average_pair(i, j)
    print(f"{pair}: {fit.whole(trips):,.0f} trips on the average day")
