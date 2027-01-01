"""Locations of the costly built outputs kept under data/built/ (outside data/work/, which a wipe can clear).

Every reader and writer of the res-9 pack copies and the joint / cross-everyday pair files gets the folder from here
(T-5933). `run_redirect.Redirect` maps RES9 and PAIRS into a stage or scratch tree while leaving other data/built/
subfolders (solve/, worldplan/, market_drives/) real.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES9 = "data/built/res9"
PAIRS = "data/built/pairs"
# Attractions inputs that cost hours to fetch: views/ (Wikipedia page views, sitelinks, World Bank tables) and
# osm/ (the places read from every Geofabrik extract).
ATTRACTIONS = "data/built/attractions"
# The pair files a backup takes (not dumps, dry runs or *.part).
BACKUP_PAIR_GLOBS = (
    "*.joint_commutes.json",
    "*.joint_report.json",
    "*.joint_report.unsettled.json",
    "*.joint_commutes.json.held",
    "*.cross_everyday.json",
    "pair_files.index.json",
)


def res9(root=ROOT):
    return Path(root) / RES9


def pairs(root=ROOT):
    return Path(root) / PAIRS
