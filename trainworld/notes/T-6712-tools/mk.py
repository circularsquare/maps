from pathlib import Path
R = "C:/Users/anita/projects/maps/"
s = Path(R + "artifacts/trainworld/scratch/t7600/s3/final/pairs5.py").read_text(encoding="utf-8")
s = s.replace("reg=L('rows/5-final/registry.json')", "reg=json.load(open(T+'/app/src/game/registry.json',encoding='utf8'))")
s = s.replace("rows=L('rows/5-final/market-rows.json')", "rows=json.load(open(T+'/app/src/game/market-rows.json',encoding='utf8'))")
a = s.index("ten=[")
b = s.index("; ids=sorted", a)
s = s[:a] + "ten=['nyc-mim','nyc-orl','nyc-tap','nyc-cic','nyc-lsn']" + s[b:]
a = s.index("REAL={")
b = s.index("\n", a)
s = s[:a] + "REAL={'nyc-mim':'58.4','nyc-orl':'28.0','nyc-tap':'13.6','nyc-cic':'27.3','nyc-lsn':'13.8'}" + s[b:]
s = s[:s.index("print('only one city open:')")]
Path(R + "artifacts/trainworld/scratch/taskmerge-2026-12-27/pairs_today.py").write_text(s, encoding="utf-8")
