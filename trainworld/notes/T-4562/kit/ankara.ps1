# T-4562 Ankara takes in Sincan (open-source PR 46) and, with -All, Turkey's rows on the turkey module (PR 45).
# Adapted from T-4364's redraws3.ps1 for one country. notes/T-4562.md "The job".
# Start (no window), from any folder:
#   powershell -File C:\Users\anita\projects\maps\trainworld\tools\country\start_hidden.ps1 C:\Users\anita\projects\maps\trainworld\notes\T-4562\kit\ankara.cmd [-All] [-SimDir <folder>]
# Dry run (read-only, foreground): powershell -File <this file> -Dry [-All]
# Needs first: PR 45's code landed (pipeline/turkey.py, ZONE_RULES TUR module) for -All; a sim copy of HEAD's sim/
#   (python trainworld\tools\country\setup_sim.py <folder> make); nothing else holding data/packs.
# Stop: create trainworld\data\work\world_run\STOP, then kill this script's PID only (first line of ankara.state).
# -From <step> skips the steps before it; steps: start edits run join after
param([int]$Want = 6, [int]$Min = 3, [string]$From = "start", [int]$FloorGB = 10, [switch]$All, [switch]$Dry,
      [string]$SimDir = "")
$ErrorActionPreference = "Continue"
$Kit = Split-Path -Parent $MyInvocation.MyCommand.Path
$Notes = Split-Path -Parent $Kit
$Maps = "C:\Users\anita\projects\maps"
$TW = "$Maps\trainworld"
$Py = "$Maps\venv\Scripts\python.exe"
$WR = "$TW\pipeline\world_run.py"
$K3688 = "$TW\notes\T-3688\kit"
$K4364 = "$TW\notes\T-4364\kit"
$Art = "$Maps\artifacts\trainworld"
$Pre = "t4562"
$Log = "$Art\$Pre-run.log"
$State = "$Kit\ankara.state"
$StopFile = "$TW\data\work\world_run\STOP"
$Downloads = "$Art\$Pre-downloads.txt"
$Port = 6379
$Name = "t4562"
$Tag = "T4562"
$Bk = "TR,GR,BG,GE,AM,AZ,IR,IQ,SY,CY"
$SpecName = if ($All) { "t4562-tur-all" } else { "t4562-tur-ankara" }
$Rows = if ($All) { "aay,adm,adp,afy,agm,akd,aks,ank,anl,ate,atk,ato,bdm,bfr,blm,bnz,btm,bur,cnk,cnm,cok,dir,duz,dve,edi,efe,elz,erg,gai,ilk,ino,ipe,isn,isr,ist,izm,kce,kik,kmn,kon,kpk,ksa,kse,kuy,kys,kzl,msm,nix,odu,ons,orh,osi,pld,plt,pmu,sey,slh,slr,sly,spx,srz,sva,sve,syi,tba,tom,tsu,usa,yae,yes,yum,yun" } else { "ank" }
$Order = @("start", "edits", "run", "join", "after")
if (-not ($Order -contains $From)) { "unknown -From $From; steps: $($Order -join ' ')"; exit 2 }
function Reached($s) { return $Order.IndexOf($From) -le $Order.IndexOf($s) }
Set-Location $Maps
$env:PYTHONIOENCODING = "utf-8"
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
$script:Stage = "start"

function Say($m) {
  $l = "$(Get-Date -Format s) [$script:Stage] $m"
  if ($Dry) { $l; return }
  Add-Content -Path $Log -Value $l -Encoding utf8
  Set-Content -Path $State -Value @("pid $PID", $l) -Encoding utf8
}
function Run($name, $argline, $out) {
  Say "start $name : $argline > $out"
  $p = Start-Process -FilePath $Py -ArgumentList $argline -WorkingDirectory $Maps -RedirectStandardOutput $out -RedirectStandardError "$out.err" -NoNewWindow -PassThru
  $null = $p.Handle  # without the handle held, ExitCode reads empty after WaitForExit
  $p.WaitForExit()
  Say "end $name : exit $($p.ExitCode)"
  return $p.ExitCode
}
function Release() { if (-not $Dry) { & $Py -I "$Maps\cores.py" release $Name 2>&1 | Out-Null } }
function Quit($code, $m) { Say "FAILED: $m"; Release; exit $code }
function FreeGB() { return [math]::Round((Get-PSDrive C).Free / 1GB, 1) }
function Floor($what) { $f = FreeGB; if ($f -lt $FloorGB) { Quit 8 "stopped before $what : $f GB free, under $FloorGB" }; Say "disk $f GB free before $what" }
function Stopped() { if (Test-Path $StopFile) { Quit 9 "STOP file ($StopFile)" } }
function Claim() {
  $o = & $Py -I "$Maps\cores.py" claim $Want $Name --pid $PID "T-4562 Ankara takes in Sincan" 2>&1
  $g = [int](($o | Select-Object -Last 1).ToString().Trim())
  if ($g -lt $Min) { Quit 3 "cores granted $g, want $Min or more" }
  $script:J = [Math]::Min($g, $Want)
  $env:NQ_JOBS = "$script:J"
  Say "cores granted $g, jobs $script:J"
}
# the spec is applied from a copy in artifacts, so plan_edit's <spec>.waves.json lands beside a record of what was applied
$Specs = "$Art\$Pre-specs"
function Spec() {
  if ($Dry) { return "$Notes\$SpecName.json" }
  New-Item -ItemType Directory -Force $Specs | Out-Null
  if (-not (Test-Path "$Specs\$SpecName.json")) { Copy-Item "$Notes\$SpecName.json" "$Specs\$SpecName.json" }
  return "$Specs\$SpecName.json"
}

if ($Dry) {
  $tmp = "$env:TEMP\t4562-dry"
  New-Item -ItemType Directory -Force $tmp | Out-Null
  "spec $SpecName; rows $Rows; backup $Tag $Bk"
  & $Py -I $WR status 2>&1 | Where-Object { $_ -match "^lock |^STOP" }
  "disk $(FreeGB) GB free"
  & $Py -I "$TW\tools\country\backup.py" $Tag pre $Bk --dry 2>&1 | Select-Object -Last 1
  Copy-Item (Spec) "$tmp\$SpecName.json" -Force
  & $Py -I "$K3688\plan_edit.py" "$tmp\$SpecName.json" 2>&1 | Select-Object -Last 6
  & $Py -I "$K3688\plan_edit.py" "$tmp\$SpecName.json" retire 2>&1 | Select-Object -Last 6
  & $Py -I "$K4364\prefetch.py" $Rows --list "$tmp\downloads.txt" --dry 2>&1 | Select-Object -Last 3
  if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) { "port $Port IN USE" } else { "port $Port free" }
  if ($SimDir) { & $Py -I "$TW\tools\country\setup_sim.py" $SimDir check 2>&1 | Select-Object -Last 2 }
  "DRY DONE"
  return
}

Say "ankara.ps1 started, pid $PID, from $From, spec $SpecName, rows $Rows"
Stopped
$s = & $Py -I $WR status 2>&1 | Out-String
$locks = ($s -split "\r?\n") | Where-Object { $_ -match "^lock " }
if ($locks) { Quit 3 "locks held: $($locks -join ' | ')" }
if (-not $SimDir) { Quit 3 "-SimDir <folder> is required (setup_sim.py <folder> make)" }
if ((Run "sim check" "-I $TW\tools\country\setup_sim.py $SimDir check" "$Art\$Pre-sim-check.log") -ne 0) { Quit 3 "sim copy does not check" }
$env:TW_SIM_DIR = "$SimDir\simroot\sim"
$env:TW_CARGO_TARGET_DIR = "$SimDir\simroot\sim\target"
Claim
$undo = "undo: venv\Scripts\python.exe -I trainworld\tools\country\restore.py $Tag pre --go, then notes\T-3688\kit\revert_spec.py <spec> data\work\pre-$Tag\pre --go for the extents (notes/T-4562.md 'The job')"

if (Reached "edits") {
  $script:Stage = "edits"
  Stopped
  if ((Run "prefetch" "-I $K4364\prefetch.py $Rows --list $Downloads --skip-missing" "$Art\$Pre-prefetch.log") -ne 0) { Quit 6 "an extract would not download ($Pre-prefetch.log); nothing written" }
  Floor "backup"
  if ((Run "backup pre" "-I $TW\tools\country\backup.py $Tag pre $Bk" "$Art\$Pre-backup-pre.log") -ne 0) { Quit 6 "backup pre failed; nothing written" }
  Say "PACK WRITES FROM HERE"
  if ((Run "edit" "-I $K3688\plan_edit.py $(Spec) --go" "$Art\$Pre-edit.log") -ne 0) { Quit 4 "plan edit failed; $undo" }
  if ((Run "retire" "-I $K3688\plan_edit.py $(Spec) retire --go" "$Art\$Pre-retire.log") -ne 0) { Quit 4 "retire failed; $undo" }
}
if (Reached "run") {
  $script:Stage = "run"
  Stopped
  $rc = Run "run" "-I $WR run --rows $Rows --jobs $script:J --port $Port --no-join --keep-downloads" "$Art\$Pre-run-rows.log"
  $gr = Run "gated" "-I $K3688\gated.py $Rows" "$Art\$Pre-gated.log"
  if ($rc -ne 0) { Quit 4 "run exit $rc ($Pre-run-rows.log); no join. $undo" }
  if ($gr -ne 0) { Quit 4 "a row is not gated ($Pre-gated.log); no join. $undo" }
}
if (Reached "join") {
  $script:Stage = "join"
  Stopped
  Floor "backup prejoin"
  if ((Run "backup prejoin" "-I $TW\tools\country\backup.py $Tag prejoin $Bk" "$Art\$Pre-backup-prejoin.log") -ne 0) { Quit 6 "prejoin backup failed; no join" }
  if ((Run "seams" "-I $TW\pipeline\seams.py" "$Art\$Pre-seams.log") -ne 0) { Say "warning: seams.py failed ($Pre-seams.log); borders.json as it was" }
  Floor "join"
  $rc = Run "join" "-I $WR join --countries TR --jobs $script:J --port $Port" "$Art\$Pre-join.log"
  Run "status" "-I $WR status" "$Art\$Pre-status.log" | Out-Null
  if ($rc -ne 0) { Quit 5 "join exit $rc ($Pre-join.log); undo: restore.py $Tag prejoin --go, then $Tag pre" }
  if ((Run "shipped" "-I $K4364\shipped.py $Rows" "$Art\$Pre-shipped.log") -ne 0) { Quit 5 "a row is not shipped after the join ($Pre-shipped.log); undo: restore.py $Tag prejoin --go, then $Tag pre" }
  $pj = "$TW\data\work\pre-$Tag\prejoin"
  if (Test-Path $pj) { Remove-Item -LiteralPath $pj -Recurse -Force; Say "prejoin backup deleted (joined clean)" }
}
if (Reached "after") {
  $script:Stage = "after"
  Stopped
  if ((Run "stale" "-I $TW\tools\country\stale.py" "$Art\$Pre-stale.log") -ne 0) { Quit 7 "market packs name freed places ($Pre-stale.log); the packs are shipped" }
  if ((Run "successors" "-I $TW\pipeline\zone_successors.py --set sic=ank" "$Art\$Pre-successors.log") -ne 0) { Quit 7 "zone_successors failed ($Pre-successors.log)" }
  if ((Run "aliases" "-I $TW\pipeline\zone_aliases.py" "$Art\$Pre-aliases.log") -ne 0) { Quit 7 "zone_aliases failed ($Pre-aliases.log)" }
  Say "PACKS FREE: no more pack writes from this run"
  if ((Run "start tiers" "$TW\pipeline\start_difficulty.py --fresh --jobs $script:J" "$Art\$Pre-start-difficulty.log") -ne 0) { Quit 7 "start tiers failed; the packs are shipped" }
  if ((Run "build_inputs" "$TW\checks\build_inputs.py" "$Art\$Pre-build-inputs.log") -ne 0) { Quit 7 "build_inputs flags ($Pre-build-inputs.log); the packs are shipped" }
  if ((Run "split_zones" "$TW\checks\split_zones.py --ids $Rows" "$Art\$Pre-split-zones.log") -ne 0) { Quit 7 "split_zones finds a split zone ($Pre-split-zones.log); the packs are shipped" }
  if (Test-Path $Downloads) {
    foreach ($f in (Get-Content $Downloads | Select-Object -Unique)) { if ($f -and (Test-Path -LiteralPath $f)) { Remove-Item -LiteralPath $f -Force; Say "deleted $f" } }
  }
}
$script:Stage = "end"
Release
Say "DONE: all steps passed"
