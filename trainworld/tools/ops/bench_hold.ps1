# Core hold for a timing run (T-4603, her 11-28): the run gets cores of its own instead of waiting for a quiet machine.
#   powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 [-Cores 4] [-Timeout 1800] -Run "<command line>"
#   e.g. ... bench_hold.ps1 -Run "node trainworld/tools/perf_bench.mjs run <dist> --label x --saves typical"
#   ... bench_hold.ps1 -Restore      put every affinity back from the state files (after a hold that was killed hard)
# One hold at a time, from any tree: a second one waits for the first, naming it, and after -Timeout s exits 2.
# Worker calls must pass the shared allowlist first. Missing CPU topology and lock errors other than contention fail immediately.
# What it does, in order:
#  0. opens benchhold/hold.lock for itself until it ends (Windows closes it if the hold is killed), then puts back what
#     a killed hold left moved.
#  1. picks the top whole physical cores (an SMT sibling pair counts as one core, so no outside thread shares a held
#     core's other half), never physical core 0 (logical 0-1, hers). -Cores counts logical processors (default 4 = 2
#     physical cores, the size the stored numbers were taken on); an odd number rounds up to whole cores.
#  2. claims them in cores.py as 'benchhold', with --alone so no other job counts on them (waits up to -Timeout s for
#     room, then exits 2 and runs nothing).
#  3. starts the command line through cmd /c (no new window: it shares this console), pins it and every descendant to the held cores, and
#     sets TW_CORE_HOLD=<count> and TW_CORE_MASK=<mask> for it: perf_bench and edit_bench then take the held cores
#     instead of claiming again, and Chrome is pinned to them.
#  4. every -Interval s (default 3) until the command ends: moves every OTHER process off the held cores (its mask
#     minus the held cores; a process only ever on held cores is left), re-pins the tree.
#  5. restores every changed affinity, releases the claim, writes artifacts/trainworld/benchhold/<time>.json.
# It cannot guarantee: a process that starts and runs between two passes (up to -Interval s) uses a held core until the
# next pass; kernel threads, drivers, interrupts and protected services (access denied) keep running anywhere; memory
# bandwidth, the L3 cache (shared by 4 cores) and heat are shared with whatever runs on the other cores. The summary
# lists the late arrivals and the refused processes.
[CmdletBinding(PositionalBinding = $false)]
param([int]$Cores = 4, [int]$Timeout = 1800, [int]$Interval = 3, [string]$Name = 'benchhold', [switch]$Restore, [string]$Run = '')
$ErrorActionPreference = 'SilentlyContinue'
$maps = Split-Path (Split-Path (Split-Path $PSScriptRoot))
if ($env:TW_WORKER_RUN) {
  $tree = [IO.Path]::GetFileName($env:TW_WORKER_TREE)
  if (-not $tree -or $Run -match '["\r\n]') { Write-Output 'hold: missing worker tree or invalid -Run'; exit 2 }
  # Codex grants a prefix. Check the whole invocation, including any non-benchmark parameters.
  $line = 'powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1'
  foreach ($key in ($PSBoundParameters.Keys | Sort-Object)) {
    if ($key -ne 'Run') { $line += " -$key $($PSBoundParameters[$key])" }
  }
  if ($PSBoundParameters.ContainsKey('Run')) { $line += ' -Run "' + $Run + '"' }
  # Windows PowerShell strips unescaped inner quotes in a native argument.
  $global:LASTEXITCODE = 2
  $verdict = & python (Join-Path $maps 'trainworld/tools/worker_allowlist.py') ($line.Replace('"', '\"')) --tree $tree 2>&1
  if ($LASTEXITCODE -ne 0) { Write-Output "hold: $verdict"; exit 2 }
}
$outDir = Join-Path $maps 'artifacts/trainworld/benchhold'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$stateFile = Join-Path $outDir "state-$PID.json"
$lockFile = Join-Path $outDir 'hold.lock'

# Two holds would take the same cores, push each other's run off them and release each other's claim. The lock is an open
# handle, not the file's presence, so a dead hold never leaves it taken. Null when another hold kept it for $seconds.
function Lock-Hold([int]$seconds) {
  $until = (Get-Date).AddSeconds($seconds)
  $said = $false
  while ($true) {
    try { return [IO.File]::Open($lockFile, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::Read) }
    catch {
      $cause = $_.Exception.GetBaseException()
      if (($cause.HResult -band 0xffff) -ne 32) { [Console]::WriteLine("cannot open $lockFile : $($cause.Message)"); exit 2 }
    }
    $who = ([string](Get-Content -Raw $lockFile)).Trim()
    if ((Get-Date) -ge $until) { [Console]::WriteLine("another bench hold is running ($who): nothing done"); return $null }
    if (-not $said) { [Console]::WriteLine("waiting for the bench hold that is running ($who)"); $said = $true }
    Start-Sleep -Seconds 3
  }
}

# Terminal hosts always end on every core at AboveNormal (T-4623): a stored mask can be a narrowed one, and her typing
# path must never keep it. claude.exe masks return through Restore-State so session pins stay off cores 0-1 (T-6035).
function Reset-Terminals {
  $all = ([int64]1 -shl [Environment]::ProcessorCount) - 1
  foreach ($p in (Get-Process -Name WindowsTerminal, OpenConsole -ErrorAction SilentlyContinue)) {
    try {
      if ([int64]$p.ProcessorAffinity -ne $all) { $p.ProcessorAffinity = [IntPtr]$all }
      if ($p.PriorityClass -ne 'AboveNormal') { $p.PriorityClass = 'AboveNormal' }
    } catch {}
  }
}
# Only under the lock, so every state file is this hold's or a dead one's.
function Restore-State {
  $n = 0
  foreach ($f in (Get-ChildItem -Path $outDir -Filter 'state*.json')) {
    foreach ($e in (Get-Content -Raw $f.FullName | ConvertFrom-Json)) {
      try {
        $p = Get-Process -Id $e.id -ErrorAction Stop
        if ($p.StartTime.Ticks -eq [int64]$e.start) { $p.ProcessorAffinity = [IntPtr][int64]$e.aff; $n++ }
      } catch {}
    }
    Remove-Item $f.FullName -ErrorAction SilentlyContinue
  }
  Reset-Terminals
  return $n
}
if ($Restore) {
  $lock = Lock-Hold 0
  if (-not $lock) { exit 2 }
  Write-Output ("restored {0}" -f (Restore-State)); $lock.Dispose(); exit 0
}
if (-not $Run) { Write-Output 'no -Run "<command line>" given'; exit 1 }
$Cmd = @($Run)

# topology: logical processors per physical core (Windows lists SMT siblings next to each other)
$phys = 0; foreach ($c in (Get-CimInstance Win32_Processor)) { $phys += [int]$c.NumberOfCores }
if ($phys -lt 2) { Write-Output "hold: found $phys physical cores, need at least two"; exit 2 }
$n = [Environment]::ProcessorCount
$tpc = [Math]::Max(1, [int]($n / [Math]::Max(1, $phys)))
$k = [Math]::Ceiling($Cores / $tpc)
if ($k -gt $phys - 1) { $k = $phys - 1 }
$held = @()
for ($c = $phys - 1; $held.Count -lt $k * $tpc -and $c -ge 1; $c--) { for ($t = 0; $t -lt $tpc; $t++) { $held += ($c * $tpc + $t) } }
$held = @($held | Sort-Object)
$holdMask = [int64]0; foreach ($h in $held) { $holdMask = $holdMask -bor ([int64]1 -shl $h) }
Write-Output ("hold: {0} physical cores = logical {1} (mask 0x{2:X})" -f $k, ($held -join ','), $holdMask)

$deadline = (Get-Date).AddSeconds($Timeout)   # one wait for the other hold and the ledger together
$lock = Lock-Hold $Timeout
if (-not $lock) { exit 2 }
$owner = [Text.Encoding]::UTF8.GetBytes("pid $PID since $((Get-Date).ToString('HH:mm:ss')) in ${maps}: $Run")
$lock.SetLength(0); $lock.Write($owner, 0, $owner.Length); $lock.Flush()
$null = Restore-State

# ledger claim (the number printed last is what was granted; all of it is needed)
$left = [Math]::Max(0, [int]($deadline - (Get-Date)).TotalSeconds)
$claimOut = & python (Join-Path $maps 'cores.py') claim $held.Count $Name --pid $PID --alone $holdMask --timeout $left "bench hold: $($Cmd -join ' ')" 2>&1
if ($LASTEXITCODE -ne 0 -or ([string]($claimOut | Select-Object -Last 1)).Trim() -ne [string]$held.Count) {
  & python (Join-Path $maps 'cores.py') release $Name | Out-Null
  Write-Output ("ledger would not give {0} cores: {1}" -f $held.Count, ($claimOut -join ' | ')); $lock.Dispose(); exit 2
}

$allMask = ([int64]1 -shl $n) - 1
$orig = @{}                       # id -> @{aff; start}
$refused = @{}                    # id -> name
$late = New-Object System.Collections.ArrayList
$passes = 0; $moved = 0; $busySamples = @()
$self = $PID
function Save-State {
  $arr = @(foreach ($k2 in $orig.Keys) { [pscustomobject]@{ id = $k2; aff = $orig[$k2].aff; start = $orig[$k2].start } })
  ConvertTo-Json -InputObject $arr -Compress | Set-Content -Path $stateFile
}
$counterPaths = @($held | % { "\Processor($_)\% Processor Time" })
$started = Get-Date
$proc = $null
try { $me = Get-Process -Id $PID; $me.ProcessorAffinity = [IntPtr](((([int64]1 -shl $n) - 1)) -band (-bnot $holdMask)) } catch {}   # the hold's own passes stay off the held cores
try {
  $env:TW_CORE_HOLD = [string]$held.Count
  $env:TW_CORE_MASK = [string]$holdMask
  $proc = Start-Process -FilePath cmd.exe -ArgumentList @('/c', $Run) -NoNewWindow -PassThru
  $null = $proc.Handle          # without it ExitCode reads empty once the process has gone
  try { $proc.ProcessorAffinity = [IntPtr]$holdMask } catch {}
  while ($true) {
    $t0 = Get-Date
    $cim = Get-CimInstance Win32_Process | Select-Object ProcessId, ParentProcessId
    $kids = @{}
    foreach ($p in $cim) { $pp = [int]$p.ParentProcessId; if (-not $kids.ContainsKey($pp)) { $kids[$pp] = @() }; $kids[$pp] += [int]$p.ProcessId }
    $tree = New-Object 'System.Collections.Generic.HashSet[int]'
    $q = New-Object System.Collections.Queue; $q.Enqueue([int]$proc.Id)
    while ($q.Count) { $i = $q.Dequeue(); if ($tree.Add($i) -and $kids.ContainsKey($i)) { foreach ($c in $kids[$i]) { $q.Enqueue($c) } } }
    $passMoved = 0
    foreach ($p in (Get-Process)) {
      $id = $p.Id
      if ($id -le 4 -or $id -eq $self -or $refused.ContainsKey($id)) { continue }
      try {
        $a = [int64]$p.ProcessorAffinity
        if ($tree.Contains($id)) {
          if ($a -ne $holdMask) { $p.ProcessorAffinity = [IntPtr]$holdMask }
        } elseif ($a -band $holdMask) {
          $new = $a -band (-bnot $holdMask)
          if ($new -eq 0) { $new = $allMask -band (-bnot $holdMask) -band (-bnot [int64]3) }   # pinned only to held cores (another check's Chrome): move it to the rest
          if (-not $orig.ContainsKey($id)) { $orig[$id] = @{ aff = $a; start = $p.StartTime.Ticks } }
          $p.ProcessorAffinity = [IntPtr]$new
          $passMoved++
          if ($passes -gt 0) { [void]$late.Add($p.ProcessName) }
        }
      } catch { $refused[$id] = $p.ProcessName }
    }
    $moved += $passMoved; $passes++
    if ($passMoved) { Save-State }
    try { $s = (Get-Counter -Counter $counterPaths -ErrorAction Stop).CounterSamples; $busySamples += ($s | Measure-Object CookedValue -Average).Average } catch {}
    if ($proc.HasExited) { break }
    $sleep = $Interval - ((Get-Date) - $t0).TotalSeconds
    if ($sleep -gt 0) { Start-Sleep -Milliseconds ([int]($sleep * 1000)) }
  }
} finally {
  $restored = Restore-State
  & python (Join-Path $maps 'cores.py') release $Name | Out-Null
  $secs = [int]((Get-Date) - $started).TotalSeconds
  $exit = if ($proc -and $proc.HasExited) { $proc.ExitCode } else { $null }
  $lateNames = @($late | Group-Object | Sort-Object Count -Descending | % { "{0} x{1}" -f $_.Name, $_.Count })
  $sum = [ordered]@{
    command = ($Cmd -join ' '); seconds = $secs; exitCode = $exit; heldLogical = $held; mask = ('0x{0:X}' -f $holdMask)
    passes = $passes; intervalS = $Interval; movedFirstPass = $moved - $late.Count; lateArrivals = $late.Count; lateNames = $lateNames
    refused = @($refused.Values | Group-Object | % { "{0} x{1}" -f $_.Name, $_.Count })
    heldBusyPctMean = if ($busySamples.Count) { [Math]::Round(($busySamples | Measure-Object -Average).Average, 1) } else { $null }
    heldBusyPctMax = if ($busySamples.Count) { [Math]::Round(($busySamples | Measure-Object -Maximum).Maximum, 1) } else { $null }
    restored = $restored
  }
  $f = Join-Path $outDir ((Get-Date).ToString('yyyyMMdd-HHmmss') + '.json')
  ($sum | ConvertTo-Json) | Set-Content -Path $f
  Write-Output ("hold summary: {0}" -f $f)
  Write-Output ($sum | ConvertTo-Json -Compress)
  $lock.Dispose()
}
exit $exit
