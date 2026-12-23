// T-7507: a run on somebody else's computer leaves nothing behind (laptop_bench.mjs).
import { spawn } from 'node:child_process';

/** powershell.exe's arguments for a script in base64, so no shell on the way has anything to quote */
export const encoded = (script) => ['-NoProfile', '-NonInteractive', '-OutputFormat', 'Text', '-EncodedCommand',
  Buffer.from("$ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'\n" + script, 'utf16le').toString('base64')];

/**
 * From here on this process and everything it starts end together: when it ends, however it ends, and when its stdin closes
 * (over ssh: the connection is gone), its output breaks or a signal comes. They share a Windows job whose only handle is a
 * PowerShell helper's: Windows stops the job's processes, and no others, once that helper is gone, and the helper waits for
 * this process. Stopping the tree by id instead would miss a process started meanwhile or a killed parent's, and could hit a
 * stranger whose dead parent's id was used again. Call it before starting anything; stdin must be a pipe somebody holds open.
 */
export async function endTogether() {
  const helper = spawn('powershell.exe', encoded(`
$k = Add-Type -PassThru -Namespace OwnJob -Name Kernel -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern IntPtr CreateJobObject(IntPtr security, IntPtr name);
[DllImport("kernel32.dll")] public static extern bool SetInformationJobObject(IntPtr job, int kind, byte[] info, int length);
[DllImport("kernel32.dll")] public static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
'@
$run = Get-Process -Id ${process.pid}
# JOBOBJECT_EXTENDED_LIMIT_INFORMATION (kind 9, 144 bytes), its flags at byte 16: 0x2000, kill on job close
$info = New-Object byte[] 144; $info[17] = 0x20
$job = $k::CreateJobObject([IntPtr]::Zero, [IntPtr]::Zero)
if (-not ($k::SetInformationJobObject($job, 9, $info, 144) -and $k::AssignProcessToJobObject($job, $run.Handle))) { throw 'Windows refused the job' }
[Console]::Out.WriteLine('ready')
$run.WaitForExit()`), { windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
  await new Promise((ok, fail) => {
    let err = '';
    helper.stdout.on('data', (d) => { if (String(d).includes('ready')) ok(); });
    helper.stderr.on('data', (d) => { err += d; });
    helper.on('error', fail);
    helper.on('close', () => fail(new Error('nothing started: could not tie the run to this connection: ' + err.trim().slice(0, 500))));
  });
  const stop = () => helper.kill();
  process.stdin.on('end', stop).on('close', stop).on('error', stop).resume();
  process.stdout.on('error', stop);
  for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP', 'SIGBREAK']) process.on(signal, stop);
  // none of these may keep a finished run open
  for (const x of [helper, helper.stdout, helper.stderr, process.stdin]) x.unref?.();
}
