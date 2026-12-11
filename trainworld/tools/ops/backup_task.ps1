$maps = 'C:\Users\anita\projects\maps'
$py = "$maps\venv\Scripts\pythonw.exe"
$script = "$maps\trainworld\tools\ops\nightly_backup.py"
$action = New-ScheduledTaskAction -Execute $py -Argument "`"$script`"" -WorkingDirectory $maps
$trigger = New-ScheduledTaskTrigger -Daily -At 4:00am
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -Hidden -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 20) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName 'trainworld nightly backup' -Action $action -Trigger $trigger -Settings $settings -Description 'trainworld T-6160: nightly backup of world data to disk and Google Drive (tools/ops/nightly_backup.py)' -Force | Out-Null
Get-ScheduledTask -TaskName 'trainworld nightly backup' | Select-Object TaskName, State | Format-List
(Get-ScheduledTaskInfo -TaskName 'trainworld nightly backup').NextRunTime
