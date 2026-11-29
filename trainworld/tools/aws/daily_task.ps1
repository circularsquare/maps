$maps = 'C:\Users\anita\projects\maps'
$py = "$maps\venv\Scripts\pythonw.exe"
$script = "$maps\trainworld\tools\aws\daily_fuzz.py"
$action = New-ScheduledTaskAction -Execute $py -Argument "`"$script`"" -WorkingDirectory $maps
$trigger = New-ScheduledTaskTrigger -Daily -At 9:30am
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -Hidden -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 4) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName 'AwsDailyFuzz' -Action $action -Trigger $trigger -Settings $settings -Description 'trainworld T-4166: one 1-vCPU AWS machine runs edit_fuzz for about 3 hours (tools/aws/daily_fuzz.py); builds the usage history for the vCPU quota raise' -Force | Out-Null
Get-ScheduledTask -TaskName 'AwsDailyFuzz' | Select-Object TaskName, State | Format-List
(Get-ScheduledTaskInfo -TaskName 'AwsDailyFuzz').NextRunTime
