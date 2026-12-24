# Creates the "Zero Voice" shortcut (no console window: pythonw). Run once by setup/installer; end users just
# double-click the shortcut. -Desktop also places a copy on the current user's desktop.
param([switch]$Desktop)
$ZV = Split-Path -Parent $PSScriptRoot
$targets = @("$ZV\Zero Voice.lnk")
if ($Desktop) { $targets += Join-Path ([Environment]::GetFolderPath('Desktop')) 'Zero Voice.lnk' }
$sh = New-Object -ComObject WScript.Shell
foreach ($t in $targets) {
    $l = $sh.CreateShortcut($t)
    $l.TargetPath = "$ZV\envs\app\Scripts\pythonw.exe"
    $l.Arguments = "-I `"$ZV\scripts\zero_voice.pyw`""
    $l.WorkingDirectory = $ZV
    $l.IconLocation = "$ZV\src\zerovoice\app\assets\branding\ZeroVoice.ico,0"   # official branding (Phase 6G)
    $l.Description = 'Zero Voice - local AI voice production'
    $l.Save()
    Write-Output "created $t"
}
