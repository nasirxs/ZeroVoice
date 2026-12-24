# Per-user ".zvproj" file association for Zero Voice (Phase 6P).
# Double-clicking a project file opens it in Zero Voice; Explorer shows the official Zero Voice icon and the file type
# "Zero Voice Project". Current user only (HKCU\Software\Classes): no administrator rights, no system-wide change,
# no other file type touched. The packaging/installer phase will take this over.
#   powershell -ExecutionPolicy Bypass -File scripts\register_zvproj.ps1            (register)
#   powershell -ExecutionPolicy Bypass -File scripts\register_zvproj.ps1 -Unregister (remove)
param([switch]$Unregister)
$ErrorActionPreference = "Stop"
$ZV = Split-Path -Parent $PSScriptRoot
$Classes = "HKCU:\Software\Classes"
$ProgId = "ZeroVoice.Project"

function Update-ShellIcons {
    # SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST): Explorer reloads file-type icons without a restart
    Add-Type -Namespace ZeroVoice -Name Shell -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("shell32.dll")]
public static extern void SHChangeNotify(int eventId, uint flags, System.IntPtr item1, System.IntPtr item2);
'@
    [ZeroVoice.Shell]::SHChangeNotify(0x08000000, 0, [IntPtr]::Zero, [IntPtr]::Zero)
}

if ($Unregister) {
    $ext = "$Classes\.zvproj"
    if ((Test-Path $ext) -and ((Get-ItemProperty $ext)."(default)" -eq $ProgId)) { Remove-Item $ext -Recurse -Force }
    if (Test-Path "$Classes\$ProgId") { Remove-Item "$Classes\$ProgId" -Recurse -Force }
    Update-ShellIcons
    Write-Output "Removed the .zvproj association for the current user."
    exit 0
}
$pyw = "$ZV\envs\app\Scripts\pythonw.exe"
$pyfile = "$ZV\scripts\zero_voice.pyw"
$ico = "$ZV\src\zerovoice\app\assets\branding\ZeroVoice.ico"     # official branding, unchanged
foreach ($f in $pyw, $pyfile, $ico) { if (-not (Test-Path $f)) { throw "Missing: $f" } }
New-Item "$Classes\.zvproj" -Force | Out-Null
Set-ItemProperty "$Classes\.zvproj" "(default)" $ProgId
New-Item "$Classes\$ProgId\DefaultIcon" -Force | Out-Null
Set-ItemProperty "$Classes\$ProgId" "(default)" "Zero Voice Project"
Set-ItemProperty "$Classes\$ProgId\DefaultIcon" "(default)" "`"$ico`",0"
New-Item "$Classes\$ProgId\shell\open\command" -Force | Out-Null
Set-ItemProperty "$Classes\$ProgId\shell\open\command" "(default)" "`"$pyw`" -I `"$pyfile`" `"%1`""
Update-ShellIcons
Write-Output "Registered .zvproj for the current user (icon: ZeroVoice.ico, type: Zero Voice Project)."
