# Zero Voice - per-session environment. Dot-source it from the repository folder:  . .\scripts\zv-env.ps1
# Sets variables for the current process only. Nothing system-wide is changed.
$ZV = Split-Path -Parent $PSScriptRoot
$env:ZV_ROOT               = $ZV
$env:UV_CACHE_DIR          = "$ZV\cache\uv"
$env:UV_PYTHON_INSTALL_DIR = "$ZV\tools\python"
$env:UV_PYTHON_BIN_DIR     = "$ZV\tools\python\bin"   # keep uv shims inside the repository folder
$env:UV_PYTHON_PREFERENCE  = 'only-managed'   # never pick up system Python installs
$env:UV_NO_MODIFY_PATH     = '1'
$env:UV_PYTHON_INSTALL_REGISTRY = '0'          # don't register with the Windows py launcher
$env:UV_LINK_MODE          = 'copy'
$env:PIP_CACHE_DIR         = "$ZV\cache\pip"
$env:HF_HOME               = "$ZV\cache\hf"
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:TORCH_HOME            = "$ZV\cache\torch"
$env:XDG_CACHE_HOME        = "$ZV\cache\xdg"
$env:TMP = $env:TEMP       = "$ZV\cache\tmp"
foreach ($d in 'cache\uv','cache\pip','cache\hf','cache\torch','cache\xdg','cache\tmp','tools\python','envs','models') {
    New-Item -ItemType Directory -Force "$ZV\$d" | Out-Null
}
if (-not ($env:PATH -split ';' -contains "$ZV\tools\uv")) { $env:PATH = "$ZV\tools\uv;$env:PATH" }
