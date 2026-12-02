<#
.SYNOPSIS
  Полный перезапуск Antigravity: завершает UI, language_server и запускает заново.
.PARAMETER Detached
  Перезапустить через отдельный процесс (нужно, если скрипт вызван из самого Antigravity).
#>
param(
    [switch]$Detached,
    [int]$StopTimeoutSec = 15
)

$ErrorActionPreference = 'Stop'
$installDir = Join-Path $env:LOCALAPPDATA 'Programs\Antigravity'
$exe = Join-Path $installDir 'Antigravity.exe'
if (-not (Test-Path $exe)) { throw "Не найден $exe" }

if ($Detached) {
    # Запускаем себя же в независимом окне, т.к. родитель будет убит вместе с Antigravity
    $self = $MyInvocation.MyCommand.Path
    $cmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$self`""
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd }
    if ($r.ReturnValue -ne 0) { throw "Не удалось создать процесс, код $($r.ReturnValue)" }
    Write-Host "Отдельный процесс запущен, PID $($r.ProcessId)"
    return
}

function Get-AgyProcesses {
    Get-Process -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -and $_.Path.StartsWith($installDir, [StringComparison]::OrdinalIgnoreCase) }
}

Write-Host 'Завершаю Antigravity и language_server...'
Get-AgyProcesses | Stop-Process -Force -ErrorAction SilentlyContinue

$deadline = (Get-Date).AddSeconds($StopTimeoutSec)
while ((Get-AgyProcesses) -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 500 }
if (Get-AgyProcesses) { throw 'Часть процессов не завершилась' }

Start-Sleep -Seconds 2
Write-Host 'Запускаю Antigravity...'
Start-Process -FilePath $exe
Write-Host 'Готово.'
