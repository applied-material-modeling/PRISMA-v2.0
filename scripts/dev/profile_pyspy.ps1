# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

<#
.SYNOPSIS
    Profile the PRISMA batch processor by launching it, attaching py-spy to
    a Dask worker once warm, then tearing the whole thing down.

.DESCRIPTION
    One script, one shell. Steps:
      1. Launches run_batch_processor.py in the background with the right
         env vars set (PYTHON_CPU_COUNT=1 caps GSAS internal pool;
         DASK_DISTRIBUTED__WORKER__PROFILE__ENABLED=False kills the Dask
         self-profiler).
      2. Polls until all Dask workers have spawned and at least one is
         doing real work (non-trivial CPU time).
      3. Attaches py-spy --pid to the busiest worker (or -WorkerIndex if
         you want to pin one) and records for -Duration seconds.
      4. Kills the whole batch_processor process tree, unless -KeepRunning.

    Why this design instead of py-spy --subprocesses: on Windows, py-spy
    watching for new subprocesses races with multiprocessing.spawn handle
    duplication, producing WinError 5 storms. Attaching after workers exist
    sidesteps the race entirely.

.PARAMETER Recipe
    Recipe JSON to process. Required.

.PARAMETER Workers
    Dask worker count, forwarded as --workers. Default 4.

.PARAMETER Duration
    Seconds to sample. Default 120.

.PARAMETER Rate
    py-spy samples/sec. Default 25 (Windows-safe).

.PARAMETER WorkerIndex
    Pin the profile to a specific python.exe descendant (0-indexed across the
    full process tree under batch_processor.py -- both Dask Nannies and
    Workers). Default -1: auto-pick the descendant with the most CPU time
    at attach moment. The auto-pick is what you usually want; this exists
    for when you need to reproduce a specific worker's run.

.PARAMETER WarmupTimeout
    Max seconds to wait for workers to come up. Default 60.

.PARAMETER OutDir
    Where to write the SVG + run log. Default: profiles\.

.PARAMETER Python
    Python interpreter to launch. Default: .venv\Scripts\python.exe.

.PARAMETER Native
    Pass --native to py-spy (C/Fortran/numpy frames). Needed to see real
    work below the Python boundary.

.PARAMETER Idle
    Pass --idle (include blocked/sleeping threads).

.PARAMETER KeepRunning
    Leave batch_processor running after the profile completes. Default is
    to tree-kill it via taskkill /F /T.

.PARAMETER KeepDaskProfiler
    Don't disable Dask's internal profiler. Almost never what you want.

.NOTES
    py-spy attach on Windows may require an elevated PowerShell
    (SeDebugPrivilege). If you see "Permission denied", re-run as Admin.
#>

[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Recipe,
    [int]$Workers = 4,
    [int]$Duration = 120,
    [int]$Rate = 25,
    [int]$WorkerIndex = -1,
    [int]$WarmupTimeout = 120,
    [string]$OutDir = "profiles",
    [string]$Python,
    [switch]$Native,
    [switch]$Idle,
    [switch]$KeepRunning,
    [switch]$KeepDaskProfiler
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $RepoRoot

# Walks the process tree under $RootPid via BFS, returns all descendant
# python.exe processes (children, grandchildren, etc.). Used because Dask's
# LocalCluster wraps each worker in a Nanny, so the Workers are grandchildren
# of batch_processor.py, not direct children.
function Get-PythonDescendants {
    param([int]$RootPid)
    $found = New-Object 'System.Collections.Generic.List[object]'
    $todo  = New-Object 'System.Collections.Generic.List[int]'
    $todo.Add($RootPid) | Out-Null
    while ($todo.Count -gt 0) {
        $parent = $todo[$todo.Count - 1]
        $todo.RemoveAt($todo.Count - 1)
        $kids = @(Get-CimInstance Win32_Process -Filter "ParentProcessId = $parent" -ErrorAction SilentlyContinue)
        foreach ($k in $kids) {
            if ($k.Name -eq 'python.exe') { $found.Add($k) | Out-Null }
            $todo.Add([int]$k.ProcessId) | Out-Null
        }
    }
    # Emit items to pipeline; caller wraps with @(...) to force array context.
    $found
}

# verify py-spy
$pyspy = Get-Command py-spy -ErrorAction SilentlyContinue
if (-not $pyspy) {
    Write-Host "py-spy not on PATH. Install with: pip install py-spy" -ForegroundColor Red
    exit 1
}

# resolve python
if (-not $Python) {
    $VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (Test-Path $VenvPython) {
        $Python = $VenvPython
    } else {
        Write-Host "No .venv found at $VenvPython, and -Python not supplied." -ForegroundColor Red
        exit 1
    }
}

# verify recipe
if (-not (Test-Path $Recipe)) {
    Write-Host "Recipe not found: $Recipe" -ForegroundColor Red
    exit 1
}
$Recipe = (Resolve-Path $Recipe).Path

# verify batch entry script
$Target = Join-Path $RepoRoot "run_batch_processor.py"
if (-not (Test-Path $Target)) {
    Write-Host "Cannot find $Target" -ForegroundColor Red
    exit 1
}

# prep output paths
if (-not (Test-Path $OutDir)) { New-Item -ItemType Directory -Path $OutDir | Out-Null }
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$OutFile = Join-Path $OutDir "batch_${Stamp}.svg"
$LogOut  = Join-Path $OutDir "batch_${Stamp}.log"
$LogErr  = Join-Path $OutDir "batch_${Stamp}.err.log"

# env vars for the child process (inherited via Start-Process)
$PrevCpuCount = $env:PYTHON_CPU_COUNT
$PrevDaskProf = $env:DASK_DISTRIBUTED__WORKER__PROFILE__ENABLED
$PrevIoEnc    = $env:PYTHONIOENCODING
$env:PYTHON_CPU_COUNT = "1"
if (-not $KeepDaskProfiler) {
    $env:DASK_DISTRIBUTED__WORKER__PROFILE__ENABLED = "False"
}
# PRISMA's data_generator.py prints u-micro / Angstrom at startup; redirected
# stdout defaults to cp1252 on Windows and explodes on those glyphs.
$env:PYTHONIOENCODING = "utf-8"

$BatchProc = $null
$BatchPid  = 0
$Code      = 0

try {
    Write-Host "=== Launch ==="
    Write-Host "Python:  $Python"
    Write-Host "Recipe:  $Recipe"
    Write-Host "Workers: $Workers"
    Write-Host "Log:     $LogOut"
    Write-Host ""

    $BatchArgs = @($Target, $Recipe, "--workers", "$Workers")
    $BatchProc = Start-Process -FilePath $Python -ArgumentList $BatchArgs `
        -NoNewWindow -PassThru `
        -RedirectStandardOutput $LogOut `
        -RedirectStandardError  $LogErr
    # Defensive: $BatchProc.Id can occasionally come back wrapped in an array
    # when Start-Process is combined with -RedirectStandardOutput + -NoNewWindow.
    # Single-element arrays stringify identically to scalars, so the wrap is
    # invisible in Write-Host output but breaks later [int] param binding.
    $rawId = $BatchProc.Id
    if ($rawId -is [array]) { $rawId = $rawId[0] }
    $BatchPid = [int]$rawId
    Write-Host "Batch PID: $BatchPid"

    # wait for a Worker grandchild to spawn and start fitting. Nannies (direct
    # children of batch_processor.py) don't do work themselves -- they only
    # supervise. Attaching to a Nanny gives a useless flamegraph of idle
    # supervision code.
    Write-Host ""
    Write-Host "=== Warmup ==="
    Write-Host "Waiting up to ${WarmupTimeout}s for a Dask Worker (not Nanny) with CPU > 2s..."
    $startTime = Get-Date
    $deadline = $startTime.AddSeconds($WarmupTimeout)
    $nextStatus = 10
    $target = $null
    $descendants = @()
    while ((Get-Date) -lt $deadline) {
        if ($BatchProc.HasExited) {
            Write-Host "Batch processor exited prematurely." -ForegroundColor Red
            Write-Host ""
            Write-Host "Tail of stderr ($LogErr):"
            Get-Content $LogErr -Tail 20 -ErrorAction SilentlyContinue
            Write-Host ""
            Write-Host "Tail of stdout ($LogOut):"
            Get-Content $LogOut -Tail 10 -ErrorAction SilentlyContinue
            exit 1
        }
        $descendants = @(Get-PythonDescendants -RootPid $BatchPid)
        # Partition into Nannies (parent IS the batch PID) and Workers
        # (grandchildren or deeper). Explicit foreach + scalar coercion
        # because Where-Object's script-block scope mangles CIM property
        # access into Object[] in some PowerShell 5.1 configurations.
        $workerProcs = New-Object 'System.Collections.Generic.List[object]'
        $nannyProcs = New-Object 'System.Collections.Generic.List[object]'
        foreach ($d in $descendants) {
            $pp = $d.ParentProcessId
            if ($pp -is [array]) { $pp = $pp[0] }
            $pp = [int]$pp
            if ($pp -eq $BatchPid) {
                $nannyProcs.Add($d) | Out-Null
            } else {
                $workerProcs.Add($d) | Out-Null
            }
        }
        $hot = @()
        foreach ($w in $workerProcs) {
            $p = Get-Process -Id $w.ProcessId -ErrorAction SilentlyContinue
            if ($p -and $p.CPU -and $p.CPU -gt 2.0) {
                $hot += [PSCustomObject]@{
                    Pid    = $w.ProcessId
                    Parent = $w.ParentProcessId
                    CPU    = $p.CPU
                }
            }
        }
        if ($hot.Count -ge 1) {
            if ($WorkerIndex -ge 0 -and $WorkerIndex -lt $workerProcs.Count) {
                $target = $workerProcs[$WorkerIndex].ProcessId
            } else {
                $target = ($hot | Sort-Object CPU -Descending | Select-Object -First 1).Pid
            }
            break
        }
        $elapsed = [int]((Get-Date) - $startTime).TotalSeconds
        if ($elapsed -ge $nextStatus) {
            Write-Host ("  [{0,3}s] nannies={1} workers={2} hot_workers={3}" -f $elapsed, $nannyProcs.Count, $workerProcs.Count, $hot.Count)
            $nextStatus += 10
        }
        Start-Sleep -Seconds 1
    }

    if (-not $target) {
        Write-Host "Timed out waiting for a warm worker. State at timeout:" -ForegroundColor Red
        Write-Host "  Python descendants of batch PID $BatchPid : $($descendants.Count)"
        foreach ($c in $descendants) {
            $p = Get-Process -Id $c.ProcessId -ErrorAction SilentlyContinue
            $cpu = if ($p -and $p.CPU) { ('{0:N1}s' -f $p.CPU) } else { '?' }
            Write-Host ("    PID " + $c.ProcessId.ToString().PadRight(6) + " parent " + $c.ParentProcessId.ToString().PadRight(6) + " CPU " + $cpu)
        }
        Write-Host "  Tail of $LogOut :"
        Get-Content $LogOut -Tail 20 -ErrorAction SilentlyContinue
        exit 1
    }

    Write-Host "Process tree under batch PID $BatchPid :"
    foreach ($c in $descendants) {
        $p = Get-Process -Id $c.ProcessId -ErrorAction SilentlyContinue
        $cpu = if ($p -and $p.CPU) { ('{0:N1}s' -f $p.CPU).PadLeft(8) } else { '       ?' }
        $rel = if ($c.ParentProcessId -eq $BatchPid) { 'nanny ' } else { 'worker' }
        $tag = if ($c.ProcessId -eq $target) { ' (target)' } else { '' }
        Write-Host ("  PID " + $c.ProcessId.ToString().PadRight(6) + " " + $rel + " CPU " + $cpu + $tag)
    }

    Write-Host ""
    Write-Host "=== Profile ==="
    Write-Host "Attaching py-spy to PID $target for ${Duration}s @ ${Rate} Hz"
    Write-Host "Output: $OutFile"
    Write-Host ""

    $SpyArgs = @(
        "record", "--pid", "$target",
        "-o", $OutFile,
        "--rate", "$Rate",
        "--duration", "$Duration",
        "--format", "flamegraph"
    )
    if ($Native) { $SpyArgs += "--native" }
    if ($Idle)   { $SpyArgs += "--idle" }

    & py-spy @SpyArgs
    $Code = $LASTEXITCODE

    Write-Host ""
    if ($Code -eq 0 -and (Test-Path $OutFile)) {
        Write-Host "Profile written to $OutFile" -ForegroundColor Green
    } else {
        Write-Host "py-spy exited with code $Code" -ForegroundColor Yellow
        Write-Host "If 'Permission denied': re-run from an elevated PowerShell."
    }

} finally {
    Write-Host ""
    Write-Host "=== Teardown ==="
    if (-not $KeepRunning -and $BatchPid -gt 0 -and (Get-Process -Id $BatchPid -ErrorAction SilentlyContinue)) {
        Write-Host "Killing batch processor tree (PID $BatchPid)..."
        & taskkill.exe /F /T /PID $BatchPid 2>&1 | Out-Null
    } elseif ($KeepRunning -and $BatchPid -gt 0) {
        Write-Host "Batch processor still running (PID $BatchPid). Stop it manually."
    }

    # restore env vars
    $env:PYTHON_CPU_COUNT                           = $PrevCpuCount
    $env:DASK_DISTRIBUTED__WORKER__PROFILE__ENABLED = $PrevDaskProf
    $env:PYTHONIOENCODING                           = $PrevIoEnc
}

exit $Code
