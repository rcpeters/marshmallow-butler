<#
.SYNOPSIS
Sync repository files to the VENTUNO Q robot over a single compressed SSH transfer.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts/sync_to_robot.ps1 src/main.py config/hardware.yaml
powershell -ExecutionPolicy Bypass -File scripts/sync_to_robot.ps1
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$RemoteHost = "arduino@ventuno-1-rcpeters",
    [string]$RemoteDir = "~/so101-ventuno-q",
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$Files
)

$ErrorActionPreference = "Stop"

if ($RemoteHost -notmatch '^[A-Za-z0-9._@-]+$') {
    throw "Invalid RemoteHost: $RemoteHost"
}
if ($RemoteDir -notmatch '^[~A-Za-z0-9._/\-]+$') {
    throw "Invalid RemoteDir: $RemoteDir"
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $RepoRoot
try {
    $candidates = @()
    if ($Files -and $Files.Count -gt 0) {
        $candidates = $Files
    } else {
        $porcelain = git status --porcelain
        if ($LASTEXITCODE -ne 0) {
            throw "git status failed with exit code $LASTEXITCODE"
        }
        foreach ($line in $porcelain) {
            if ([string]::IsNullOrWhiteSpace($line) -or $line.Length -lt 4) {
                continue
            }
            $status = $line.Substring(0, 2)
            if ($status -match 'D') {
                continue
            }
            $entry = $line.Substring(3).Trim()
            if ($entry -match ' -> ') {
                $entry = ($entry -split ' -> ')[-1].Trim()
            }
            $entry = $entry.Trim('"')
            if ($entry) {
                $candidates += $entry
            }
        }
    }

    if ($candidates.Count -eq 0) {
        Write-Output "No modified or untracked files to sync."
        exit 0
    }

    $validated = New-Object System.Collections.Generic.List[string]
    foreach ($raw in $candidates) {
        $rel = ($raw -replace '\\', '/') -replace '^\./', ''
        if ([string]::IsNullOrWhiteSpace($rel)) {
            continue
        }
        if ($rel -match '(^|/)\.\.(/|$)' -or $rel.StartsWith('/') -or $rel -match '^[A-Za-z]:' -or $rel -notmatch '^[A-Za-z0-9._/\-]+$') {
            throw "Unsafe or unsupported repo path: $raw"
        }
        if (-not (Test-Path -LiteralPath $rel -PathType Leaf)) {
            throw "File not found in repo: $rel"
        }
        if (-not $validated.Contains($rel)) {
            $validated.Add($rel)
        }
    }

    if ($validated.Count -eq 0) {
        Write-Output "No valid files to sync."
        exit 0
    }

    $fileArgs = ($validated | ForEach-Object { "`"$_`"" }) -join " "
    $cmdLine = "tar.exe -czf - $fileArgs | ssh.exe $RemoteHost `"tar -xzf - -C $RemoteDir`""
    & cmd.exe /c $cmdLine
    if ($LASTEXITCODE -ne 0) {
        throw "Sync failed with exit code $LASTEXITCODE"
    }
    Write-Output "Synced $($validated.Count) file(s) to ${RemoteHost}:${RemoteDir}."
}
finally {
    Pop-Location
}
