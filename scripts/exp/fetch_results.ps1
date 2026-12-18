# Bring the results of alpha / beta / gamma home through the SCHOOL laptop (the only one that reaches them).
# PowerShell only: needs Windows' own ssh / scp, no repo checkout, no Python, no WSL.
#
#   powershell -ExecutionPolicy Bypass -File fetch_results.ps1                         # alpha, beta, gamma, every run
#   powershell -ExecutionPolicy Bypass -File fetch_results.ps1 -Machines beta -Exp X02
#   powershell -ExecutionPolicy Bypass -File fetch_results.ps1 -Key $HOME\.ssh\censor-aws.pem   # explicit key
#
# -Key: a .pem passed to ssh and scp as -i (with IdentitiesOnly=yes, so only that key is offered). Without it the
# IdentityFile in $HOME\.ssh\config is used. Windows ssh refuses a key that others can read; fix the file with
#   icacls <key>.pem /inheritance:r /grant:r "$($env:USERNAME):R"
#
# Per machine: ssh censor-<name> runs scripts/exp/export_results.py there (the SMALL files of every run: markers,
# job.json, export/ with result.json and the PNGs, ~0.3 MB a job) and prints its queue status; scp copies the archive to
# -Dest (default Downloads\censor_results). Safe while jobs run; a stopped machine is reported and skipped.
# Then copy the archives to the personal laptop and, in WSL there:
#   python scripts/exp/import_results.py /mnt/c/Users/<user>/<folder> --aggregate X02 X13
# Setup (ssh aliases censor-alpha / -beta / -gamma in $HOME\.ssh\config): docs/AWS_G6_RUNBOOK.md, section 1.
param(
    [string[]]$Machines = @('alpha', 'beta', 'gamma'),
    [string]$Exp = '',
    [string]$Dest = (Join-Path $HOME 'Downloads\censor_results'),
    [string]$Key = ''
)

$sshOpts = @('-o', 'ConnectTimeout=20')
if ($Key) {
    if (-not (Test-Path -LiteralPath $Key -PathType Leaf)) { Write-Error "key not found: $Key"; exit 1 }
    $Key = (Resolve-Path -LiteralPath $Key).Path
    $sshOpts += @('-i', $Key, '-o', 'IdentitiesOnly=yes')
}

$py = '~/miniconda3/envs/censor/bin/python'
New-Item -ItemType Directory -Force -Path $Dest | Out-Null
$ok = @(); $bad = @()

foreach ($m in $Machines) {
    $h = "censor-$m"
    $expArg = ''
    if ($Exp) { $expArg = "--exp $Exp" }
    Write-Host "== $m ($h)"
    $remote = "cd ~/censor && $py scripts/exp/export_results.py --machine $m $expArg && " +
              "$py scripts/exp/status.py --queue $m --machine $m | tail -n 1"
    $out = @(ssh @sshOpts $h $remote)
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "$m : ssh or export failed (machine stopped? new public IP -> update HostName in $HOME\.ssh\config)"
        $bad += $m; continue
    }
    $out | ForEach-Object { Write-Host "   $_" }
    $line = $out | Where-Object { $_ -match '^\[export\] (\S+\.tar\.gz):' } | Select-Object -First 1
    if (-not $line -or -not ($line -match '^\[export\] (\S+\.tar\.gz):')) {
        Write-Warning "$m : no archive name in the export output"
        $bad += $m; continue
    }
    $file = $Matches[1]
    scp -q @sshOpts "${h}:$file" $Dest
    if ($LASTEXITCODE -ne 0) { Write-Warning "$m : scp of $file failed"; $bad += $m; continue }
    Write-Host "   -> $Dest\$(Split-Path $file -Leaf)"
    $ok += $m
}

Write-Host ""
Write-Host "fetched: $($ok -join ', ')   failed: $($bad -join ', ')"
Write-Host "next: copy $Dest to the personal laptop; there, in WSL:"
Write-Host "      python scripts/exp/import_results.py /mnt/c/Users/<user>/<folder> --aggregate X02 X13"
if ($bad.Count -gt 0) { exit 1 }
