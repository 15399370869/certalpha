param([Parameter(Mandatory=$true)][string]$ReleaseRoot, [string]$ReplayOut = '')
$ErrorActionPreference = 'Stop'
$taskRelease = (Resolve-Path -LiteralPath $ReleaseRoot).Path
$taskIdentity = Get-Content -LiteralPath (Join-Path $taskRelease 'isolation_image\image_identity.json') -Raw | ConvertFrom-Json
$taskArchive = Join-Path $taskRelease 'isolation_image\runtime-image.tar'
$taskExpected = (Get-Content -LiteralPath ($taskArchive + '.sha256') -Raw).Trim().Split(' ')[0]
if ((Get-FileHash -LiteralPath $taskArchive -Algorithm SHA256).Hash.ToLower() -ne $taskExpected) { throw 'Runtime image archive changed' }
$taskBundle = Join-Path $taskRelease 'isolated_bundle'
$taskManifestPath = Join-Path $taskBundle 'manifest.json'
$taskReleaseBinding = Get-Content -LiteralPath (Join-Path $taskRelease 'isolation_image\release_binding.json') -Raw | ConvertFrom-Json
if ($taskIdentity.image -ne $taskReleaseBinding.image -or $taskIdentity.image -notmatch '^sha256:[0-9a-f]{64}$') { throw 'Image identity mismatch' }
if ((Get-FileHash -LiteralPath $taskManifestPath -Algorithm SHA256).Hash.ToLower() -ne $taskReleaseBinding.bundle_manifest_sha256) { throw 'Bundle manifest changed' }
$taskManifest = Get-Content -LiteralPath $taskManifestPath -Raw | ConvertFrom-Json
$taskFiles = @($taskManifest.files.PSObject.Properties)
$taskEntries = @(Get-ChildItem -LiteralPath $taskBundle -Recurse -Force)
if (@($taskEntries | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint }).Count) { throw 'Bundle links forbidden' }
if (@($taskEntries | Where-Object { -not $_.PSIsContainer }).Count -ne ($taskFiles.Count + 1)) { throw 'Unexpected bundle files' }
foreach ($taskFile in $taskFiles) {
    $taskPath = [IO.Path]::GetFullPath((Join-Path $taskBundle $taskFile.Name))
    if (-not $taskPath.StartsWith($taskBundle + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Unsafe manifest path' }
    if ((Get-FileHash -LiteralPath $taskPath -Algorithm SHA256).Hash.ToLower() -ne $taskFile.Value) { throw ('Bundle hash mismatch: ' + $taskFile.Name) }
}
docker image inspect $taskIdentity.image *> $null
if ($LASTEXITCODE -ne 0) { docker load --input $taskArchive; if ($LASTEXITCODE -ne 0) { throw 'Image load failed' } }
if (-not $ReplayOut) { $ReplayOut = Join-Path $taskRelease ('replays\' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffffffZ')) }
$taskOut = [IO.Path]::GetFullPath($ReplayOut)
if (Test-Path -LiteralPath $taskOut) { throw 'Use a new output directory' }
if ($taskOut.StartsWith($taskBundle + '\', [StringComparison]::OrdinalIgnoreCase) -or $taskOut -eq $taskBundle) { throw 'Output overlaps inputs' }
New-Item -ItemType Directory -Path $taskOut | Out-Null
docker run --rm --pull=never --network=none --read-only --cap-drop=ALL --security-opt=no-new-privileges --pids-limit=64 --memory=8g --cpus=4 --user=65534:65534 --tmpfs=/tmp:rw,noexec,nosuid,size=512m --mount "type=bind,source=$taskBundle,target=/bundle,readonly" --mount "type=bind,source=$taskOut,target=/output" --workdir=/bundle --env=PYTHONDONTWRITEBYTECODE=1 --entrypoint=python $taskIdentity.image -I /bundle/worker.py --out /output
if ($LASTEXITCODE -ne 0) { throw ('Replay failed, exit code: ' + $LASTEXITCODE) }
Write-Output (Join-Path $taskOut 'report.json')
