param([int]$Port = 8013, [switch]$EnableDeepSeek, [switch]$Offline, [switch]$CheckOnly, [switch]$Previous, [switch]$V8, [switch]$V9, [switch]$V10, [switch]$V11, [switch]$Mobile, [switch]$V12, [switch]$V14, [switch]$V15, [switch]$V16)
$ErrorActionPreference = 'Stop'
$taskRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$taskPython = Join-Path $taskRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $taskPython)) { throw 'Project web Python is missing' }
Set-Location -LiteralPath $taskRoot
if ((@($Previous, $V8, $V9, $V10, $V11, $Mobile, $V12, $V14, $V15, $V16) | Where-Object { $_ }).Count -gt 1) { throw 'Choose only one runtime profile' }
if ($Offline -and $EnableDeepSeek) { throw 'Choose either -Offline or -EnableDeepSeek' }
$taskMode = if ($Offline) { 'disabled' } else { 'deepseek' }
$taskEntry = Join-Path $PSScriptRoot 'run_main.py'
$activeProfile = Join-Path $taskRoot 'data/active-local-review.txt'
$previousProviderFile = $env:CPR_LOCAL_PROVIDER_FILE
try {
    # Use the repository profile by default. Only an explicit rollback can open
    # a legacy library; reports stay bound to the pipeline that produced them.
    $localV9 = $V9 -and (Test-Path -LiteralPath $activeProfile -PathType Leaf) -and ((Get-Content -LiteralPath $activeProfile -Raw).Trim() -eq 'local-review-v9')
    if (-not $Previous -and -not $V8 -and -not $localV9) {
        $launcher = if ($Mobile) { 'start_v13.py' }
        elseif ($V9) { 'start_v9.py' }
        elseif ($V10) { 'start_v10.py' }
        elseif ($V11) { 'start_v11.py' }
        elseif ($V12) { 'start_v12.py' }
        elseif ($V14) { 'start_v14.py' }
        elseif ($V15) { 'start_v15.py' }
        elseif ($V16) { 'start_v16.py' }
        else { 'start_v17.py' }
        $taskArguments = @((Join-Path $PSScriptRoot $launcher), '--port', $Port)
        if ($Offline) { $taskArguments += '--offline' }
        if ($CheckOnly) { $taskArguments += '--check' }
        & $taskPython @taskArguments
        if ($LASTEXITCODE -ne 0) { throw 'CPR mainline failed startup or preflight' }
        return
    }
    if ($V8 -or $localV9) {
        $taskRevision = if ($V8) { 'local-review-v8' } else { (Get-Content -LiteralPath $activeProfile -Raw).Trim() }
        if ($taskRevision -notin @('local-review-v8','local-review-v9')) { throw 'Unrecognised local release' }
        $profileRoot = [IO.Path]::GetFullPath((Join-Path $taskRoot '../../CPR_M1_Stream/refine/head/finalv8'))
        $checks = @{
            'scripts/run_main.py' = '99D91A7EEA6B5EF1A8BF5830741A193FDC33EBD6A3788CB47000A213C516A94A'
            'scripts/product_frontend.py' = '33A8041DF0106AB1F522F6497C0A59DBB5CA3BF48828818D81A3BC02C98A05BB'
            'frontend/product-v2/integrity.json' = '567946c8986b832995d8427c64d95a52403fc4738530c5f1464605b5508f8e24'
            'workspaces/m5-cascade-v1/data/m5-cascade-v1/pipeline-manifest.json' = '0c5c5bc9808a3b0c23004e7ff6b60a9946e9575ab4c25c35c4eebb3b40f44395'
        }
        if ($taskRevision -eq 'local-review-v9') {
            $profileRoot = [IO.Path]::GetFullPath((Join-Path $taskRoot '../../CPR_M1_Stream/refine/head/finalv9'))
            $checks['frontend/product-v2/integrity.json'] = '9cea24a545375185dd8118a0dbbc2ae2c06a79af4b4141f348bec4c6aadb909d'
            $checks['workspaces/m5-cascade-v1/data/m5-cascade-v1/pipeline-manifest.json'] = 'ccb03b244229f94d72583bdbb47ffb492f197f654318896bb39b0ccc2e8c1432'
        }
        foreach ($file in $checks.Keys) {
            $path = Join-Path $profileRoot $file
            $hasher = [System.Security.Cryptography.SHA256]::Create()
            try {
                $actual = [System.BitConverter]::ToString($hasher.ComputeHash([System.IO.File]::ReadAllBytes($path))).Replace('-', '')
            } finally {
                $hasher.Dispose()
            }
            if ($actual -ne $checks[$file]) {
                throw "Local $taskRevision profile missing or changed ($file). Use scripts/start.ps1 -Previous to open the previous installation."
            }
        }
        $env:CPR_LOCAL_PROVIDER_FILE = Join-Path $taskRoot '.env'
        $taskEntry = Join-Path $profileRoot 'scripts/run_main.py'
        Set-Location -LiteralPath $profileRoot
    }
    $taskArguments = @($taskEntry, '--port', $Port, '--mode', $taskMode)
    if ($CheckOnly) { $taskArguments += '--check' }
    & $taskPython @taskArguments
    if ($LASTEXITCODE -ne 0) { throw 'Current mainline did not start or pass preflight' }
} finally {
    $env:CPR_LOCAL_PROVIDER_FILE = $previousProviderFile
    Set-Location -LiteralPath $taskRoot
}
