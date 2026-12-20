param(
    [string]$Executable = $(if ($env:MULTIWFN_EXE) { $env:MULTIWFN_EXE } else { 'Multiwfn' }),
    [int]$Workers = 4
)
# PowerShell 7. Run only on curated, matched ground-state wavefunctions.
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$exe = (Resolve-Path -LiteralPath $Executable).Path
$cache = Join-Path $PSScriptRoot 'wfn'
$jobs = Import-Csv -LiteralPath (Join-Path $root 'molecular_data/dataset_multiwfn_E_curated.alignment_audit.csv') |
    Where-Object { $_.graph_alignment -in 'coord_matched','index_matched' -and $_.charge_match -eq 'True' -and $_.formula_match -eq 'True' } |
    Sort-Object qc_file -Unique
Write-Output "Multiwfn OW jobs $($jobs.Count)"
$jobs | ForEach-Object -Parallel {
    $ErrorActionPreference = 'Stop'
    $src = Join-Path $using:root $_.source_path
    $hash = (Get-FileHash -LiteralPath $src -Algorithm SHA256).Hash
    if ($hash -ne $_.source_sha256) { throw "Wavefunction hash mismatch $src" }
    $dir = Join-Path $using:cache ([IO.Path]::GetFileNameWithoutExtension($src))
    [void][IO.Directory]::CreateDirectory($dir)
    $log = Join-Path $dir 'ow.log'
    $stamp = Join-Path $dir 'sha256.txt'
    if ((Test-Path -LiteralPath $stamp) -and (Test-Path -LiteralPath $log) -and
        ([IO.File]::ReadAllText($stamp).Trim() -eq $hash) -and
        ([IO.File]::ReadAllText($log) -match 'Sum of orbital weighted f-')) {
        Write-Output "Cached $($_.qc_file)"
        return
    }
    $p = [Diagnostics.ProcessStartInfo]::new()
    $p.FileName = $using:exe
    $p.WorkingDirectory = $dir
    $p.UseShellExecute = $false
    $p.CreateNoWindow = $true
    $p.Environment['Multiwfnpath'] = Split-Path $using:exe
    $p.Environment['KMP_STACKSIZE'] = '200M'
    $p.ArgumentList.Add($src)
    $p.RedirectStandardInput = $true
    $p.RedirectStandardOutput = $true
    $p.RedirectStandardError = $true
    $proc = [Diagnostics.Process]::Start($p)
    try {
        $output = $proc.StandardOutput.ReadToEndAsync()
        $err = $proc.StandardError.ReadToEndAsync()
        foreach ($value in @('22','4','0.1','5','6','0','q')) { $proc.StandardInput.WriteLine($value) }
        $proc.StandardInput.Close()
        if (-not $proc.WaitForExit(600000)) { $proc.Kill(); throw "Timeout $src" }
        $result = $output.Result + [Environment]::NewLine + $err.Result
        [IO.File]::WriteAllText($log,$result)
        if ($proc.ExitCode -ne 0 -or $result -notmatch 'Sum of orbital weighted f-') { throw "Check $log" }
        [IO.File]::WriteAllText($stamp,$hash)
        Write-Output "Calculated $($_.qc_file)"
    } finally { $proc.Dispose() }
} -ThrottleLimit $Workers
