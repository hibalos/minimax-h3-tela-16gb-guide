param(
    [Parameter(Mandatory = $true)]
    [string]$ModelsDir,

    [string]$TelaExe = "$env:LOCALAPPDATA\tela\bin\tela.exe"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $TelaExe)) {
    $cmd = Get-Command tela -ErrorAction SilentlyContinue
    if ($cmd) { $TelaExe = $cmd.Source } else { throw "tela.exe not found. Install Tela first." }
}

$inCkpt = Join-Path $ModelsDir "diffusion_models\Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_TurboFusion8s_pruned_int8_convrot.safetensors"
$outCkpt = Join-Path $ModelsDir "diffusion_models\Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_TurboFusion8s_int4.safetensors"

if (-not (Test-Path -LiteralPath $inCkpt)) {
    throw "Input INT8 checkpoint not found: $inCkpt"
}

Write-Host "Quantizing INT8 -> W4A8 (INT4)..."
Write-Host "  IN : $inCkpt"
Write-Host "  OUT: $outCkpt"

& $TelaExe quantize --format int4 --in $inCkpt -o $outCkpt
if ($LASTEXITCODE -ne 0) {
    throw "tela quantize failed with exit code $LASTEXITCODE"
}

$sizeGiB = [Math]::Round((Get-Item -LiteralPath $outCkpt).Length / 1GB, 2)
Write-Host "Done: $outCkpt ($sizeGiB GiB)"
