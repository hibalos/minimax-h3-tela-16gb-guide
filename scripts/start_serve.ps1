param(
    [Parameter(Mandatory = $true)]
    [string]$ModelsDir,

    [Parameter(Mandatory = $true)]
    [string]$WorkDir,

    [ValidateSet("w4a8", "int8")]
    [string]$Quant = "w4a8",

    [string]$Listen = "127.0.0.1:8765",
    [string]$VramBudget = "14gb",
    [string]$TelaExe = "$env:LOCALAPPDATA\tela\bin\tela.exe",
    [string]$FfmpegDir = ""
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $TelaExe)) {
    $cmd = Get-Command tela -ErrorAction SilentlyContinue
    if ($cmd) { $TelaExe = $cmd.Source } else { throw "tela.exe not found." }
}

if ($FfmpegDir -ne "") {
    $env:TELA_FFMPEG = Join-Path $FfmpegDir "ffmpeg.exe"
    $env:TELA_FFPROBE = Join-Path $FfmpegDir "ffprobe.exe"
    $env:PATH = "$FfmpegDir;$env:PATH"
}

New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null
$cacheDir = Join-Path $WorkDir "tela_cache"
$spillDir = Join-Path $WorkDir "tela_spill"
New-Item -ItemType Directory -Force -Path $cacheDir, $spillDir | Out-Null

$env:TELA_MODELS = $ModelsDir
$env:COMFYUI_MODELS = $ModelsDir
$env:TELA_CACHE = $cacheDir
$env:TELA_SPILL_DIR = $spillDir

$ckptName = if ($Quant -eq "w4a8") {
    "Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_TurboFusion8s_int4.safetensors"
} else {
    "Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_TurboFusion8s_pruned_int8_convrot.safetensors"
}
$ckptPath = Join-Path $ModelsDir "diffusion_models\$ckptName"
if (-not (Test-Path -LiteralPath $ckptPath)) {
    throw "Checkpoint not found: $ckptPath"
}

Write-Host "Starting tela serve on http://$Listen ($Quant, vram-budget=$VramBudget)..."
Write-Host "Press Ctrl+C to stop, or send POST http://$Listen/free to unload VRAM."

& $TelaExe serve `
    --listen $Listen `
    --models $ModelsDir `
    --checkpoint $ckptPath `
    --lora none `
    --quant "dit=$Quant" `
    --quant "text=nvfp4" `
    --quant "vae-video-dec=int8" `
    --spark on `
    --vram-budget $VramBudget `
    --allow-legacy-render

if ($LASTEXITCODE -ne 0) {
    throw "tela serve exited with code $LASTEXITCODE"
}
