param(
    [Parameter(Mandatory = $true)]
    [string]$ModelsDir,

    [Parameter(Mandatory = $true)]
    [string]$WorkDir,

    [ValidateSet("w4a8", "int8")]
    [string]$Quant = "w4a8",

    [Parameter(Mandatory = $true)]
    [string[]]$RefImages,

    [Parameter(Mandatory = $true)]
    [string]$PromptFile,

    [Parameter(Mandatory = $true)]
    [string]$OutFile,

    [int]$Frames = 124,
    [string]$Size = "864x480",
    [string]$RefMp = "0.42mp",
    [int]$Seed = 42,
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

$outParent = Split-Path -Parent $OutFile
if ($outParent) { New-Item -ItemType Directory -Force -Path $outParent | Out-Null }

$argsList = @(
    "render",
    "--models", $ModelsDir,
    "--checkpoint", $ckptPath,
    "--lora", "none",
    "--quant", "dit=$Quant",
    "--quant", "text=nvfp4",
    "--quant", "vae-video-dec=int8",
    "--spark", "on",
    "--sampler", "euler",
    "--cfg", "1.0",
    "--steps", "8",
    "--shift", "12/3",
    "--size", $Size,
    "--frames", "$Frames",
    "--audio", "generate",
    "--seed", "$Seed",
    "--vram-budget", $VramBudget,
    "--prompt", "@$PromptFile",
    "-o", $OutFile
)

foreach ($ref in $RefImages) {
    $argsList += @("--ref", "${ref}:${RefMp}")
}

Write-Host "Running tela render ($Quant, $Size, $Frames frames, seed=$Seed)..."
$sw = [System.Diagnostics.Stopwatch]::StartNew()
& $TelaExe @argsList
$sw.Stop()

if ($LASTEXITCODE -ne 0) {
    throw "tela render failed with exit code $LASTEXITCODE"
}

Write-Host ("Completed in {0:N2} s -> {1}" -f $sw.Elapsed.TotalSeconds, $OutFile)
