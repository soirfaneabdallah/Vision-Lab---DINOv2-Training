[CmdletBinding()]
param(
    [ValidateSet("check", "download", "audit", "prepare", "train-detection", "train-classification", "all")]
    [string]$Stage = "check",
    [int]$Workers = 4,
    [switch]$AllowCPU
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Invoke-Python {
    param([string[]]$PythonArgs)
    Write-Host ([Environment]::NewLine + "> python $($PythonArgs -join ' ')") -ForegroundColor Cyan
    & python @PythonArgs
    if ($LASTEXITCODE -ne 0) { throw "La commande Python a échoué (code $LASTEXITCODE)." }
}
function Test-PathOrThrow {
    param([string]$Path, [string]$Description)
    if (-not (Test-Path $Path)) { throw "$Description introuvable : $Path" }
}
function Get-VisionRuntime {
    $runtime = & python -c "import json,sys,torch; print(json.dumps({'python':sys.version.split()[0],'torch':torch.__version__,'cuda':torch.cuda.is_available(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'vram_gib':round(torch.cuda.get_device_properties(0).total_memory/1024**3,2) if torch.cuda.is_available() else 0}))"
    if ($LASTEXITCODE -ne 0) { throw "PyTorch indisponible. Installez une build compatible CUDA." }
    return ($runtime | ConvertFrom-Json)
}
function Assert-GPU {
    $runtime = Get-VisionRuntime
    Write-Host "Python : $($runtime.python) | PyTorch : $($runtime.torch)"
    if (-not $runtime.cuda) {
        if (-not $AllowCPU) { throw "CUDA indisponible. Arrêt pour éviter un entraînement CPU involontaire. Corrigez PyTorch/CUDA ou relancez avec -AllowCPU." }
        Write-Warning "Entraînement CPU explicitement autorisé ; il sera lent."
    } else {
        Write-Host "GPU : $($runtime.gpu) | VRAM : $($runtime.vram_gib) Gio" -ForegroundColor Green
    }
    return $runtime
}
function Ensure-Config {
    if (-not (Test-Path "configs/datasets.yaml")) {
        Copy-Item "configs/datasets.example.yaml" "configs/datasets.yaml"
        Write-Host "Création de configs/datasets.yaml depuis le modèle."
    }
}
function Download-Datasets {
    Ensure-Config
    if (-not $env:ROBOFLOW_API_KEY) {
        throw "ROBOFLOW_API_KEY n'est pas défini. Définissez cette variable d'environnement dans PowerShell. Ne mettez jamais la clé dans Git."
    }
    Invoke-Python -PythonArgs @('-m', 'outils.vision.datasets', 'download-all', '--config', 'configs/datasets.yaml', '--continue-on-error')
}
function Test-HasTestSplit {
    param([string]$YamlPath)
    $value = & python -c "import sys,yaml; cfg=yaml.safe_load(open(sys.argv[1], encoding='utf-8')); print(bool(cfg.get('test')))" $YamlPath
    if ($LASTEXITCODE -ne 0) { throw "Impossible de lire le YAML : $YamlPath" }
    return ($value -eq "True")
}
function Audit-Datasets {
    $datasets = @(
        @{Yaml="data/detection/waste/data.yaml"; Name="waste"},
        @{Yaml="data/detection/fish_brackish/data.yaml"; Name="fish_brackish"},
        @{Yaml="data/detection/fish_undp/data.yaml"; Name="fish_undp"},
        @{Yaml="data/detection/fish_species/data.yaml"; Name="fish_species"}
    )
    foreach ($dataset in $datasets) {
        if (Test-Path $dataset.Yaml) {
            Invoke-Python -PythonArgs @('-m', 'outils.vision.datasets', 'validate-yolo', '--data', $dataset.Yaml)
            Invoke-Python -PythonArgs @('-m', 'outils.vision.datasets', 'audit-yolo', '--data', $dataset.Yaml, '--output', "runs/datasets/$($dataset.Name)_audit.json")
        } else { Write-Warning "Dataset non téléchargé : $($dataset.Yaml)" }
    }
    if (Test-Path "data/detection/fish_brackish/data.yaml") {
        if (-not (Test-Path "data/detection/fish_brackish_fish_only/data.yaml")) {
            Invoke-Python -PythonArgs @('-m', 'outils.vision.datasets', 'filter-yolo-classes', '--data', 'data/detection/fish_brackish/data.yaml', '--output', 'data/detection/fish_brackish_fish_only', '--classes', 'fish', 'small_fish')
        } else { Write-Warning "Dataset poissons filtré déjà présent : supprimez le dossier pour le reconstruire." }
        Invoke-Python -PythonArgs @('-m', 'outils.vision.datasets', 'audit-yolo', '--data', 'data/detection/fish_brackish_fish_only/data.yaml', '--output', 'runs/datasets/fish_brackish_fish_only_audit.json')
    }
}
function Prepare-Crops {
    Test-PathOrThrow "data/detection/waste/data.yaml" "Dataset déchets"
    if (-not (Test-Path "data/classification/ozfish_families") -and (Test-Path "data/ozfish/crops") -and (Test-Path "data/ozfish/metadata.csv")) {
        Invoke-Python -PythonArgs @('-m', 'outils.vision.datasets', 'prepare-ozfish', '--images', 'data/ozfish/crops', '--metadata', 'data/ozfish/metadata.csv', '--output', 'data/classification/ozfish_families', '--label-level', 'family', '--min-groups', '3')
    }
    if (-not (Test-Path "data/classification/ozfish_families") -and (Test-Path "data/detection/fish_species/data.yaml")) {
        if (-not (Test-Path "data/classification/fish_species_crops")) {
            Invoke-Python -PythonArgs @('-m', 'outils.vision.datasets', 'export-yolo-crops', '--data', 'data/detection/fish_species/data.yaml', '--output', 'data/classification/fish_species_crops')
        }
    }
    if (-not (Test-Path "data/classification/waste_crops")) {
        Invoke-Python -PythonArgs @('-m', 'outils.vision.datasets', 'export-yolo-crops', '--data', 'data/detection/waste/data.yaml', '--output', 'data/classification/waste_crops')
    } else { Write-Warning "Crops déchets déjà présents : supprimez le dossier pour les régénérer." }
    if (-not (Test-Path "data/classification/ozfish_families") -and -not (Test-Path "data/classification/fish_species_crops")) {
        Write-Warning "OzFish non trouvé : le classifieur poissons utilisera le dataset de familles Roboflow s'il est téléchargé."
    }
}
function Train-Detectors {
    Assert-GPU | Out-Null
    Test-PathOrThrow "data/detection/waste/data.yaml" "Dataset déchets"
    Test-PathOrThrow "data/detection/fish_brackish_fish_only/data.yaml" "Dataset poissons filtré"
    Invoke-Python -PythonArgs @('-m', 'outils.vision.train_yolo', '--data', 'data/detection/waste/data.yaml', '--weights', 'yolo11s.pt', '--imgsz', '960', '--epochs', '120', '--batch', '-1', '--workers', "$Workers", '--name', 'waste_yolo11s')
    if (Test-HasTestSplit "data/detection/waste/data.yaml") {
        Invoke-Python -PythonArgs @('-m', 'outils.vision.evaluate_yolo', '--weights', 'runs/detect/waste_yolo11s/weights/best.pt', '--data', 'data/detection/waste/data.yaml', '--split', 'test', '--imgsz', '960', '--name', 'waste_test')
    } else { Write-Warning "Pas de split test déchets : aucune métrique indépendante ne sera produite." }
    Invoke-Python -PythonArgs @('-m', 'outils.vision.train_yolo', '--data', 'data/detection/fish_brackish_fish_only/data.yaml', '--weights', 'yolo11s.pt', '--imgsz', '1024', '--epochs', '150', '--batch', '-1', '--workers', "$Workers", '--name', 'fish_yolo11s')
    if (Test-HasTestSplit "data/detection/fish_brackish_fish_only/data.yaml") {
        Invoke-Python -PythonArgs @('-m', 'outils.vision.evaluate_yolo', '--weights', 'runs/detect/fish_yolo11s/weights/best.pt', '--data', 'data/detection/fish_brackish_fish_only/data.yaml', '--split', 'test', '--imgsz', '1024', '--name', 'fish_test')
    } else { Write-Warning "Pas de split test poissons : aucune métrique indépendante ne sera produite." }
}
function Train-Classifiers {
    Assert-GPU | Out-Null
    Test-PathOrThrow "data/classification/waste_crops" "Crops de déchets"
    if (Test-Path "data/classification/ozfish_families") {
        $FishClassificationData = "data/classification/ozfish_families"
    } elseif (Test-Path "data/classification/fish_species_crops") {
        $FishClassificationData = "data/classification/fish_species_crops"
    } else {
        throw "Aucun dataset de classification poissons préparé. Téléchargez OzFish ou fish_species_detection."
    }
    Test-PathOrThrow "data/classification/waste_crops" "Crops de déchets"
    Invoke-Python -PythonArgs @('-m', 'outils.vision.train_classifier', '--data', 'data/classification/waste_crops', '--model', 'convnext_tiny', '--epochs', '40', '--batch', '32', '--imgsz', '224', '--workers', "$Workers", '--output', 'runs/classification/waste_convnext_tiny')
    Invoke-Python -PythonArgs @('-m', 'outils.vision.train_yolo_classifier', '--data', $FishClassificationData, '--weights', 'yolo11s-cls.pt', '--imgsz', '320', '--epochs', '60', '--batch', '-1', '--workers', "$Workers", '--name', 'fish_yolo11s_cls')
}
Write-Host "Vision Lab pipeline | Stage : $Stage" -ForegroundColor Cyan
switch ($Stage) {
    "check" {
        $runtime = Get-VisionRuntime
        $runtime | Format-List
        if (-not $runtime.cuda) { Write-Warning "CUDA indisponible. Corrigez l'installation avant entraînement." }
    }
    "download" { Download-Datasets }
    "audit" { Audit-Datasets }
    "prepare" { Prepare-Crops }
    "train-detection" { Train-Detectors }
    "train-classification" { Train-Classifiers }
    "all" {
        Assert-GPU | Out-Null
        Download-Datasets
        Audit-Datasets
        Prepare-Crops
        Train-Detectors
        Train-Classifiers
    }
}
Write-Host ([Environment]::NewLine + "Étape '$Stage' terminée.") -ForegroundColor Green
