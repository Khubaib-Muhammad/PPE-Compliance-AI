<#
.SYNOPSIS
    Audit PPE-Compliance-AI before submission without deleting data or weights.
.DESCRIPTION
    Default: read-only Git audit. -ApplyIgnoreRules appends project-specific
    privacy and artifact rules to the existing .gitignore if not already present.
    The script never deletes files, unstages, untracks, commits, or pushes.
    Review the output and manually decide what should be included in Git.
#>
param(
    [switch]$ApplyIgnoreRules
)

$ErrorActionPreference = "Stop"

$root = (git rev-parse --show-toplevel 2>$null)
if ($LASTEXITCODE -ne 0 -or -not $root) {
    throw "Run this from inside the PPE-Compliance-AI Git repository."
}
Set-Location -LiteralPath $root
if (-not (Test-Path -LiteralPath "dashboard/app.py") -or
    -not (Test-Path -LiteralPath "src")) {
    throw "This does not look like the expected PPE-Compliance-AI project."
}

$rules = @(
    "# PPE-Compliance-AI submission hygiene"
    ".venv/"
    "venv/"
    "env/"
    "__pycache__/"
    "*.py[cod]"
    ".pytest_cache/"
    ".mypy_cache/"
    ".ipynb_checkpoints/"
    ".env"
    ".env.*"
    "!.env.example"
    "*.key"
    "*.pem"
    "data/"
    "models/"
    "outputs/"
    "assets/videos/"
    "assets/images/"
    "runs/"
    "*.pt"
    "*.pth"
    "*.onnx"
    "*.engine"
    "*.safetensors"
    "*.mp4"
    "*.avi"
    "*.mov"
    "*.mkv"
    "*.zip"
    "*.sqlite"
    "*.sqlite3"
    "*.db"
    "*.log"
    "*.tmp"
    "*.bak"
    "# Frame-level and per-object diagnostics (keep aggregate summaries)"
    "results/tracking/*.csv"
    "results/optimization/optimized_tracking/*.csv"
    "results/violations/danger_zone/*.csv"
    "results/violations/temporal/*.csv"
    "!results/violations/temporal/persistence_sensitivity.csv"
    "results/violations/privacy/*alerts.csv"
    "results/detection/size_stratified/*_validation_predictions.csv"
    "results/detection/spatial_association/ppe_association_decisions.csv"
    "results/detection/spatial_association/worker_status_predictions.csv"
    "results/detection/spatial_association/matched_worker_proxy_comparison.csv"
    "results/detection/spatial_association/manual_validation/ownership_review_joined.csv"
    "results/detection/spatial_association/manual_validation/ownership_errors.csv"
    "results/detection/spatial_association/manual_validation/excluded_uncertain.csv"
    "results/detection/*/validation_plots/"
    "visualizations/**/*sample*.png"
    "visualizations/**/*review*.png"
    "visualizations/**/*gallery*.png"
    "visualizations/**/*cases*.png"
    "visualizations/**/*batch*.jpg"
    "visualizations/**/*trajectories*.png"
    "visualizations/**/*footpoints*.png"
    "dashboard/app(*).py"
)

Write-Host "`n=== PROJECT ROOT ===" -ForegroundColor Cyan
Write-Host $root
if ($ApplyIgnoreRules) {
    $existing = if (Test-Path -LiteralPath ".gitignore") { @(Get-Content -LiteralPath ".gitignore") } else { @() }
    $missing = @($rules | Where-Object { $_ -notin $existing })
    if ($missing.Count -gt 0) {
        Add-Content -LiteralPath ".gitignore" -Encoding ascii -Value (@("") + $missing)
        Write-Host "Added $($missing.Count) missing ignore lines. Existing rules preserved." -ForegroundColor Green
    } else {
        Write-Host "Ignore rules already present." -ForegroundColor Green
    }
} else {
    Write-Host "Audit only. Use -ApplyIgnoreRules to append recommended ignore rules."
}

Write-Host "`n=== WORKING TREE ===" -ForegroundColor Cyan
git status --short
Write-Host "`n=== STAGED DIFF SUMMARY ===" -ForegroundColor Cyan
git diff --cached --stat

Write-Host "`n=== ALREADY-TRACKED FILES MATCHING IGNORE RULES ===" -ForegroundColor Cyan
$ignoredTracked = @(git ls-files -ci --exclude-standard)
if ($ignoredTracked.Count -eq 0) {
    Write-Host "None found." -ForegroundColor Green
} else {
    $ignoredTracked | ForEach-Object { Write-Host $_ -ForegroundColor Yellow }
    Write-Host "Review these files. .gitignore alone does NOT untrack them." -ForegroundColor Yellow
}

Write-Host "`n=== TRACKED OR UNTRACKED NON-IGNORED FILES >= 20 MiB ===" -ForegroundColor Cyan
$candidates = @(git -c core.quotePath=false ls-files --cached --others --exclude-standard | Sort-Object -Unique)
$large = @(
    foreach ($relative in $candidates) {
        if (Test-Path -LiteralPath $relative -PathType Leaf) {
            $item = Get-Item -LiteralPath $relative
            if ($item.Length -ge 20MB) {
                [PSCustomObject]@{ Path = $relative; MiB = [math]::Round($item.Length / 1MB, 2) }
            }
        }
    }
)
if ($large.Count) { $large | Sort-Object MiB -Descending | Format-Table -AutoSize }
else { Write-Host "None found." -ForegroundColor Green }

Write-Host "`n=== LOCAL DEMO ARTIFACTS (NOT DELETED) ===" -ForegroundColor Cyan
$needed = @(
    "README.md",
    "dashboard/app.py",
    "results/detection/E01/best.pt",
    "results/detection/E01/checkpoint_metadata.json",
    "results/detection/E02/best.pt",
    "results/detection/E02/checkpoint_metadata.json",
    "results/optimization/selected_model.json",
    "results/optimization/optimized_tracking/tracking_summary.json",
    "results/optimization/optimized_tracking/worker_observations.csv",
    "results/optimization/optimized_tracking/frame_metrics.csv",
    "results/tracking/tracking_summary.json",
    "results/detection/final_evaluation/final_evaluation_summary.json",
    "assets/videos/construction_test_01.mp4"
)
foreach ($path in $needed) {
    if (Test-Path -LiteralPath $path -PathType Leaf) {
        Write-Host "[FOUND]   $path" -ForegroundColor Green
    } else {
        Write-Host "[MISSING] $path" -ForegroundColor Yellow
    }
}

Write-Host "`n=== DUPLICATE DASHBOARD FILENAMES (REVIEW ONLY) ===" -ForegroundColor Cyan
Get-ChildItem -LiteralPath "dashboard" -File |
    Where-Object { $_.Name -match '^app\(\d+\)\.py$' } |
    Select-Object Name, Length, LastWriteTime |
    Format-Table -AutoSize

Write-Host "`n=== NEXT STEPS ===" -ForegroundColor Cyan
Write-Host "1. Review notebook outputs, visualizations, manifests, config files, and logs for private imagery/paths/credentials."
Write-Host "2. For confirmed tracked private/heavy files only, use: git rm --cached -- <exact-file-path>"
Write-Host "3. Review git status and git diff --cached --stat before committing."
Write-Host "4. Do not push any sensitive material. This audit does not inspect historic Git objects."
Write-Host "`nAudit complete. No files deleted, staged, untracked, committed or pushed."
