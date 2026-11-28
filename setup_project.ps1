$ProjectRoot = "."

# 1. Création des répertoires
$Directories = @(
    "$ProjectRoot/configs",
    "$ProjectRoot/data/raw",
    "$ProjectRoot/data/processed",
    "$ProjectRoot/data/embeddings",
    "$ProjectRoot/src/task1_multimodal",
    "$ProjectRoot/src/task2_ctr",
    "$ProjectRoot/src/utils",
    "$ProjectRoot/scripts",
    "$ProjectRoot/notebooks"
)

foreach ($Dir in $Directories) {
    New-Item -ItemType Directory -Path $Dir -Force | Out-Null
}

# 2. Création des fichiers sources et configurations
$Files = @(
    "$ProjectRoot/configs/task1_encoder.yaml",
    "$ProjectRoot/configs/task2_ctr.yaml",
    "$ProjectRoot/data/raw/.gitkeep",
    "$ProjectRoot/data/processed/.gitkeep",
    "$ProjectRoot/data/embeddings/.gitkeep",
    "$ProjectRoot/src/__init__.py",
    "$ProjectRoot/src/task1_multimodal/__init__.py",
    "$ProjectRoot/src/task1_multimodal/dataset.py",
    "$ProjectRoot/src/task1_multimodal/backbones.py",
    "$ProjectRoot/src/task1_multimodal/fusion.py",
    "$ProjectRoot/src/task1_multimodal/alignment_loss.py",
    "$ProjectRoot/src/task1_multimodal/train_encoder.py",
    "$ProjectRoot/src/task1_multimodal/extract_embeddings.py",
    "$ProjectRoot/src/task2_ctr/__init__.py",
    "$ProjectRoot/src/task2_ctr/feature_eng.py",
    "$ProjectRoot/src/task2_ctr/ctr_models.py",
    "$ProjectRoot/src/task2_ctr/train_ctr.py",
    "$ProjectRoot/src/task2_ctr/ensemble.py",
    "$ProjectRoot/src/utils/__init__.py",
    "$ProjectRoot/src/utils/metrics.py",
    "$ProjectRoot/src/utils/sanity_checks.py",
    "$ProjectRoot/scripts/run_stage1.ps1",
    "$ProjectRoot/scripts/run_stage2.ps1",
    "$ProjectRoot/scripts/verify_submission.py",
    "$ProjectRoot/requirements.txt"
)

foreach ($File in $Files) {
    if (-not (Test-Path $File)) {
        New-Item -ItemType File -Path $File -Force | Out-Null
    }
}

# 3. Initialisation d'un notebook Jupyter valide (JSON)
$NotebookPath = "$ProjectRoot/notebooks/01_eda_and_collapse.ipynb"
if (-not (Test-Path $NotebookPath)) {
    @'
{
 "cells": [],
 "metadata": {},
 "nbformat": 4,
 "nbformat_minor": 5
}
'@ | Set-Content -Path $NotebookPath -Encoding UTF8
}

# 4. Initialisation du README.md et du .gitignore
@"
# Multimodal CTR Cascade (Task 1 & Task 2)

Architecture découplée en cascade : extraction d'embeddings multimodaux (128-d) et prédiction CTR.
"@ | Set-Content -Path "$ProjectRoot/README.md" -Encoding UTF8

@"
__pycache__/
*.py[cod]
.venv/
venv/
data/raw/*
!data/raw/.gitkeep
data/processed/*
!data/processed/.gitkeep
data/embeddings/*.npy
"@ | Set-Content -Path "$ProjectRoot/.gitignore" -Encoding UTF8

Write-Host "Structure du projet '$ProjectRoot' créée avec succès." -ForegroundColor Green