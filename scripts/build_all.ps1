# Rebuild every Kaikau SOYA artefact from the raw inputs (run from the project root).
#   .\scripts\build_all.ps1               full rebuild (needs data\raw\*.pdf for the price pipeline)
#   .\scripts\build_all.ps1 -SkipPrices   only research registry + RAG index
param([switch]$SkipPrices, [switch]$SkipResearch, [string]$Python = "python")
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
Push-Location backend
try {
    if (-not $SkipPrices) {
        if (-not (Test-Path ..\data\raw\*.pdf)) { Write-Warning "No PDFs in data\raw — skipping price pipeline (processed CSVs are used as shipped)." }
        else {
            & $Python -m ml.preprocessing.build_dataset
            & $Python -m ml.evaluation.eda
            & $Python -m ml.models.benchmark          # ~15 min walk-forward benchmark
            & $Python -m ml.forecasting.train_final
            & $Python -m ml.evaluation.model_report
        }
    }
    if (-not $SkipResearch) {
        & $Python -m research.crawlers.europepmc_collector --pages 2
        & $Python -m research.crawlers.openalex_collector   # optional; set OPENALEX_API_KEY
        & $Python -m research.quality_control.qc --crossref-sample 400
    }
    & $Python -m rag.retrieval.engine --build
    & $Python -m tests.eval_questions
    & $Python -m pytest tests -q
} finally { Pop-Location }
