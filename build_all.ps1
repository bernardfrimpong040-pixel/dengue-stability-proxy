# build_all.ps1 -- rebuild the paper, supplement, response and cover letter, then run the checks.
#
# How to run (from any folder):
#   powershell -ExecutionPolicy Bypass -File "C:\Users\Bernard Frimpong\Desktop\PUBLICATIONS ARTICLES\dengue_stability\build_all.ps1"
# "-ExecutionPolicy Bypass" applies to this one run only; it does not change your system settings.
#
# What it does, in order, and it STOPS with a plain message at the first problem:
#   1. checks that every file it needs is present (so an old or partial folder is caught at once);
#   2. checks that python, pdflatex and bibtex can be found;
#   3. makes sure Python can read PDFs (installs pypdf if neither pdftotext nor pypdf is available);
#   4. compiles supplement and manuscript in the order their cross-references need
#      (pdflatex, bibtex, pdflatex, pdflatex), then the response and the cover letter;
#      -interaction=nonstopmode -halt-on-error means LaTeX never waits for you to type anything;
#   5. runs scripts\m_check_manuscript.py, which must end with "ALL CHECKS PASSED".
# No MATLAB is used.

# "Continue": a program writing a harmless warning to stderr must not abort the script;
# every step checks its own exit code instead.
$ErrorActionPreference = "Continue"
$root = $PSScriptRoot
Set-Location $root

function Fail($msg) { Write-Host ""; Write-Host "STOP: $msg" -ForegroundColor Red; exit 1 }

# ---- 1. required files ---------------------------------------------------------------------
$need = @(
  "papers\ms_manuscript.tex", "papers\ms_supplement.tex",
  "papers\ms_preamble.tex", "papers\ms_references.bib",
  "papers\tables\s12g_numbers.tex", "papers\tables\s12_het_table.tex",
  "images\fig1_estimator.png", "images\figS2_causal.png",
  "scripts\m_check_manuscript.py"
)
foreach ($f in $need) {
  if (-not (Test-Path (Join-Path $root $f))) { Fail "missing $f -- unzip the latest zip into $root first" }
}
Write-Host "1. all required files present"

# ---- 2. programs ---------------------------------------------------------------------------
foreach ($p in @("python", "pdflatex", "bibtex")) {
  if (-not (Get-Command $p -ErrorAction SilentlyContinue)) { Fail "'$p' was not found on PATH" }
}
Write-Host "2. python, pdflatex and bibtex found"

# ---- 3. PDF reader for the checker ---------------------------------------------------------
if (-not (Get-Command pdftotext -ErrorAction SilentlyContinue)) {
  python -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('pypdf') else 1)"
  if ($LASTEXITCODE -ne 0) {
    Write-Host "   installing pypdf (needed to read the PDFs in the checks)"
    python -m pip install --quiet pypdf
    if ($LASTEXITCODE -ne 0) { Fail "could not install pypdf; run: python -m pip install pypdf" }
  }
}
Write-Host "3. PDF reader available"

# ---- 4. compile ----------------------------------------------------------------------------
# A PDF that is open in a viewer is locked by Windows, and pdflatex then cannot write it.
# Check every output PDF first, so the message names the file to close.
foreach ($doc in @("ms_supplement", "ms_manuscript", "ms_response_reviews", "ms_cover_letter")) {
  $pdf = Join-Path $root "papers\$doc.pdf"
  if (Test-Path $pdf) {
    try { $fs = [System.IO.File]::Open($pdf, 'Open', 'ReadWrite', 'None'); $fs.Close() }
    catch { Fail "papers\$doc.pdf is open in another program (probably your PDF viewer). Close it and run again." }
  }
}
Set-Location (Join-Path $root "papers")
function Tex($name) {
  Write-Host "   pdflatex $name"
  pdflatex -interaction=nonstopmode -halt-on-error "$name.tex" | Out-Null
  if ($LASTEXITCODE -ne 0) { Fail "pdflatex failed on $name.tex -- see papers\$name.log (search for a line starting with '!')" }
}
function Bib($name) {
  Write-Host "   bibtex $name"
  bibtex $name | Out-Null
  # bibtex exits 1 for warnings and 2 or more for errors
  if ($LASTEXITCODE -ge 2) { Fail "bibtex failed on $name -- see papers\$name.blg" }
}
Tex "ms_supplement"; Tex "ms_manuscript"
Bib "ms_supplement"; Bib "ms_manuscript"
Tex "ms_supplement"; Tex "ms_manuscript"
Tex "ms_supplement"; Tex "ms_manuscript"
# the internal review record is kept privately and may be absent from a public copy
if (Test-Path "ms_response_reviews.tex") { Tex "ms_response_reviews"; Tex "ms_response_reviews" }
# the cover letter is a submission file kept privately and may be absent from a public copy
if (Test-Path "ms_cover_letter.tex") { Tex "ms_cover_letter" }
Write-Host "4. all documents compiled"

# ---- 5. checks -----------------------------------------------------------------------------
Set-Location $root
python scripts\m_check_manuscript.py
if ($LASTEXITCODE -ne 0) { Fail "m_check_manuscript.py reported a problem (message above)" }
Write-Host ""
Write-Host "DONE: PDFs are in $root\papers" -ForegroundColor Green
