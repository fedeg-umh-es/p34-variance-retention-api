#!/usr/bin/env bash
# Wrapper: search for prediction data and run make_manuscript_figures.py.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_SCRIPT="${SCRIPT_DIR}/make_manuscript_figures.py"
FIGURES_DIR="${REPO_ROOT}/figures"
REPORT_FILE="${FIGURES_DIR}/episode_trace_missing_data_report.txt"

SEARCH_DIRS=("data" "results" "outputs" "artifacts" "evaluation")
EXTENSIONS=("csv" "parquet" "pq" "feather")
KEYWORDS=("forecast" "prediction" "rolling" "eval" "horizon")

# ---------------------------------------------------------------------------
# 1. Verify Python script exists
# ---------------------------------------------------------------------------
if [[ ! -f "${PYTHON_SCRIPT}" ]]; then
    echo "ERROR: ${PYTHON_SCRIPT} does not exist." >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# 2. Search for candidate prediction files
# ---------------------------------------------------------------------------
candidates=()

for dir in "${SEARCH_DIRS[@]}"; do
    target="${REPO_ROOT}/${dir}"
    [[ -d "${target}" ]] || continue
    for ext in "${EXTENSIONS[@]}"; do
        while IFS= read -r -d '' filepath; do
            filename="$(basename "${filepath}")"
            stem="${filename%.*}"
            stem_lower="${stem,,}"
            for kw in "${KEYWORDS[@]}"; do
                if [[ "${stem_lower}" == *"${kw}"* ]]; then
                    candidates+=("${filepath}")
                    break
                fi
            done
        done < <(find "${target}" -type f -name "*.${ext}" -print0 2>/dev/null)
    done
done

# ---------------------------------------------------------------------------
# 3a. No candidates found → write report and print summary
# ---------------------------------------------------------------------------
if [[ ${#candidates[@]} -eq 0 ]]; then
    mkdir -p "${FIGURES_DIR}"
    cat > "${REPORT_FILE}" <<'REPORT'
MISSING DATA REPORT – PM10 Variance-Retention Manuscript
=========================================================

Searched directories:
  data/
  results/
  outputs/
  artifacts/
  evaluation/

File extensions searched: .csv  .parquet  .pq  .feather
Filename keywords searched: forecast  prediction  rolling  eval  horizon

Result: No candidate forecast/prediction files found.

Required columns for episode trace figure:
  Time column       : timestamp | datetime | date | time
  Observed column   : observed  | y_true   | obs  | target
  LightGBM pred     : lightgbm  (or lgbm / lgb)
  SARIMA pred       : sarima    (or sarimax / arima)
  Persistence pred  : persistence (or naive)
  Horizon column    : horizon
REPORT

    echo ""
    echo "CREATED_FIGURES:"
    for candidate_fig in \
        "${FIGURES_DIR}/fig_rolling_origin_design.pdf" \
        "${FIGURES_DIR}/fig_rolling_origin_design.png"; do
        if [[ -f "${candidate_fig}" ]]; then
            echo "  - $(basename "${candidate_fig}")"
        fi
    done

    echo "MISSING:"
    echo "  - figures/episode_trace_missing_data_report.txt"
    echo ""
    echo "Report written to: ${REPORT_FILE}"
    exit 0
fi

# ---------------------------------------------------------------------------
# 3b. Candidates found → run Python figure script
# ---------------------------------------------------------------------------
echo "Found ${#candidates[@]} candidate file(s):"
for f in "${candidates[@]}"; do
    echo "  ${f}"
done
echo ""

# Check for matplotlib before running
if ! python3 -c "import matplotlib" 2>/dev/null; then
    echo "ERROR: matplotlib is not installed." >&2
    echo "" >&2
    echo "Install it with:" >&2
    echo "  python3 -m venv .venv" >&2
    echo "  source .venv/bin/activate" >&2
    echo "  pip install -U pip" >&2
    echo "  pip install matplotlib pandas pyarrow" >&2
    exit 1
fi

python3 "${PYTHON_SCRIPT}"

echo ""
echo "Output files in figures/:"
if [[ -d "${FIGURES_DIR}" ]]; then
    find "${FIGURES_DIR}" -maxdepth 1 -type f | sort | while read -r f; do
        echo "  $(basename "${f}")"
    done
else
    echo "  (figures/ directory not found)"
fi
