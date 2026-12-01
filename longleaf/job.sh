#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Run this through the Project 4 submission script.}"
dataset=${1:?Pass pbmc or stimage.}
runtime=${PROJECT4_RUNTIME:?Set PROJECT4_RUNTIME to the existing Project 3 runtime.}
if type module >/dev/null 2>&1; then
  module load "${PROJECT4_PYTHON_MODULE:-python/3.12.4}"
fi
export PATH="$runtime/.longleaf-env/bin:$PATH"
export HF_HOME="$runtime/.cache/huggingface"
export MPLCONFIGDIR="$runtime/.cache/matplotlib"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONPATH="${PROJECT4_REPORT_DEPS:-$PWD/.report-deps}${PYTHONPATH:+:$PYTHONPATH}"
output="${PROJECT4_RUNS:-$PWD/runs}/$dataset-${SLURM_JOB_ID:?}" 
case "$dataset" in
  pbmc)
    goal='Predict RNA expression from paired ATAC profiles and evaluate ATAC-only prediction of RNA-reference cell types.'
    extra=(--pbmc-donors 1 --require-task expression_prediction --require-task cell_type_prediction) ;;
  stimage)
    goal='Predict RNA expression using only histology and assess spatial region clustering using a joint representation of histology and measured RNA.'
    extra=(--image-cache "$runtime/data/clip_cache" --require-task expression_prediction --require-task spatial_clustering) ;;
  *) echo "Unknown dataset: $dataset" >&2; exit 2 ;;
esac
printf 'Run output: %s\n' "$output"
exec "$runtime/.longleaf-env/bin/python" -m project4 --data "$runtime/data/$dataset" --goal "$goal" \
  --out "$output" --native-root "$runtime/vendor" --device cuda --threads "$OMP_NUM_THREADS" \
  --llm-backend "${PROJECT4_LLM_BACKEND:-api}" --paper-cache "$PWD/.cache/literature" "${extra[@]}"
