#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export PROJECT4_RUNTIME=${PROJECT4_RUNTIME:?Set PROJECT4_RUNTIME to the existing Project 3 runtime directory.}
account=${PROJECT4_ACCOUNT:?Set PROJECT4_ACCOUNT to your Slurm account.}
partition=${PROJECT4_PARTITION:-l40-gpu}
export PROJECT4_LLM_BACKEND=${PROJECT4_LLM_BACKEND:-api}
case "$PROJECT4_LLM_BACKEND" in
  api) [[ -n ${OPENAI_API_KEY:-} ]] || { echo 'Set OPENAI_API_KEY in this shell first.' >&2; exit 2; } ;;
  codex) command -v codex >/dev/null || { echo 'An authenticated Codex CLI is required.' >&2; exit 2; } ;;
  *) echo 'PROJECT4_LLM_BACKEND must be api or codex.' >&2; exit 2 ;;
esac
[[ -x "$PROJECT4_RUNTIME/.longleaf-env/bin/python" && -f "$PROJECT4_RUNTIME/data/pbmc/counts.h5" 
   && -d "$PROJECT4_RUNTIME/data/stimage/Visium" ]] || {
  echo 'The Project 3 runtime must contain its Python environment, PBMC counts, and staged DLPFC Visium files.' >&2
  exit 2
}
if [[ ${1:-} == --check ]]; then
  echo 'Runtime, inputs and backend configuration found. No jobs submitted.'
  exit 0
fi
[[ $# == 0 ]] || { echo 'Usage: bash longleaf/submit.sh [--check]' >&2; exit 2; }
mkdir -p logs
flags=(--parsable --account="$account" --partition="$partition" --gres=gpu:1 --ntasks=1
       --cpus-per-task="${PROJECT4_THREADS:-4}" --mem="${PROJECT4_MEMORY:-48G}" --export=ALL)
if [[ -n ${PROJECT4_QOS:-} ]]; then flags+=(--qos="$PROJECT4_QOS"); fi
for dataset in pbmc stimage; do
  ledger="logs/project4-$dataset-job.id"
  if [[ -s "$ledger" ]]; then
    printf '%s %s (existing submission)\n' "$dataset" "$(cat "$ledger")"
  else
    job=$(sbatch "${flags[@]}" --time="${PROJECT4_WALLTIME:-02:00:00}" --job-name="p4-$dataset" \
           --output="logs/project4-$dataset-%j.log" longleaf/job.sh "$dataset")
    printf '%s\n' "$job" > "$ledger"
    printf '%s %s\n' "$dataset" "$job"
  fi
done
