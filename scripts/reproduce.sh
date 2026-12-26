#!/usr/bin/env bash
#
# Usage, from the repository root:
#   bash scripts/reproduce.sh --outdir results
#
# Runs all ten evaluations on one GPU. Each writes its JSON file into the outdir.
# The two islr_islspot runs also write <name>_metrics.json, which holds their accuracies.
# An evaluation whose JSON file already exists is skipped.
# Needs ISL_ROOT set to the folder that scripts/download.sh downloaded into.

set -euo pipefail

if [ "${1:-}" != "--outdir" ] || [ -z "${2:-}" ]; then
  echo "(reproduce): usage: bash scripts/reproduce.sh --outdir DIR" >&2
  exit 1
fi

OUT="$2"
SWIN_CLASSIFIER="$ISL_ROOT/runs/t03_corpus_swin_full_finetune_raw"
SIGNMATCH_CLASSIFIER="$ISL_ROOT/runs/t03_corpus_signmatch_full_finetune_raw"
SWIN_PAIR_MODEL="$ISL_ROOT/runs/t01_swin_p100_phase6"
SIGNMATCH_PAIR_MODEL="$ISL_ROOT/runs/t01_signmatch_p100_phase6"
mkdir -p "$OUT"

[ -f "$OUT/islr_islspot_swin.json" ]      || python -m evaluation.islr_islspot --run_dir "$SWIN_CLASSIFIER" --out_json "$OUT/islr_islspot_swin.json"
[ -f "$OUT/islr_islspot_signmatch.json" ] || python -m evaluation.islr_islspot --run_dir "$SIGNMATCH_CLASSIFIER" --out_json "$OUT/islr_islspot_signmatch.json"

[ -f "$OUT/isllive_swin.json" ]      || python -m evaluation.isllive --task recognition --run_dir "$SWIN_CLASSIFIER" --out_json "$OUT/isllive_swin.json"
[ -f "$OUT/isllive_signmatch.json" ] || python -m evaluation.isllive --task recognition --run_dir "$SIGNMATCH_CLASSIFIER" --out_json "$OUT/isllive_signmatch.json"

[ -f "$OUT/cslr_swin.json" ]      || python -m evaluation.cslr --run_dir "$SWIN_CLASSIFIER" --out_json "$OUT/cslr_swin.json"
[ -f "$OUT/cslr_signmatch.json" ] || python -m evaluation.cslr --run_dir "$SIGNMATCH_CLASSIFIER" --out_json "$OUT/cslr_signmatch.json"

[ -f "$OUT/spotting_swin_pretrained.json" ]      || python -m evaluation.dense_gloss --baseline swin_cosine --out_json "$OUT/spotting_swin_pretrained.json"
[ -f "$OUT/spotting_signmatch_pretrained.json" ] || python -m evaluation.dense_gloss --baseline signmatch_cosine --out_json "$OUT/spotting_signmatch_pretrained.json"
[ -f "$OUT/spotting_swin_finetuned.json" ]       || python -m evaluation.dense_gloss --expt_dir "$SWIN_PAIR_MODEL" --out_json "$OUT/spotting_swin_finetuned.json"
[ -f "$OUT/spotting_signmatch_finetuned.json" ]  || python -m evaluation.dense_gloss --expt_dir "$SIGNMATCH_PAIR_MODEL" --out_json "$OUT/spotting_signmatch_finetuned.json"
