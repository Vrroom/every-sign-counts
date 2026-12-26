#!/usr/bin/env bash
#
# Usage:
#   bash scripts/download.sh --root /data/every-sign-counts-root
#
# What lands under the root:
#   every-sign-counts/                          the dataset, from Hugging Face
#   runs/                                       our four finetuned checkpoints, from Hugging Face
#   metadata/                                   the class list and the sublocalization file, from Hugging Face
#   dw_pose/                                    keypoints of the ISL-Spot videos, from Hugging Face
#   checkpoints/video-swin-s.pth                the pretrained Video Swin, from its authors
#   checkpoints/SignMatch/signmatch_rgb_v1.pt   the pretrained SignMatch, from its authors

set -euo pipefail

DATASET_REPO="sc0072/every-sign-counts"
MODELS_REPO="sc0072/every-sign-counts-models"
VIDEO_SWIN_URL="https://www.robots.ox.ac.uk/~vgg/research/transpeller/video-swin-s.pth"
SIGNMATCH_URL="https://github.com/ryanwongsa/signmatch/releases/download/v1.0.0/signmatch_rgb_v1.pt"

if [ "${1:-}" != "--root" ] || [ -z "${2:-}" ]; then
  echo "(download): usage: bash scripts/download.sh --root DIR" >&2
  exit 1
fi

ROOT="$2"
VIDEO_SWIN="$ROOT/checkpoints/video-swin-s.pth"
SIGNMATCH="$ROOT/checkpoints/SignMatch/signmatch_rgb_v1.pt"
mkdir -p "$ROOT/checkpoints/SignMatch"

hf download "$DATASET_REPO" --repo-type dataset --local-dir "$ROOT/every-sign-counts"
hf download "$MODELS_REPO" --local-dir "$ROOT"

[ -f "$VIDEO_SWIN" ] || curl --fail --location --output "$VIDEO_SWIN" "$VIDEO_SWIN_URL"
[ -f "$SIGNMATCH" ] || curl --fail --location --output "$SIGNMATCH" "$SIGNMATCH_URL"

sha256sum --check <<EOF
66cc040141aa4796ffc08bc00e80ee3869011d4af0965a53d8fe67fcac195ee0  $VIDEO_SWIN
1f7566411c20f655dc8d8b84b9634c134b57bb790613dac10e4dcd9073759ab3  $SIGNMATCH
EOF

echo "(download): done. Before running an evaluation: export ISL_ROOT=$ROOT"
