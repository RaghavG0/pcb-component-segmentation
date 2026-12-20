#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=CSF425_2026_13
OUT="$(cd "$(dirname "${1:-../x}")" && pwd)/$(basename "${1:-../${NAME}_Assignment-I.zip}")"
required=(README.md config.yml data_mapping.json src/classification src/segmentation scripts results/classification results/segmentation
          checkpoints/best_classification.ckpt checkpoints/best_segment.ckpt run_classification.sh run_segmentation.sh
          inference_classification.py inference_segmentation.py results/classification/classification_stats.json results/segmentation/segmentation_stats.json)
for f in "${required[@]}"; do [ -e "$f" ] || { echo "MISSING: $f" >&2; exit 1; }; done
python -c "import json; [json.load(open(p)) for p in ('results/classification/classification_stats.json','results/segmentation/segmentation_stats.json','data_mapping.json')]"
if git ls-files | grep -qiE 'csisdl_|\.pem$|id_rsa|id_ed25519'; then echo "private key tracked!" >&2; exit 1; fi
TMP=$(mktemp -d)
git archive --format=tar --prefix="$NAME/" HEAD | tar -x -C "$TMP"
find "$TMP/$NAME" \( -name .gitignore -o -name .gitattributes -o -name .gitkeep \) -delete
rm -f "$OUT"
python -c "import shutil,sys; shutil.make_archive(sys.argv[1], 'zip', sys.argv[2], sys.argv[3])" "${OUT%.zip}" "$TMP" "$NAME"
rm -rf "$TMP"
ls -la "$OUT"
