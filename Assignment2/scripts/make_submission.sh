#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=CSF425_2026_13
OUT="$(cd "$(dirname "${1:-../../x}")" && pwd)/$(basename "${1:-../../${NAME}_Assignment-II.zip}")"
required=(README.md config.yml data_mapping.json src/semantic src/instance scripts results/semantic results/instance results/plots
          checkpoints/best_semantic.ckpt checkpoints/best_instance.ckpt run_semantic.sh run_instance.sh
          inference_semantic.py inference_instance.py results/semantic/semantic_stats.json results/instance/instance_stats.json
          results/semantic/run_manifest.json results/instance/run_manifest.json samples)
for f in "${required[@]}"; do [ -e "$f" ] || { echo "MISSING: $f" >&2; exit 1; }; done
python -c "import json; [json.load(open(p)) for p in ('results/semantic/semantic_stats.json','results/instance/instance_stats.json','data_mapping.json')]"
for b in $(python -c "import json; print(' '.join(b['board_id'] for b in json.load(open('results/instance/run_manifest.json'))['boards']))"); do
  for s in rgb overlay black_masks gradcam; do
    [ -e "results/semantic/${b}_$s.png" ] || { echo "MISSING: results/semantic/${b}_$s.png" >&2; exit 1; }
    [ -e "results/instance/${b}_$s.png" ] || { echo "MISSING: results/instance/${b}_$s.png" >&2; exit 1; }
  done
  [ -e "results/instance/${b}_instances.json" ] || { echo "MISSING: results/instance/${b}_instances.json" >&2; exit 1; }
done
cd ..
if git ls-files | grep -qiE 'csisdl_|\.pem$|id_rsa|id_ed25519'; then echo "private key tracked!" >&2; exit 1; fi
if [ -n "$(git status --porcelain --untracked-files=no -- README.md Assignment1 Assignment2)" ]; then echo "uncommitted changes, commit first" >&2; exit 1; fi
TMP=$(mktemp -d)
git archive --format=tar --prefix="$NAME/" HEAD README.md Assignment1 Assignment2 | tar -x -C "$TMP"
find "$TMP/$NAME" \( -name .gitignore -o -name .gitattributes -o -name .gitkeep \) -delete
rm -f "$OUT"
python -c "import shutil,sys; shutil.make_archive(sys.argv[1], 'zip', sys.argv[2], sys.argv[3])" "${OUT%.zip}" "$TMP" "$NAME"
rm -rf "$TMP"
ls -la "$OUT"
