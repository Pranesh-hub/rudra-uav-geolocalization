#!/usr/bin/env bash
# The private Kaggle dataset for notebooks/kaggle/rudra_v5.ipynb: dist/kaggle_rudra_v5/ (flat: Kaggle's CLI skips sub-folders).
#   code zip   git archive of HEAD (tracked files only; the tree must be clean) + KAGGLE_SOURCE.txt (branch @ commit)
#   models     the model files of the Jetson run f0c293 (rudra_v4_final_opt), copied from the Jetson's models/ into $MODELS:
#              gate.joblib/json, gate2.joblib, gate_v7.joblib (839c17ef), xoftr.ckpt, the ONNX of DINOv2 and of the three XoFTR parts
#              (xoftr_fine.onnx 03f8df: the Jetson's export), W_all.npz (clean Tungsten 932a7744)
#   DEM        data/processed/dem/pokhran_glo30_utm.tif (geometry.dem of rudra_v5)
#   kit        data/high_altitude_kit/metadata.csv (seed-0 search centres) + data/processed/high_altitude_meta.parquet
#   SHA256SUMS, dataset-metadata.json (private by default; id = <KAGGLE_USER>/interiit-rudra-v5)
#
#   bash scripts/kaggle/make_rudra_v5_bundle.sh <kaggle user> [models dir, default data/models_jetson_f0c293]
#   uvx --with six --from kaggle kaggle datasets create -p dist/kaggle_rudra_v5            # first time (private)
#   uvx --with six --from kaggle kaggle datasets version -p dist/kaggle_rudra_v5 -m "..."  # later
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
USER_ID=${1:?usage: make_rudra_v5_bundle.sh <kaggle user> [models dir]}
MODELS=${2:-data/models_jetson_f0c293}
DS=interiit-rudra-v5
if ! git diff --quiet HEAD; then
  echo "refusing: uncommitted changes to tracked files (the zip must be one commit)" >&2
  exit 1
fi
OUT=dist/kaggle_rudra_v5
rm -rf "$OUT"
mkdir -p "$OUT"
REV="$(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse HEAD)"
ZIP="$OUT/interiit15.0_rudra_v5_$(git rev-parse --short HEAD).zip"
if git ls-files | grep -Ei '(^|/)(credentials|\.env|kaggle\.json|access_token)|secret|token\.' ; then
  echo "refusing: a tracked file looks like a credential (above)" >&2
  exit 1
fi
git archive --format=zip --prefix=interiit15.0/ -o "$ZIP" HEAD
TMP=$(mktemp -d -p "$OUT")
mkdir -p "$TMP/interiit15.0"
echo "$REV" > "$TMP/interiit15.0/KAGGLE_SOURCE.txt"
(cd "$TMP" && zip -q "../$(basename "$ZIP")" interiit15.0/KAGGLE_SOURCE.txt)
rm -rf "$TMP"

for f in gate.joblib gate.json gate2.joblib gate_v7.joblib xoftr.ckpt dinov2_blocks.onnx xoftr_backbone.onnx xoftr_coarse.onnx xoftr_fine.onnx; do
  cp -L "$MODELS/$f" "$OUT/"
done
cp -L "$MODELS/query_transform/all.npz" "$OUT/W_all.npz"
cp -L data/processed/dem/pokhran_glo30_utm.tif data/high_altitude_kit/metadata.csv data/processed/high_altitude_meta.parquet "$OUT/"
(cd "$OUT" && sha256sum -- *.joblib *.json *.npz *.ckpt *.onnx *.tif metadata.csv high_altitude_meta.parquet > SHA256SUMS)
cat > "$OUT/dataset-metadata.json" <<EOF
{
  "title": "$DS",
  "id": "$USER_ID/$DS",
  "licenses": [{"name": "other"}]
}
EOF
echo "$ZIP ($REV)"
cat "$OUT/SHA256SUMS"
du -sh "$OUT"
