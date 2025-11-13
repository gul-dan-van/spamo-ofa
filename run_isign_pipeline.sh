#!/usr/bin/env bash
set -euo pipefail

apt update > /dev/null 2>&1
apt install time -y > /dev/null 2>&1

############################
# USER EDITABLE VARIABLES  #
############################

REPO_DIR="SpaMo"                     # your SpaMo repo folder
CONFIG_YAML="configs/isign.yaml"     # update to your actual config path inside SpaMo

# Models & paths (edit if needed)
CACHE_DIR="/data3/models"
VIT_MODEL="openai/clip-vit-large-patch14"
MAE_MODEL="MCG-NJU/videomae-large"
VIT_OUT="/data2/sl_datasets/vit_feat_iSign"
MAE_OUT="/data2/sl_datasets/mae_feat_iSign"

DEVICE="cuda:0"
BATCH=32

################################
# DERIVED / CONSTANT VARIABLES #
################################

ANNO_ROOT="preprocess/iSign"
VIDEO_ROOT="dataset/iSign"
LOG_DIR="logs"
mkdir -p "$LOG_DIR"

# small timing helper
STEP_NUM=0
TOTAL_START=$(date +%s)
step_start=0
start_step () {
  STEP_NUM=$((STEP_NUM+1))
  step_start=$(date +%s)
  echo ""
  echo "────────────────────────────────────────────────────────"
  echo "[Step $STEP_NUM] $1"
  echo "Started: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "────────────────────────────────────────────────────────"
}
end_step () {
  local name="$1"
  local end=$(date +%s)
  local dt=$((end - step_start))
  printf "[Step %d] %s ✓  (elapsed: %02dh:%02dm:%02ds)\n" "$STEP_NUM" "$name" $((dt/3600)) $(((dt%3600)/60)) $((dt%60))
}

################################
# 0) MOVE INTO THE REPO        #
################################
start_step "Change directory to $REPO_DIR"
cd "$REPO_DIR"
end_step  "Change directory to $REPO_DIR"

################################
# 1) SANITY CHECKS             #
################################
start_step "Sanity checks (annotations & video tree)"

# check npy files exist
for SPLIT in train dev test; do
  if [[ ! -f "$ANNO_ROOT/${SPLIT}_info_ml.npy" ]]; then
    echo "ERROR: Missing $ANNO_ROOT/${SPLIT}_info_ml.npy"
    exit 1
  fi
done

# print split sizes
python - <<'PY'
import numpy as np, os
root = "preprocess/iSign"
sizes={}
for s in ["train","dev","test"]:
    d = np.load(os.path.join(root,f"{s}_info_ml.npy"), allow_pickle=True).item()
    sizes[s]=len(d)
print("[Info] Annotation sizes:", sizes)
PY

# ensure videos exist
VID_BASE="$VIDEO_ROOT/features/fullFrame-256x256px"
if [[ ! -d "$VID_BASE" ]]; then
  echo "ERROR: Missing directory $VID_BASE"
  exit 1
fi

# count folders = number of uids
echo "[Info] Counting video folders under $VID_BASE …"
VID_COUNT=$(find "$VID_BASE" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')
echo "[Info] Found $VID_COUNT video folders."
end_step "Sanity checks"

################################
# 2) EXTRACT VIT (SPATIAL)     #
################################
# start_step "Extract ViT (spatial) features → $VIT_OUT"
# mkdir -p "$VIT_OUT"
# # NOTE: these flags assume SpaMo's extractor script; tweak if your repo differs
# /usr/bin/time -f "[vit_extract] elapsed=%E, cpu=%P, maxRSS=%M KB" \
# python scripts/vit_extract_feature.py \
#   --anno_root "$ANNO_ROOT" \
#   --model_name "$VIT_MODEL" \
#   --video_root "$VIDEO_ROOT" \
#   --cache_dir "$CACHE_DIR" \
#   --save_dir "$VIT_OUT" \
#   --s2_mode s2wrapping \
#   --scales 1 2 \
#   --batch_size "$BATCH" \
#   --device "$DEVICE" \
#   2>&1 | tee "$LOG_DIR/vit_extract.log"
# end_step "Extract ViT (spatial)"

################################
# 3) EXTRACT MAE (MOTION)      #
################################
# start_step "Extract VideoMAE (motion) features → $MAE_OUT"
# mkdir -p "$MAE_OUT"
# /usr/bin/time -f "[mae_extract] elapsed=%E, cpu=%P, maxRSS=%M KB" \
# python scripts/mae_extract_feature.py \
#   --anno_root "$ANNO_ROOT" \
#   --model_name "$MAE_MODEL" \
#   --video_root "$VIDEO_ROOT" \
#   --cache_dir "$CACHE_DIR" \
#   --save_dir "$MAE_OUT" \
#   --overlap_size 8 \
#   --batch_size "$BATCH" \
#   --device "$DEVICE" \
#   2>&1 | tee "$LOG_DIR/mae_extract.log"
# end_step "Extract VideoMAE (motion)"

################################
# 4) FEATURE COUNTS VS ANNO    #
################################
start_step "Verify feature counts vs annotations"
python - <<PY
import os, numpy as np, glob, sys
anno_root = "preprocess/iSign"
vit_root  = os.environ.get("VIT_OUT", "/data2/sl_datasets/vit_feat_iSign")
mae_root  = os.environ.get("MAE_OUT", "/data2/sl_datasets/mae_feat_iSign")

def size_of_npy_dir(root, split, suffix):
    d = os.path.join(root, split)
    if not os.path.isdir(d): return 0
    return len(glob.glob(os.path.join(d, f"*{suffix}.npy")))

splits = ["train","dev","test"]
postfix_spatial = "_s2wrapping"
postfix_motion  = "_overlap-8-pretrained"

ok = True
for s in splits:
    anno = np.load(os.path.join(anno_root, f"{s}_info_ml.npy"), allow_pickle=True).item()
    n_anno = len(anno)
    n_vit  = size_of_npy_dir(vit_root, s, postfix_spatial)
    n_mae  = size_of_npy_dir(mae_root, s, postfix_motion)
    print(f"[{s}] anno={n_anno}  vit={n_vit}  mae={n_mae}")
    if n_vit < n_anno or n_mae < n_anno:
        ok = False
if not ok:
    print("[WARN] Some features missing vs. annotation counts. Check logs in ./logs/")
PY
end_step "Verify feature counts vs annotations"

################################
# 5) TRAIN                     #
################################
start_step "Launch training"
if [[ ! -f "$CONFIG_YAML" ]]; then
  echo "ERROR: Config not found: $CONFIG_YAML"
  echo "Please point CONFIG_YAML to your iSign config, then re-run."
  exit 1
fi

# Example: adjust to your train launcher (Lightning CLI, custom train.py, etc.)
/usr/bin/time -f "[train] elapsed=%E, cpu=%P, maxRSS=%M KB" \
mkdir -p "checkpoints"
python main.py -c "$CONFIG_YAML" -e bleu -r "checkpoints"
# python main.py --base "$CONFIG_YAML" 2>&1 | tee "$LOG_DIR/train.log"
end_step "Launch training"

################################
# FINAL SUMMARY                #
################################
TOTAL_END=$(date +%s)
TOTAL_DT=$((TOTAL_END - TOTAL_START))
printf "\nAll steps completed. Total elapsed: %02dh:%02dm:%02ds\n" $((TOTAL_DT/3600)) $(((TOTAL_DT%3600)/60)) $((TOTAL_DT%60))
echo "Logs saved in: $LOG_DIR"
echo "Tip: follow live logs in another terminal:"
echo "  tail -f $LOG_DIR/vit_extract.log"
echo "  tail -f $LOG_DIR/mae_extract.log"
echo "  tail -f $LOG_DIR/train.log"
