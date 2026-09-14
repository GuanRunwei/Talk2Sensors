#!/bin/bash
# ============================================================================
# Batch export script: for each model folder, export:
#   1. Image 3D box projection (no point cloud)  -> epoch_{N}_img3d/
#   2. BEV with lidar + radar points + pred boxes -> epoch_{N}_bev/
#
# Usage:
#   chmod +x tools/A_export_batch_vis.sh
#   CUDA_VISIBLE_DEVICES=6 ./tools/A_export_batch_vis.sh
#
# Output structure:
#   vis_all_model/{folder_name}/epoch_{N}_img3d/{sample_idx}.png
#   vis_all_model/{folder_name}/epoch_{N}_bev/bev_{sample_idx:06d}.png
# ============================================================================

# Note: NO 'set -e' — single failure should not kill the whole batch

PYTHON="python"
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

# Output root
VIS_ROOT="vis_all_model"
mkdir -p "$VIS_ROOT"
mkdir -p logs

# Dataset indices to visualize (every 50, starting from 00000: 0, 50, ..., 2450)
INDICES="0 50 100 150 200 250 300 350 400 450 500 550 600 650 700 750 800 850 900 950 1000 1050 1100 1150 1200 1250 1300 1350 1400 1450 1500 1550 1600 1650 1700 1750 1800 1850 1900 1950 2000 2050 2100 2150 2200 2250 2300 2350 2400 2450"

# Score threshold (auto-detect from config when omitted below; override here if needed)
# SCORE_THR=0.1  # uncomment to force a specific value

# Counters for summary
OK_IMG=0
OK_BEV=0
SKIP_IMG=0
SKIP_BEV=0
FAIL_IMG=0
FAIL_BEV=0
CORRUPT=0

# Lightweight checkpoint validation via zipfile.testzip (fast, no model loading)
_check_ckpt() {
    $PYTHON -c "
import zipfile
z = zipfile.ZipFile('$1')
bad = z.testzip()
z.close()
if bad:
    print(f'corrupt: {bad}')
    exit(1)
" 2>/dev/null
}

# ============================================================================
# Auto-detect model folders under work_dirs/ that contain epoch_*.pth files
# ============================================================================
echo "Scanning work_dirs/ for model folders with checkpoints..."
MODEL_DIRS=()
while IFS= read -r dir; do
    MODEL_DIRS+=("$dir")
done < <(find work_dirs/ -name "epoch_*.pth" -exec dirname {} \; 2>/dev/null | sort -u)

if [ ${#MODEL_DIRS[@]} -eq 0 ]; then
    echo "ERROR: No model folders with epoch_*.pth found under work_dirs/"
    exit 1
fi

echo "Found ${#MODEL_DIRS[@]} model folder(s):"
for d in "${MODEL_DIRS[@]}"; do
    N_CKPT=$(ls "$d"/epoch_*.pth 2>/dev/null | wc -l)
    echo "  - $d ($N_CKPT checkpoint(s))"
done
echo ""

# ============================================================================
# Main loop
# ============================================================================
TOTAL=${#MODEL_DIRS[@]}
CURRENT=0

for MODEL_DIR in "${MODEL_DIRS[@]}"; do
    CURRENT=$((CURRENT + 1))
    FOLDER_NAME="${MODEL_DIR#work_dirs/}"

    # Find .py config file in the folder
    CONFIG=$(ls "$MODEL_DIR"/*.py 2>/dev/null | head -1)
    if [ -z "$CONFIG" ]; then
        echo "[$CURRENT/$TOTAL] SKIP $FOLDER_NAME: no .py config found"
        continue
    fi

    echo "============================================================"
    echo "[$CURRENT/$TOTAL] Processing: $FOLDER_NAME"
    echo "  Config: $CONFIG"
    echo "============================================================"

    # Auto-detect available epochs (numeric sort)
    EPOCHS=()
    for ckpt in "$MODEL_DIR"/epoch_*.pth; do
        [ -f "$ckpt" ] || continue
        epoch_num=$(basename "$ckpt" | sed 's/epoch_\([0-9]*\)\.pth/\1/')
        EPOCHS+=("$epoch_num")
    done

    if [ ${#EPOCHS[@]} -eq 0 ]; then
        echo "[$CURRENT/$TOTAL] SKIP $FOLDER_NAME: no epoch checkpoints found"
        continue
    fi

    # Numeric sort
    IFS=$'\n' EPOCHS=($(sort -n <<<"${EPOCHS[*]}")); unset IFS
    echo "  Epochs to process: ${EPOCHS[*]}"

    for EPOCH in "${EPOCHS[@]}"; do
        CKPT="$MODEL_DIR/epoch_${EPOCH}.pth"

        # Quick zip integrity check (fast, no model loading)
        if ! _check_ckpt "$CKPT"; then
            echo "  [corrupt] epoch_${EPOCH}: zip archive damaged, skipping"
            CORRUPT=$((CORRUPT + 1))
            continue
        fi

        # --- 1. Image 3D box projection (no point cloud) ---
        IMG_OUT="$VIS_ROOT/$FOLDER_NAME"
        IMG_FINAL="$VIS_ROOT/$FOLDER_NAME/epoch_${EPOCH}_img3d"
        IMG_LOG="logs/${FOLDER_NAME}_epoch_${EPOCH}_img3d.log"
        mkdir -p "$(dirname "$IMG_LOG")"

        if [ -d "$IMG_FINAL" ] && [ "$(ls -A "$IMG_FINAL" 2>/dev/null | wc -l)" -ge 50 ]; then
            echo "  [skip img3d] epoch_${EPOCH}: already done (>=50 files)"
            SKIP_IMG=$((SKIP_IMG + 1))
        else
            echo "  [img3d] epoch_${EPOCH} ..."
            if $PYTHON tools/A_export_td.py \
                --config "$CONFIG" \
                --checkpoint "$CKPT" \
                --out-dir "$IMG_OUT" \
                --indices $INDICES \
                \
                --no-pcd \
                > "$IMG_LOG" 2>&1; then

                # A_export_td creates: {out_dir}/epoch_{N}/proj/{sample_idx}.png
                # Rename to: epoch_{N}_img3d/
                PROJ_TMP="$IMG_OUT/epoch_${EPOCH}/proj"
                if [ -d "$PROJ_TMP" ]; then
                    mv "$IMG_OUT/epoch_${EPOCH}" "$IMG_FINAL"
                    echo "  [img3d] epoch_${EPOCH}: done -> $IMG_FINAL"
                    OK_IMG=$((OK_IMG + 1))
                else
                    echo "  [img3d] epoch_${EPOCH}: WARNING - no output found!"
                    FAIL_IMG=$((FAIL_IMG + 1))
                fi
            else
                if grep -qE "corrupted|invalid header|PytorchStreamReader" "$IMG_LOG" 2>/dev/null; then
                    echo "  [img3d] epoch_${EPOCH}: CORRUPT checkpoint, skipping"
                    CORRUPT=$((CORRUPT + 1))
                else
                    echo "  [img3d] epoch_${EPOCH}: FAILED (see $IMG_LOG)"
                    FAIL_IMG=$((FAIL_IMG + 1))
                fi
            fi
        fi

        # --- 2. BEV with lidar + radar + pred boxes ---
        BEV_OUT="$VIS_ROOT/$FOLDER_NAME/epoch_${EPOCH}_bev"
        BEV_LOG="logs/${FOLDER_NAME}_epoch_${EPOCH}_bev.log"
        mkdir -p "$(dirname "$BEV_LOG")"

        if [ -d "$BEV_OUT" ] && [ "$(ls -A "$BEV_OUT" 2>/dev/null | wc -l)" -ge 50 ]; then
            echo "  [skip bev] epoch_${EPOCH}: already done (>=50 files)"
            SKIP_BEV=$((SKIP_BEV + 1))
        else
            mkdir -p "$BEV_OUT"
            echo "  [bev] epoch_${EPOCH} ..."
            if $PYTHON tools/A_export_bev.py \
                --config "$CONFIG" \
                --checkpoint "$CKPT" \
                --out-dir "$BEV_OUT" \
                --indices $INDICES \
                \
                > "$BEV_LOG" 2>&1; then
                echo "  [bev] epoch_${EPOCH}: done -> $BEV_OUT"
                OK_BEV=$((OK_BEV + 1))
            else
                if grep -qE "corrupted|invalid header|PytorchStreamReader" "$BEV_LOG" 2>/dev/null; then
                    echo "  [bev] epoch_${EPOCH}: CORRUPT checkpoint, skipping"
                    CORRUPT=$((CORRUPT + 1))
                else
                    echo "  [bev] epoch_${EPOCH}: FAILED (see $BEV_LOG)"
                    FAIL_BEV=$((FAIL_BEV + 1))
                fi
            fi
        fi

    done

    # Copy config into vis output folder for reference
    mkdir -p "$VIS_ROOT/$FOLDER_NAME"
    cp "$CONFIG" "$VIS_ROOT/$FOLDER_NAME/" 2>/dev/null
    echo "  Config saved to $VIS_ROOT/$FOLDER_NAME/"

done

echo ""
echo "============================================================"
echo "All done!"
echo "  img3d: $OK_IMG ok | $SKIP_IMG skipped | $FAIL_IMG failed"
echo "  bev:   $OK_BEV ok | $SKIP_BEV skipped | $FAIL_BEV failed"
echo "  corrupted: $CORRUPT"
echo "Results in: $VIS_ROOT/"
echo "============================================================"
