#!/usr/bin/env bash
# run_sweep.sh — sequential driver for the evaluation campaign (protocol v2.0).
#
# Usage (from /workspace, the directory containing icra/):
#   export MATCH=runs/paper-v2/matched_eval_set.json
#   export CKPT=runs/paper-v2/train/seed0/lerobot/checkpoints/last/pretrained_model
#   export COMMON="--run_root paper-v2 --checkpoint $CKPT \
#       --checkpoint_id seed0 --train_seed 0 --n 100 --matched_eval_set $MATCH"
#   export HORIZONS="50 10"                  # execution horizons (open loop, closed loop)
#   export CONDITION_SET=core                # core | dose | controls | all
#   export VIDEO_ARGS="--video_episodes 0-4" # same 5 initial states in every condition
#   mkdir -p runs/paper-v2
#   nohup bash icra/run_sweep.sh > runs/paper-v2/sweep_driver.out 2>&1 &

set -uo pipefail   # NOT -e: a failed condition must not stop the sweep


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$WORKSPACE_DIR"
export PYTHONPATH="$SCRIPT_DIR:${PYTHONPATH:-}"
export GENESIS_EXIT_TIMEOUT="${GENESIS_EXIT_TIMEOUT:-120}"

#          Pre-flight validation                                                                                                                                                                                                                     
if [ -z "${COMMON:-}" ]; then
    echo "[fatal] \$COMMON is not set (see header)."; exit 1
fi
if echo "$COMMON" | grep -q -- "--n_action_steps"; then
    echo "[fatal] Remove --n_action_steps from \$COMMON; set \$HORIZONS instead."; exit 1
fi
if ! echo "$COMMON" | grep -q -- "--matched_eval_set"; then
    echo "[warn] \$COMMON has no --matched_eval_set: runs will NOT be paired across conditions."
fi
if ! git -C "$SCRIPT_DIR" rev-parse HEAD >/dev/null 2>&1; then
    echo "[fatal] $SCRIPT_DIR is not a git repository (git rev-parse HEAD failed). Provenance requires a commit record."
    exit 1
fi
if [ "${ALLOW_DIRTY:-0}" != "1" ] && [ -n "$(git -C "$SCRIPT_DIR" status --porcelain)" ]; then
    echo "[fatal] Uncommitted changes in $SCRIPT_DIR (git_dirty=True). Commit first or set ALLOW_DIRTY=1."
    exit 1
fi

RUN_ROOT_TAG=$(printf '%s\n' "$COMMON" | awk '{for(i=1;i<=NF;i++) if($i=="--run_root"){print $(i+1); exit}}')
CKPT_ID=$(printf '%s\n' "$COMMON" | awk '{for(i=1;i<=NF;i++) if($i=="--checkpoint_id"){print $(i+1); exit}}')
if [ -z "$RUN_ROOT_TAG" ]; then
    echo "[fatal] \$COMMON must contain --run_root <tag>."; exit 1
fi
if ! [[ "$RUN_ROOT_TAG" =~ ^[a-z0-9-]+$ ]]; then
    echo "[fatal] --run_root '$RUN_ROOT_TAG' must use lowercase letters, digits and hyphens only (Python slugifies tags)."
    exit 1
fi
if [ -n "$CKPT_ID" ] && ! [[ "$CKPT_ID" =~ ^[a-z0-9-]+$ ]]; then
    echo "[fatal] --checkpoint_id '$CKPT_ID' must use lowercase letters, digits and hyphens only (Python slugifies ids)."
    exit 1
fi

#          Absent-camera verification (pre-flight)
# The abs-* conditions assume lerobot drops missing camera tokens. Verify this
# before running the sweep. Set SKIP_ABSENT_CHECK=1 to skip.
CKPT_PATH=$(printf '%s\n' "$COMMON" | awk '{for(i=1;i<=NF;i++) if($i=="--checkpoint"){print $(i+1); exit}}')
if [ -z "$CKPT_PATH" ]; then
    echo "[warn] \$COMMON has no --checkpoint: cannot run absent-camera verification."
elif [ "${SKIP_ABSENT_CHECK:-0}" = "1" ]; then
    echo "[info] SKIP_ABSENT_CHECK=1: skipping absent-camera verification."
else
    echo ""
    echo "== Absent-camera verification (pre-flight) =="
    ABSENT_CHECK="$SCRIPT_DIR/verifications/absent_check.py"
    if [ ! -f "$ABSENT_CHECK" ]; then
        echo "[fatal] $ABSENT_CHECK not found. The abs-* conditions cannot be verified."
        echo "        Set SKIP_ABSENT_CHECK=1 to skip this check and proceed anyway."
        exit 1
    else
        # Test each abs-* combination used in the sweep
        for absent_combo in "top" "wrist" "context" "wrist,top"; do
            echo "   Checking absent: $absent_combo"
            if ! python "$ABSENT_CHECK" --checkpoint "$CKPT_PATH" --absent "$absent_combo" --device cpu; then
                echo "[fatal] Absent-camera check FAILED for '$absent_combo'."
                echo "        The abs-* conditions may be invalid (zero-fill instead of dropped token)."
                echo "        Set SKIP_ABSENT_CHECK=1 to skip this check and proceed anyway."
                exit 1
            fi
        done
        echo "   [ok] All absent-camera checks passed."
    fi
fi

HORIZONS="${HORIZONS:-50 10}"
CONDITION_SET="${CONDITION_SET:-core}"
VIDEO_ARGS="${VIDEO_ARGS:---video_episodes 0-4}"
EVAL="${EVAL_SCRIPT:-$SCRIPT_DIR/zeroshot_eval.py}"

RUNS_BASE="${ICRA_RUNS_DIR:-runs}"
if [[ "$RUNS_BASE" = /* ]]; then
    RUN_DIR="${RUNS_BASE}/${RUN_ROOT_TAG}"
else
    RUN_DIR="${WORKSPACE_DIR}/${RUNS_BASE}/${RUN_ROOT_TAG}"
fi
LOG_DIR="${RUN_DIR}/sweep_logs"
SWEEP_LOG="${RUN_DIR}/sweep_log.csv"
SMOKE_DIR="/tmp/sweep_smoke_${RUN_ROOT_TAG}"

mkdir -p "$LOG_DIR" "$SMOKE_DIR"
[ -f "$SWEEP_LOG" ] || echo "timestamp,condition,horizon,extra_args,status,elapsed_sec,log_file" > "$SWEEP_LOG"

#          Condition sets: "label|extra args"                                                                                                                                                         
CORE=(
    "nominal|--blackout_mode none --probe_nominal"
    # camera pose (wrist) + counterfactual nominal probe for Fig. 11
    "wpos-3.0cm|--pos_target wrist --pos_offset -0.03 0 0 --probe_nominal"
    "wpos+1.5cm|--pos_target wrist --pos_offset 0.015 0 0 --probe_nominal"
    "wpos+3.0cm|--pos_target wrist --pos_offset 0.03 0 0 --probe_nominal"
    "wtilt-10|--tilt_target wrist --tilt_deg -10 --probe_nominal"
    "wtilt+10|--tilt_target wrist --tilt_deg 10 --probe_nominal"
    # object position (out of the +-4 cm training range)
    "cpos-nearL|--cube_pos near_left"
    "cpos-farL|--cube_pos far_left"
    # camera availability: full 2^3 factorial (all-black completes it)
    "ctx-only|--blackout_mode context_only"
    "wrist-only|--blackout_mode wrist_only"
    "top-only|--blackout_mode top_only"
    "no-top|--blackout_mode no_top"
    "no-wrist|--blackout_mode no_wrist"
    "no-ctx|--blackout_mode no_context"
    "all-black|--blackout_mode all_black"
    # token dropped instead of blanked (absent_all excluded: unsupported by LeRobot)
    "abs-top|--blackout_mode absent_top"
    "abs-w+t|--blackout_mode absent_wrist_top"
    "abs-ctx|--blackout_mode absent_context"
    "abs-wrist|--blackout_mode absent_wrist"
    # all cameras present, two views exchanged between input slots
    "swap-wt|--camera_slots swap_wrist_top --probe_nominal"
    "swap-cw|--camera_slots swap_context_wrist --probe_nominal"
    "swap-ct|--camera_slots swap_context_top --probe_nominal"
    # distractors, with visual-only twins (physical obstruction vs distraction)
    "sph-2flank|--spheres two_flanking"
    "sph-2flank-ghost|--spheres two_flanking_ghost"
    "sph-colormatch|--spheres color_match"
    "sph-colormatch-ghost|--spheres color_match_ghost"
)

# Dose-response: several magnitudes per axis -> fit TSR vs magnitude curves.
DOSE=(
    "wpos-1.5cm|--pos_target wrist --pos_offset -0.015 0 0 --probe_nominal"
    "wpos-0.75cm|--pos_target wrist --pos_offset -0.0075 0 0 --probe_nominal"
    "wpos+0.75cm|--pos_target wrist --pos_offset 0.0075 0 0 --probe_nominal"
    "wposy-1.5cm|--pos_target wrist --pos_offset 0 -0.015 0 --probe_nominal"
    "wposy+1.5cm|--pos_target wrist --pos_offset 0 0.015 0 --probe_nominal"
    "wposz-1.5cm|--pos_target wrist --pos_offset 0 0 -0.015 --probe_nominal"
    "wposz+1.5cm|--pos_target wrist --pos_offset 0 0 0.015 --probe_nominal"
    "wtilt-2.5|--tilt_target wrist --tilt_deg -2.5 --probe_nominal"
    "wtilt+2.5|--tilt_target wrist --tilt_deg 2.5 --probe_nominal"
    "wtilt-5|--tilt_target wrist --tilt_deg -5 --probe_nominal"
    "wtilt+5|--tilt_target wrist --tilt_deg 5 --probe_nominal"
    "wtilt-15|--tilt_target wrist --tilt_deg -15 --probe_nominal"
    "wtilt+15|--tilt_target wrist --tilt_deg 15 --probe_nominal"
    "ctxpos+1.5cm|--pos_target context --pos_offset 0.015 0 0 --probe_nominal"
    "ctxpos+3.0cm|--pos_target context --pos_offset 0.03 0 0 --probe_nominal"
    "ctxtilt+5|--tilt_target context --tilt_deg 5 --probe_nominal"
    "ctxtilt+10|--tilt_target context --tilt_deg 10 --probe_nominal"
    "toppos+3.0cm|--pos_target top --pos_offset 0.03 0 0 --probe_nominal"
    "toptilt+10|--tilt_target top --tilt_deg 10 --probe_nominal"
)

# Controls: blank fill (gray/noise vs black) + decoupled cube color / language prompt.
CONTROLS=(
    "no-wrist-gray|--blackout_mode no_wrist --blank_fill gray"
    "no-wrist-noise|--blackout_mode no_wrist --blank_fill noise"
    "no-top-gray|--blackout_mode no_top --blank_fill gray"
    "no-ctx-gray|--blackout_mode no_context --blank_fill gray"
    "cube-blue|--cube_color blue"
    "cube-yellow|--cube_color yellow"
    "cube-blue_prompt-red|--cube_color blue --prompt_color red"
    "prompt-blue|--cube_color red --prompt_color blue"
)

case "$CONDITION_SET" in
    core)     CONDITIONS=("${CORE[@]}") ;;
    dose)     CONDITIONS=("${DOSE[@]}") ;;
    controls) CONDITIONS=("${CONTROLS[@]}") ;;
    all)      CONDITIONS=("${CORE[@]}" "${DOSE[@]}" "${CONTROLS[@]}") ;;
    *) echo "[fatal] CONDITION_SET must be core|dose|controls|all"; exit 1 ;;
esac

SMOKE_FIRST=" abs-top abs-w+t abs-ctx abs-wrist "

run_one() {
    local label="$1" k="$2" extra_args="$3"
    local log_file="${LOG_DIR}/k${k}_${label}.log"
    local summary_file t0 t1 elapsed status rc
    if [ -n "$CKPT_ID" ]; then
        summary_file="${RUN_DIR}/eval/${CKPT_ID}/k${k}/${label}/run_summary.json"
    else
        summary_file="${RUN_DIR}/eval/k${k}/${label}/run_summary.json"
    fi

    echo ""
    echo "== k=${k}  ${label}   (args: ${extra_args})"
        if [ -f "$summary_file" ] && ! echo "$COMMON $extra_args" | grep -q -- "--overwrite"; then
        echo "   = already done ($summary_file), skipped"
        printf '%s,%s,%s,"%s",%s,%s,%s\n' "$(date -Iseconds)" "$label" "$k" "${extra_args//\"/\'}" \
            "ALREADY_DONE" "0" "$log_file" >> "$SWEEP_LOG"
        return 0
    fi

    local resume_arg=""
    if ! echo "$COMMON $extra_args" | grep -q -- "--overwrite"; then
        resume_arg="--resume"
    fi
    t0=$(date +%s)
    eval "python \"\$EVAL\" \$COMMON --n_action_steps \"\$k\" --backend chunk --success_metric strict $resume_arg \$VIDEO_ARGS $extra_args" > "$log_file" 2>&1
    rc=$?
    t1=$(date +%s); elapsed=$((t1 - t0))
    if [ $rc -eq 0 ] && [ -f "$summary_file" ]; then
        status="OK"; echo "   OK  (${elapsed}s)"
    else
        status="FAILED"; echo "   FAILED (exit $rc) -- see $log_file"; tail -15 "$log_file" | sed 's/^/     /'
    fi
    printf '%s,%s,%s,"%s",%s,%s,%s\n' "$(date -Iseconds)" "$label" "$k" "${extra_args//\"/\'}" \
        "$status" "$elapsed" "$log_file" >> "$SWEEP_LOG"
}

smoke_test() {
    local label="$1" k="$2" extra_args="$3"
    local smoke_log="${LOG_DIR}/k${k}_${label}_smoke.log"
    local smoke_csv="${SMOKE_DIR}/k${k}_${label}_smoke.csv"
    rm -f "$smoke_csv" "${SMOKE_DIR}/run_summary.json" "${SMOKE_DIR}/trajectories.npz"
    eval "python \"\$EVAL\" \$COMMON --n_action_steps \"\$k\" --backend chunk --success_metric strict $extra_args --n 3 --video_episodes none --out \"\$smoke_csv\" --overwrite" > "$smoke_log" 2>&1
    if [ $? -ne 0 ]; then
        echo "   SMOKE TEST FAILED for ${label} (k=${k}) -- skipping. See $smoke_log"
        printf '%s,%s,%s,"%s",%s,%s,%s\n' "$(date -Iseconds)" "$label" "$k" "${extra_args//\"/\'}" \
            "SMOKE_FAILED" "0" "$smoke_log" >> "$SWEEP_LOG"
        return 1
    fi
    rm -f "$smoke_csv" "${SMOKE_DIR}/run_summary.json" "${SMOKE_DIR}/trajectories.npz"
    return 0
}

for entry in "${CONDITIONS[@]}"; do
    label="${entry%%|*}"
    extra_args="${entry#*|}"
    for k in $HORIZONS; do
        # Check if full run is already complete before running smoke test
        if [ -n "$CKPT_ID" ]; then
            summary_file="${RUN_DIR}/eval/${CKPT_ID}/k${k}/${label}/run_summary.json"
        else
            summary_file="${RUN_DIR}/eval/k${k}/${label}/run_summary.json"
        fi
        if [[ "$SMOKE_FIRST" == *" ${label} "* ]] && [ ! -f "$summary_file" ]; then
            smoke_test "$label" "$k" "$extra_args" && run_one "$label" "$k" "$extra_args"
        else
            run_one "$label" "$k" "$extra_args"
        fi
    done
done

echo ""
echo "Sweep finished. ${SWEEP_LOG}:"
column -s, -t "$SWEEP_LOG" 2>/dev/null || cat "$SWEEP_LOG"

# Count only failures from this invocation (lines added after SWEEP_LOG was created)
FAILED_COUNT=$(tail -n +2 "$SWEEP_LOG" | grep -c ',FAILED,\|,SMOKE_FAILED,' || true)
if [ "${FAILED_COUNT:-0}" -gt 0 ]; then
    echo "[warn] ${FAILED_COUNT} run(s) failed -- inspect logs before analysis."
else
    EXPECTED_SLUGS=$(printf '%s\n' "${CONDITIONS[@]}" | cut -d'|' -f1 | paste -sd, -)
    CKPT_FLAG="${CKPT_ID:+--checkpoint_id ${CKPT_ID} }"
    echo "Next: PYTHONPATH=icra python icra/analyze_paper.py --run_root ${RUN_DIR} ${CKPT_FLAG}--metric success_strict --expected_slugs ${EXPECTED_SLUGS}"
fi