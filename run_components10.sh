#!/bin/bash
# -----------------------------------------------------------------------------
# 10-channel forcing components (branch train-components10). One FRESH
# run_asinh.sh chain in which the model outputs, in ONE pass and without a
# component label,
#
#     TREFHT: ghg aaer bmb others residual | PRECT: ghg aaer bmb others residual
#
# every training run filling all ten (configs/config_data_components10.yaml,
# data/component_targets.to_channel_target): ALL runs give the four SF ensemble
# means + residual (interaction + weather), an SF run gives its own mean, zeros,
# and residual (weather). Field = C + s * sum(channels).
#
# Trained to 2050 (every target real CESM2); the cond anchors span hist+ssp370
# to 2100 (ANCHOR_SCENARIOS=hist_ssp370, fitted on the whole files).
#
# PREREQUISITES on ${LUMI_DATA}: the _bbv cond set and component_targets/
# (as run_components.sh). No *_comp-<c>_bbv.nc files: eval runs the scenario
# cond only.
#
# Usage (from the LUMI checkout of this branch, lumi_env sourced):
#   bash run_components10.sh
# -----------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export LUMI_PROJECT="${LUMI_PROJECT:-462001765}"
export LUMI_EVAL_PROJECT="${LUMI_EVAL_PROJECT:-${LUMI_PROJECT}}"
export TRAIN_DATA_CONFIG=config_data_components10.yaml
export CHAIN_REMAINING="${CHAIN_REMAINING:-12}"
export STALE_TRIGGER_SECS="${STALE_TRIGGER_SECS:-1209600}"
export ANCHOR_SCENARIOS=hist_ssp370
export EXTRA_TRAIN_OVERRIDES="model.component_classes=0 \
model.in_channels=10 model.out_channels=10 \
trainer.hyperparameters.cfg_drop_prob=0.0 \
trainer.hyperparameters.cfg_co2_drop_prob=0.0 \
trainer.hyperparameters.cfg_sul_drop_prob=0.0 \
trainer.hyperparameters.cfg_bc_drop_prob=0.0 ${EXTRA_TRAIN_OVERRIDES:-}"
TAG="${RUN_TAG:-components10}"
DATA="/scratch/project_${LUMI_PROJECT}/emulator_data"
COMP_DIR="${DATA}/component_targets"   # staged + bound at the config's path by run_asinh.sh

missing=0
for s in hist ssp370 aaer ghg bmb ee xaer ssp126 ssp245; do
    f="${DATA}/emissions_${s}_only_timefixed_bc_co2fix_bbv.nc"
    [[ -s "$f" ]] || { echo "MISSING $f" >&2; missing=1; }
done
for c in baseline mean_ghg mean_aaer mean_bmb mean_ee; do
    f="${COMP_DIR}/${c}.nc"
    [[ -s "$f" ]] || { echo "MISSING $f (data/build_component_targets.py)" >&2; missing=1; }
done
[[ "$missing" == 0 ]] || { echo "prerequisites missing; not submitting" >&2; exit 1; }

save_dir="/scratch/project_${LUMI_PROJECT}/runs_${TAG}"
if compgen -G "${save_dir}/run_${TAG}_co2fix_*.pt" >/dev/null; then
    echo "[$TAG] checkpoints already exist in ${save_dir}; not starting it FRESH" >&2
    exit 1
fi
mkdir -p "${save_dir}"
RUN_TAG="${TAG}" SAVE_DIR="${save_dir}" FRESH=1 \
    bash lsubmit.sh run_asinh.sh --job-name="${TAG}"
