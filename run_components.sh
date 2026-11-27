#!/bin/bash
# -----------------------------------------------------------------------------
# Additive forcing components (branch train-components). One FRESH
# run_asinh.sh chain on the open-burning + VOLC pipeline in which the model
# learns, per scenario, ONE additive component instead of the field:
#
#     GHG -> f_ghg   AAER -> f_aer   BMB -> f_bmb   EE -> f_ee
#     hist / ssp370 (<= 2050) -> f_int = ALL - C - sum_k (SF mean_k - C)
#
# with an explicit component label (model.component_classes=5). Inference sums
# them back to the field (eval_aero.py, component mode, read off the checkpoint).
# See data/component_targets.py and configs/config_data_components.yaml.
#
# PREREQUISITES on ${LUMI_DATA}, checked below:
#   * the _bbv cond set for the training scenarios + ssp126/ssp245 (eval)
#   * component_targets/{baseline,mean_ghg,mean_aaer,mean_bmb,mean_ee}.nc
#       python data/build_component_targets.py \
#           --data-config configs/config_data_components.yaml \
#           --out-dir ${LUMI_DATA}/component_targets
#   * *_comp-<c>_bbv.nc cond files for the eval scenarios (eval only; the
#     in-training evals skip a scenario without them)
#       python data/build_component_cond.py --bbv-dir ${LUMI_DATA} \
#           --anthro-dir ${LUMI_DATA} --bb-dir ${LUMI_DATA} --out-dir ${LUMI_DATA} \
#           --verify hist ssp370 ssp126 ssp245 ramip xaer
#
# Usage (from the LUMI checkout of this branch, lumi_env sourced):
#   bash run_components.sh
# -----------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export LUMI_PROJECT="${LUMI_PROJECT:-462001765}"
export LUMI_EVAL_PROJECT="${LUMI_EVAL_PROJECT:-${LUMI_PROJECT}}"
export TRAIN_DATA_CONFIG=config_data_components.yaml
export CHAIN_REMAINING="${CHAIN_REMAINING:-12}"
export STALE_TRIGGER_SECS="${STALE_TRIGGER_SECS:-1209600}"
export EXTRA_TRAIN_OVERRIDES="model.component_classes=5 \
trainer.hyperparameters.cfg_drop_prob=0.0 \
trainer.hyperparameters.cfg_co2_drop_prob=0.0 \
trainer.hyperparameters.cfg_sul_drop_prob=0.0 \
trainer.hyperparameters.cfg_bc_drop_prob=0.0 ${EXTRA_TRAIN_OVERRIDES:-}"
TAG="${RUN_TAG:-components}"
DATA="/scratch/project_${LUMI_PROJECT}/emulator_data"

missing=0
# xaer: run_asinh.sh stages it whatever the config, so it must exist too
for s in hist ssp370 aaer ghg bmb ee xaer ssp126 ssp245; do
    f="${DATA}/emissions_${s}_only_timefixed_bc_co2fix_bbv.nc"
    [[ -s "$f" ]] || { echo "MISSING $f" >&2; missing=1; }
done
for c in baseline mean_ghg mean_aaer mean_bmb mean_ee; do
    f="${DATA}/component_targets/${c}.nc"
    [[ -s "$f" ]] || { echo "MISSING $f (data/build_component_targets.py)" >&2; missing=1; }
done
for v in TREFHT PRECT; do for e in BMB xAER EE; do
    d="${DATA}/training_data/${v}/${e}"
    n=$(ls -d "${d}"/*/ 2>/dev/null | wc -l)
    [[ "$n" -gt 0 ]] || { echo "MISSING $d (no members)" >&2; missing=1; }
done; done
for s in hist ssp370 ssp126 ssp245; do for c in ghg aaer bmb ee int; do
    f="${DATA}/emissions_${s}_only_timefixed_bc_co2fix_comp-${c}_bbv.nc"
    [[ -s "$f" ]] || echo "note: $f missing -> in-training evals skip ${s}" >&2
done; done
[[ "$missing" == 0 ]] || { echo "prerequisites missing; not submitting" >&2; exit 1; }

save_dir="/scratch/project_${LUMI_PROJECT}/runs_${TAG}"
if compgen -G "${save_dir}/run_${TAG}_co2fix_*.pt" >/dev/null; then
    echo "[$TAG] checkpoints already exist in ${save_dir}; not starting it FRESH" >&2
    exit 1
fi
mkdir -p "${save_dir}"
RUN_TAG="${TAG}" SAVE_DIR="${save_dir}" FRESH=1 \
    bash lsubmit.sh run_asinh.sh --job-name="${TAG}"
