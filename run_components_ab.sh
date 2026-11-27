#!/bin/bash
# -----------------------------------------------------------------------------
# A/B control for run_components.sh: arm A = the FIELD model on exactly B's
# data (configs/config_data_components_ab_field.yaml = B's config minus the
# component keys: same scenarios, members, weights, ssp370 capped at 2050, no
# xaer) and B's overrides minus component_classes (CFG dropout 0 here too).
# Compare the two at matched epochs on SAMPLED metrics.
#
# Usage (from the LUMI checkout of train-components, lumi_env sourced):
#   bash run_components_ab.sh
# -----------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export LUMI_PROJECT="${LUMI_PROJECT:-462001765}"
export LUMI_EVAL_PROJECT="${LUMI_EVAL_PROJECT:-${LUMI_PROJECT}}"
export TRAIN_DATA_CONFIG=config_data_components_ab_field.yaml
export CHAIN_REMAINING="${CHAIN_REMAINING:-12}"
export STALE_TRIGGER_SECS="${STALE_TRIGGER_SECS:-1209600}"
export EXTRA_TRAIN_OVERRIDES="model.component_classes=0 \
trainer.hyperparameters.cfg_drop_prob=0.0 \
trainer.hyperparameters.cfg_co2_drop_prob=0.0 \
trainer.hyperparameters.cfg_sul_drop_prob=0.0 \
trainer.hyperparameters.cfg_bc_drop_prob=0.0 ${EXTRA_TRAIN_OVERRIDES:-}"
TAG="${RUN_TAG:-components_field}"
DATA="/scratch/project_${LUMI_PROJECT}/emulator_data"

missing=0
for s in hist ssp370 aaer ghg bmb ee xaer ssp126 ssp245; do
    f="${DATA}/emissions_${s}_only_timefixed_bc_co2fix_bbv.nc"
    [[ -s "$f" ]] || { echo "MISSING $f" >&2; missing=1; }
done
for v in TREFHT PRECT; do for e in BMB xAER EE; do
    d="${DATA}/training_data/${v}/${e}"
    n=$(ls -d "${d}"/*/ 2>/dev/null | wc -l)
    [[ "$n" -gt 0 ]] || { echo "MISSING $d (no members)" >&2; missing=1; }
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
