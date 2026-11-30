#!/bin/bash
# -----------------------------------------------------------------------------
# Additive forcing components, ssp370 TO 2100 (branch train-components). Same as
# run_components.sh except configs/config_data_components_2100.yaml: ssp370
# trains to 2100 with the int term still learned there, from SF means extended
# past 2050 (data/extend_component_means.py: GHG pattern-scaled with the
# constant GHG-aerosol interaction fraction k, AAER/BMB/EE held), and the GHG
# component gets synthetic 2051-2100 years (extended mean + member weather).
# Control: run_components_2100_ab.sh (field model, ssp370 to 2100, real data).
#
# PREREQUISITES on ${LUMI_DATA}, checked below (besides run_components.sh's):
#   * component_targets_2100/ and emissions_ghg_only_..._to2100_bbv.nc
#       python data/extend_component_means.py (see its docstring)
#
# Usage (from the LUMI checkout of this branch, lumi_env sourced):
#   bash run_components_2100.sh
# -----------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export LUMI_PROJECT="${LUMI_PROJECT:-462001765}"
export LUMI_EVAL_PROJECT="${LUMI_EVAL_PROJECT:-${LUMI_PROJECT}}"
export TRAIN_DATA_CONFIG=config_data_components_2100.yaml
export CHAIN_REMAINING="${CHAIN_REMAINING:-12}"
export STALE_TRIGGER_SECS="${STALE_TRIGGER_SECS:-1209600}"
export EXTRA_TRAIN_OVERRIDES="model.component_classes=5 \
trainer.hyperparameters.cfg_drop_prob=0.0 \
trainer.hyperparameters.cfg_co2_drop_prob=0.0 \
trainer.hyperparameters.cfg_sul_drop_prob=0.0 \
trainer.hyperparameters.cfg_bc_drop_prob=0.0 ${EXTRA_TRAIN_OVERRIDES:-}"
TAG="${RUN_TAG:-components2100}"
DATA="/scratch/project_${LUMI_PROJECT}/emulator_data"

missing=0
# xaer: run_asinh.sh stages it whatever the config, so it must exist too
for s in hist ssp370 aaer ghg bmb ee xaer ssp126 ssp245; do
    f="${DATA}/emissions_${s}_only_timefixed_bc_co2fix_bbv.nc"
    [[ -s "$f" ]] || { echo "MISSING $f" >&2; missing=1; }
done
for c in baseline mean_ghg mean_aaer mean_bmb mean_ee; do
    f="${DATA}/component_targets_2100/${c}.nc"
    [[ -s "$f" ]] || { echo "MISSING $f (data/extend_component_means.py)" >&2; missing=1; }
done
f="${DATA}/emissions_ghg_only_timefixed_bc_co2fix_to2100_bbv.nc"
[[ -s "$f" ]] || { echo "MISSING $f (data/extend_component_means.py)" >&2; missing=1; }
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
