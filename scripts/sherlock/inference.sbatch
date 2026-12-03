#!/bin/bash
#SBATCH --job-name=cardiac-infer
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint="GPU_GEN:TUR|GPU_GEN:AMP|GPU_GEN:LOV|GPU_GEN:HPR"
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=cardiac_infer_%j.log
# Predict the test runs with the latest checkpoint of one or more trained configs.
#   source scripts/sherlock/env.sh
#   sbatch scripts/sherlock/inference.sbatch tr1311_surface_rr80_to_rr40 [more configs...]
#
# Predictions go to $CARDIAC_RUNS_DIR/<config name>/predicted_vtps/. A config that fails
# does not stop the others; the job exits non-zero if any failed.
#
# To predict other splits as well (for a model that never trained on some of those runs,
# e.g. the held-out subject of a holdout config), list them first:
#   sbatch scripts/sherlock/inference.sbatch --splits train,validation,test <config> ...
# Their predictions go to predicted_vtps_train/ and predicted_vtps_validation/; score
# them with scripts/evaluate.py --split train (or validation).
set -uo pipefail

splits="test"
if [[ "${1:-}" == "--splits" ]]; then
    splits="${2:?--splits needs a comma-separated list, e.g. train,validation,test}"
    shift 2
fi
if [[ $# -lt 1 ]]; then
    echo "usage: sbatch inference.sbatch [--splits train,validation,test] <config-name> [...]" >&2
    exit 2
fi
for split in ${splits//,/ }; do
    case "$split" in
        train|validation|test) ;;
        *) echo "unknown split '$split' (expected train, validation or test)" >&2; exit 2 ;;
    esac
done
: "${CARDIAC_REPO:?source scripts/sherlock/env.sh first}"
mkdir -p "$CARDIAC_RUNS_DIR" "$PYTHONUSERBASE" "$MPLCONFIGDIR"

nvidia-smi
failed=()
for config in "$@"; do
    for split in ${splits//,/ }; do
        # The folder of each split is taken from the config itself; Hydra resolves the
        # ${...} references, so they are passed on unexpanded.
        case "$split" in
            test)       overrides=() ;;
            train)      overrides=('inference.raw_data_dir_test=${training.raw_data_dir}') ;;
            validation) overrides=('inference.raw_data_dir_test=${training.raw_data_dir_validation}') ;;
        esac
        if [[ "$split" != "test" ]]; then
            overrides+=("inference.output_dir_pred=./predicted_vtps_$split"
                        "inference.output_dir_exact=./exact_vtps_$split")
        fi
        echo "=== inference: $config ($split split)"
        "$CARDIAC_REPO/scripts/sherlock/in_env.sh" \
            bash "$CARDIAC_REPO/scripts/run_recipe.sh" inference "$config" \
            ${overrides[@]+"${overrides[@]}"} \
            || failed+=("$config:$split")
    done
done

if [[ ${#failed[@]} -gt 0 ]]; then
    echo "inference failed for: ${failed[*]}" >&2
    exit 1
fi
