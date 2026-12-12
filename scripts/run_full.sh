set -e
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
cd "$CODE_ROOT"
mkdir -p results/logs
DATA="${DS007216_PATH:-data/ds007216}"
"$PYTHON" main.py --experiment sim --output_dir results/sim "$@" 2>&1 | tee -a results/logs/sim.log
for stage in preprocess fit calibrate score evaluate; do
    "$PYTHON" main.py --experiment real --offline --output_dir results/real_offline --data-path "$DATA" --stage "$stage" "$@" \
        2>&1 | tee -a results/logs/real_offline.log
done
"$PYTHON" main.py --experiment real --output_dir results/real --data-path "$DATA" \
    --offline-results results/real_offline/metrics/results.json "$@" 2>&1 | tee -a results/logs/real.log
"$PYTHON" main.py --experiment sim --output_dir results/sim --stage report "$@" 2>&1 | tee -a results/logs/sim.log
