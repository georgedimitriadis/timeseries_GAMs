#!/usr/bin/env bash
# dlinear_vs_gams experiment: DLinear (autoregressive, no teacher forcing) and the GAM
# (autoregressive, no teacher forcing; channel-independent, and cross-channel for series with
# few channels) on every series built by make_datasets.py, for prediction lengths 96 and 720.
# One run per (model, series, prediction length), in parallel on GPU (or CPU).
#
#   dlinear_autoreg : ProbTS run.py, src/configs/dlinear_vs_gams/dlinear_autoreg.yaml
#   gam             : src/run_commands/run_gams_on_probts.py, gams_autoreg.yaml        (every series)
#   gam_cross       : src/run_commands/run_gams_on_probts.py, gams_autoreg_cross.yaml  (series with
#                     n_channels <= MAX_CROSS_CHANNELS)
# All read the same data settings (dlinear_autoreg.yaml): custom CSV, freq W, split 0.6/0.2/0.2,
# standard scaler, context 96. DLinear: 50 epochs x 100 batches (dlinear_autoreg.yaml);
# GAMs: max_epochs / batches_per_epoch / epoch selection from the GAM yaml.
#
# Usage (from the repo root or anywhere):
#   ./run_dlinear_vs_gams.sh
#
# Environment variables (optional):
#   MODELS="dlinear_autoreg gam gam_cross"   models to run
#   SERIES="dvg_probts_etth1 dvg_dysts_Lorenz"   subset of series (default: all in index.csv)
#   PRED_LENS="96 720"
#   CTX_LEN=96
#   MAX_CROSS_CHANNELS=10   gam_cross only for series with at most this many channels
#   GPUS="0 1"         GPU ids (worker w -> GPUS[w mod n]); GPUS="" = CPU only
#   JOBS_PER_GPU=4     runs at the same time per GPU (limited by free CPU groups)
#   GPU_MEM_FRACTION=  optional cap on the GPU memory of one JAX run (e.g. 0.2)
#   TOTAL_CPUS=40, CORES_PER_JOB=1, FIRST_CPU=0, BUSY_PCT=30, SAMPLE_SECONDS=5,
#   RECHECK=1, RECHECK_WAIT=60, MAX_WAIT=3600   CPU selection (as run_gams_on_probts_all_datasets.sh)
#   DATA_DIR=ptsbenchmark/datasets   (series in DATA_DIR/dlinear_vs_gams, index.csv there)
#   LOG_DIR=src/exps/dlinear_vs_gams
#   SEED=0
#   DRY_RUN=1          only print the CPU measurement, the commands and the worker assignment
#
# Output: <LOG_DIR>/<model>/<series>_<Model>_CTX96_PRED<p>_seed0/   (horizons_results.csv, ...)
#         <LOG_DIR>/job_logs/<model>__<series>__pred<p>.log
# Jobs are ordered by an estimated cost (gam_cross ~ C^3, others ~ C, times the horizon),
# largest first.

THIS_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROBTS_REPO="${THIS_REPO}/ptsbenchmark"
CFG_DIR="${THIS_REPO}/src/configs/dlinear_vs_gams"

MODELS="${MODELS:-dlinear_autoreg gam gam_cross}"
SERIES="${SERIES:-}"
PRED_LENS="${PRED_LENS:-96 720}"
CTX_LEN="${CTX_LEN:-96}"
MAX_CROSS_CHANNELS="${MAX_CROSS_CHANNELS:-10}"
GPUS="${GPUS-0 1}"
JOBS_PER_GPU="${JOBS_PER_GPU:-4}"
GPU_MEM_FRACTION="${GPU_MEM_FRACTION:-}"
TOTAL_CPUS="${TOTAL_CPUS:-40}"
CORES_PER_JOB="${CORES_PER_JOB:-1}"
FIRST_CPU="${FIRST_CPU:-0}"
BUSY_PCT="${BUSY_PCT:-30}"
SAMPLE_SECONDS="${SAMPLE_SECONDS:-5}"
RECHECK="${RECHECK:-1}"
RECHECK_WAIT="${RECHECK_WAIT:-60}"
MAX_WAIT="${MAX_WAIT:-3600}"
DRY_RUN="${DRY_RUN:-0}"
SEED="${SEED:-0}"

DATA_DIR="${DATA_DIR:-${PROBTS_REPO}/datasets}"
SUBDIR="dlinear_vs_gams"
INDEX="${DATA_DIR}/${SUBDIR}/index.csv"
LOG_DIR="${LOG_DIR:-${THIS_REPO}/src/exps/2026_12_dlinear_vs_gams}"
JOB_LOG_DIR="${LOG_DIR}/job_logs"
[ -f "${INDEX}" ] || { echo "index not found: ${INDEX} (run make_datasets.py first)"; exit 1; }

export PYTHONPATH="${THIS_REPO}:${THIS_REPO}/src:${PROBTS_REPO}:${PYTHONPATH:-}"
export KERAS_BACKEND=jax
read -r -a GPU_IDS <<< "${GPUS}"
if [ "${#GPU_IDS[@]}" -eq 0 ]; then                 # CPU only
    export JAX_PLATFORMS=cpu
    export CUDA_VISIBLE_DEVICES=""
    DLINEAR_DEVICE="--trainer.accelerator cpu"
else                                                 # GPU: one GPU per job (CUDA_VISIBLE_DEVICES)
    unset JAX_PLATFORMS
    export XLA_PYTHON_CLIENT_PREALLOCATE=false       # JAX allocates as needed: several runs per GPU
    if [ -n "${GPU_MEM_FRACTION}" ]; then
        export XLA_PYTHON_CLIENT_MEM_FRACTION="${GPU_MEM_FRACTION}"
    fi
    DLINEAR_DEVICE=""                                # yaml: accelerator gpu, devices 1
fi
export OMP_NUM_THREADS="${CORES_PER_JOB}"
export MKL_NUM_THREADS="${CORES_PER_JOB}"
export OPENBLAS_NUM_THREADS="${CORES_PER_JOB}"
if [ "${CORES_PER_JOB}" -eq 1 ]; then
    export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
fi

if [ $(( FIRST_CPU + TOTAL_CPUS )) -gt "$(nproc --all)" ]; then
    echo "CPUs ${FIRST_CPU}-$(( FIRST_CPU + TOTAL_CPUS - 1 )) requested, machine has $(nproc --all)"; exit 1
fi
mkdir -p "${JOB_LOG_DIR}"

# ---------------------------------------------------------------------------
# GPU check: JAX must see a GPU on every GPU id used
# ---------------------------------------------------------------------------
for gpu in "${GPU_IDS[@]}"; do
    backend=$(CUDA_VISIBLE_DEVICES="${gpu}" python -c "import jax; print(jax.default_backend(), jax.devices()[0])" 2>/dev/null)
    echo "GPU ${gpu}: JAX ${backend:-not importable}"
    [[ "${backend}" == gpu* ]] || { echo "JAX does not run on GPU ${gpu}: check the CUDA jax plugin / free GPU memory"; exit 1; }
done

# ---------------------------------------------------------------------------
# CPU use from /proc/stat: prints "<cpu id> <% busy>" per CPU over <seconds>
# ---------------------------------------------------------------------------
cpu_usage() {
    local a b
    a=$(grep '^cpu[0-9]' /proc/stat)
    sleep "$1"
    b=$(grep '^cpu[0-9]' /proc/stat)
    paste -d' ' <(echo "${a}") <(echo "${b}") | awk '{
        n = NF / 2; ta = 0; tb = 0
        for (i = 2; i <= n; i++) ta += $i
        for (i = n + 2; i <= NF; i++) tb += $i
        ia = $5 + $6; ib = $(n + 5) + $(n + 6); d = tb - ta
        p = (d > 0) ? 100 * (1 - (ib - ia) / d) : 0
        sub("cpu", "", $1); printf "%s %.0f\n", $1, p }'
}

cpus_busy() {  # cpus_busy "3,7" -> exit 0 if any of these CPUs is above BUSY_PCT
    local list=",$1,"
    cpu_usage "${SAMPLE_SECONDS}" | awk -v list="${list}" -v lim="${BUSY_PCT}" \
        'index(list, "," $1 ",") && $2 > lim { busy = 1 } END { exit busy ? 0 : 1 }'
}

# ---------------------------------------------------------------------------
# Free CPUs at the start -> worker CPU groups
# ---------------------------------------------------------------------------
echo "Measuring CPU use over ${SAMPLE_SECONDS}s (busy above ${BUSY_PCT}%) ..."
FREE_CPUS=()
BUSY_LIST=()
while read -r cpu pct; do
    (( cpu < FIRST_CPU || cpu >= FIRST_CPU + TOTAL_CPUS )) && continue
    if (( pct > BUSY_PCT )); then BUSY_LIST+=("${cpu}:${pct}%"); else FREE_CPUS+=("${cpu}"); fi
done < <(cpu_usage "${SAMPLE_SECONDS}")
echo "busy CPUs (skipped): ${BUSY_LIST[*]:-none}"
echo "free CPUs: ${#FREE_CPUS[@]}"

N_WORKERS=$(( ${#FREE_CPUS[@]} / CORES_PER_JOB ))
[ "${N_WORKERS}" -eq 0 ] && { echo "No free CPUs (need ${CORES_PER_JOB} per job)"; exit 1; }
if [ "${#GPU_IDS[@]}" -gt 0 ]; then
    N_GPU_SLOTS=$(( ${#GPU_IDS[@]} * JOBS_PER_GPU ))
    if [ "${N_WORKERS}" -gt "${N_GPU_SLOTS}" ]; then N_WORKERS="${N_GPU_SLOTS}"; fi
fi
WORKER_CPUS=()               # WORKER_CPUS[w] = "c1,c2,..." (CORES_PER_JOB CPUs)
for (( w = 0; w < N_WORKERS; w++ )); do
    group=("${FREE_CPUS[@]:$(( w * CORES_PER_JOB )):${CORES_PER_JOB}}")
    WORKER_CPUS+=("$(IFS=,; echo "${group[*]}")")
done

# ---------------------------------------------------------------------------
# Job list from index.csv: "<model> <series> <n_channels> <pred_len>", largest estimated cost first
# ---------------------------------------------------------------------------
mapfile -t JOBS < <(python - "${INDEX}" "${MODELS}" "${SERIES}" "${PRED_LENS}" "${MAX_CROSS_CHANNELS}" <<'EOF'
import sys
import pandas as pd
index, models, series = sys.argv[1], sys.argv[2].split(), sys.argv[3].split()
preds, max_cross = [int(p) for p in sys.argv[4].split()], int(sys.argv[5])
df = pd.read_csv(index)
if series:
    missing = set(series) - set(df["name"])
    if missing:
        sys.exit(f"not in index.csv: {sorted(missing)}")
    df = df[df["name"].isin(series)]
jobs = []
for r in df.itertuples():
    C = int(r.n_channels)
    for m in models:
        if m == "gam_cross" and C > max_cross:
            continue
        for h in preds:
            cost = h * (C ** 3 if m == "gam_cross" else C) * (0.1 if m == "dlinear_autoreg" else 1)
            jobs.append((cost, m, r.name, C, h))
for _, m, n, C, h in sorted(jobs, reverse=True):
    print(m, n, C, h)
EOF
)
[ "${#JOBS[@]}" -eq 0 ] && { echo "No jobs (check MODELS / SERIES / index.csv)"; exit 1; }

job_cmd() {   # prints the python command for one job
    local model=$1 name=$2 pred=$3
    case "${model}" in
        dlinear_autoreg)
            echo python "${PROBTS_REPO}/run.py" --config "${CFG_DIR}/dlinear_autoreg.yaml" \
                --seed_everything "${SEED}" ${DLINEAR_DEVICE} \
                --trainer.default_root_dir "${LOG_DIR}/${model}" \
                --data.data_manager.init_args.path "${DATA_DIR}" \
                --data.data_manager.init_args.dataset "${name}" \
                --data.data_manager.init_args.data_path "${SUBDIR}/${name}.csv" \
                --data.data_manager.init_args.context_length "${CTX_LEN}" \
                --data.data_manager.init_args.prediction_length "${pred}" ;;
        gam|gam_cross)
            local gcfg="${CFG_DIR}/gams_autoreg.yaml"
            [ "${model}" == "gam_cross" ] && gcfg="${CFG_DIR}/gams_autoreg_cross.yaml"
            echo python "${THIS_REPO}/src/run_commands/run_gams_on_probts.py" \
                --probts_config "${CFG_DIR}/dlinear_autoreg.yaml" --gam_config "${gcfg}" \
                --seed "${SEED}" --data_path "${DATA_DIR}" --root_dir "${LOG_DIR}/${model}" \
                --dataset "${name}" --data_file "${SUBDIR}/${name}.csv" --split_val true \
                --context_length "${CTX_LEN}" --prediction_length "${pred}" ;;
        *)
            echo "unknown model ${model}" >&2; return 1 ;;
    esac
}

QUEUE="${JOB_LOG_DIR}/.queue_counter"

next_job() {  # atomically take the next job index from the shared counter
    (
        flock -x 9
        local i
        i=$(cat "${QUEUE}")
        echo $(( i + 1 )) > "${QUEUE}"
        echo "${i}"
    ) 9>"${QUEUE}.lock"
}

wait_until_free() {  # worker w: wait while its CPUs are busy; exit 1 after MAX_WAIT seconds
    local w=$1 cpus=$2 waited=0
    [ "${RECHECK}" == "1" ] || return 0
    while cpus_busy "${cpus}"; do
        if (( waited >= MAX_WAIT )); then
            echo "[$(date '+%F %T')] worker ${w} (cpus ${cpus}) STOP: CPUs busy for ${waited}s"
            return 1
        fi
        echo "[$(date '+%F %T')] worker ${w} (cpus ${cpus}) WAIT: CPUs busy, recheck in ${RECHECK_WAIT}s"
        sleep "${RECHECK_WAIT}"
        waited=$(( waited + RECHECK_WAIT + SAMPLE_SECONDS ))
    done
    return 0
}

worker() {    # worker w: pinned to its own CPUs (and GPU, if any), takes jobs until the queue is empty
    local w=$1
    local cpus="${WORKER_CPUS[$w]}"
    local gpu=""
    [ "${#GPU_IDS[@]}" -gt 0 ] && gpu="${GPU_IDS[$(( w % ${#GPU_IDS[@]} ))]}"
    local dev="${gpu:+gpu ${gpu}, }cpus ${cpus}"
    local i model name chan pred tag log cmd
    while true; do
        if [ "${DRY_RUN}" != "1" ]; then
            wait_until_free "${w}" "${cpus}" || break        # before taking a job: none is lost
        fi
        i=$(next_job)
        [ "${i}" -ge "${#JOBS[@]}" ] && break
        read -r model name chan pred <<< "${JOBS[$i]}"
        tag="${model}__${name}__pred${pred}"
        log="${JOB_LOG_DIR}/${tag}.log"
        cmd=$(job_cmd "${model}" "${name}" "${pred}")
        if [ "${DRY_RUN}" == "1" ]; then
            echo "[worker ${w} | ${dev}] job ${i} ${tag} (C=${chan}): ${cmd}"
            continue
        fi
        echo "[$(date '+%F %T')] worker ${w} (${dev}) START ${tag}"
        echo "${tag}" >> "${JOB_LOG_DIR}/started.txt"
        CUDA_VISIBLE_DEVICES="${gpu}" taskset -c "${cpus}" ${cmd} > "${log}" 2>&1
        local rc=$?
        if [ "${rc}" -eq 0 ]; then
            echo "[$(date '+%F %T')] worker ${w} DONE  ${tag}"
        else
            echo "[$(date '+%F %T')] worker ${w} FAIL  ${tag} (exit ${rc}, see ${log})"
            echo "${tag} ${rc}" >> "${JOB_LOG_DIR}/failed.txt"
        fi
    done
}

if [ "${#GPU_IDS[@]}" -gt 0 ]; then
    echo "${#JOBS[@]} jobs, ${N_WORKERS} workers (GPUs ${GPU_IDS[*]}, up to ${JOBS_PER_GPU} per GPU) x ${CORES_PER_JOB} CPU cores"
else
    echo "${#JOBS[@]} jobs, ${N_WORKERS} workers (CPU only) x ${CORES_PER_JOB} CPU cores"
fi
for (( w = 0; w < N_WORKERS; w++ )); do
    g=""; [ "${#GPU_IDS[@]}" -gt 0 ] && g="gpu ${GPU_IDS[$(( w % ${#GPU_IDS[@]} ))]}, "
    echo "  worker ${w}: ${g}cpus ${WORKER_CPUS[$w]}"
done
echo "models: ${MODELS}; prediction lengths: ${PRED_LENS}; output: ${LOG_DIR}"
rm -f "${JOB_LOG_DIR}/failed.txt" "${JOB_LOG_DIR}/started.txt"
echo 0 > "${QUEUE}"

for (( w = 0; w < N_WORKERS && w < ${#JOBS[@]}; w++ )); do
    worker "${w}" &
done
wait
rm -f "${QUEUE}" "${QUEUE}.lock"
[ "${DRY_RUN}" == "1" ] && exit 0

NOT_RUN=()
for job in "${JOBS[@]}"; do
    read -r _m _n _c _p <<< "${job}"
    t="${_m}__${_n}__pred${_p}"
    grep -qxF "${t}" "${JOB_LOG_DIR}/started.txt" 2>/dev/null || NOT_RUN+=("${t}")
done
if [ "${#NOT_RUN[@]}" -gt 0 ]; then
    echo "Not run (all workers stopped on busy CPUs): ${NOT_RUN[*]}"
    printf '%s\n' "${NOT_RUN[@]}" > "${JOB_LOG_DIR}/not_run.txt"
fi
if [ -s "${JOB_LOG_DIR}/failed.txt" ]; then
    echo "Failed jobs (tag, exit code):"; cat "${JOB_LOG_DIR}/failed.txt"
elif [ "${#NOT_RUN[@]}" -eq 0 ]; then
    echo "All jobs finished."
fi