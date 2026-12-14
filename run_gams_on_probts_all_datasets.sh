#!/usr/bin/env bash
# Experiment 3: GAM (ec), autoregressive, no teacher forcing, on all ProbTS
# datasets: 5 short-term + 9 long-term x 4 horizons = 41 runs, in parallel on CPU or GPU.
#   short-term : context = prediction = 24 (solar, electricity, traffic),
#                30 (exchange, wiki)
#   long-term  : context 96; prediction 96/192/336/720
#                (illness_ltsf: 24/36/48/60)
#
# Usage:
#   ./run_gams_on_probts_all_datasets.sh [gam_config.yaml]
#
# Device:
#   GPUS=""            (default) CPU only, as before: JAX_PLATFORMS=cpu, one worker per CORES_PER_JOB CPUs
#   GPUS="0 1"         GPU ids to use (as nvidia-smi numbers them): worker w runs on
#                      GPUS[w mod n_gpus] (CUDA_VISIBLE_DEVICES=<id>), JAX preallocation off,
#                      so several runs share a GPU; JAX must see a GPU on every id (checked at start)
#   JOBS_PER_GPU=4     runs at the same time on each GPU -> workers = n_gpus * JOBS_PER_GPU
#                      (limited to the number of free CPU groups; each run also needs a CPU)
#   GPU_MEM_FRACTION=  optional cap on the GPU memory of one run (e.g. 0.2); empty = as needed
#
# Other environment variables (optional):
#   TOTAL_CPUS=45      CPUs considered (FIRST_CPU .. FIRST_CPU+TOTAL_CPUS-1)
#   CORES_PER_JOB=1    cores per run
#   FIRST_CPU=0        first CPU id considered
#   BUSY_PCT=30        a CPU whose use by other processes is above this (%) is skipped
#   SAMPLE_SECONDS=5   length of the CPU-use measurement
#   RECHECK=1          before each job, re-measure the worker's CPUs; if busy, wait
#   RECHECK_WAIT=60    seconds between re-measurements of a busy worker
#   MAX_WAIT=3600      a worker whose CPUs stay busy this long stops (its jobs go to others);
#                      jobs never started are listed in job_logs/not_run.txt
#   DATASETS="etth1 exchange"   run only these config dirs (names as in JOBS: etth1, ettm2,
#                      exchange_ltsf, illness_ltsf, weather_ltsf, ..., stsf: exchange, solar, ...)
#   LOG_DIR=...        output folder (default ptsbenchmark/log_dir_gams)
#   SEED=0
#   DRY_RUN=1          only print the CPU measurement, the commands and the worker assignment
#
# Cross-channel GAM on the small datasets, on both GPUs:
#   GPUS="0 1" DATASETS="etth1 etth2 ettm1 ettm2 exchange_ltsf illness_ltsf exchange" \
#       ./run_gams_on_probts_all_datasets.sh src/configs/gams/gams_autoreg_probts_cross.yaml
#
# CPU selection (as run_gams_on_dysts_all_systems.sh): the use of every considered CPU is
# measured over SAMPLE_SECONDS (/proc/stat); CPUs above BUSY_PCT are left out; the free CPUs
# are split into workers of CORES_PER_JOB CPUs. With RECHECK=1 a worker measures its CPUs again
# before each job and waits while they are busy; after MAX_WAIT seconds it stops.
# Scheduling: jobs from (roughly) largest to smallest in one shared queue; each worker is
# pinned to its own CPUs (taskset) and takes the next job when free (counter file + flock).
# Thread pools (XLA, torch, BLAS) are limited to CORES_PER_JOB.
#
# Output: <LOG_DIR>/<dataset>_<model>_CTX.._PRED.._seed0/
#         <LOG_DIR>/job_logs/<dataset>_ctx<c>_pred<p>.log   (stdout + stderr of each run)

THIS_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROBTS_REPO="${THIS_REPO}/ptsbenchmark"
GAM_CONFIG="${1:-${THIS_REPO}/src/configs/gams/gams_autoreg_probts.yaml}"
[ -f "${GAM_CONFIG}" ] || { echo "GAM config not found: ${GAM_CONFIG}"; exit 1; }

GPUS="${GPUS:-}"
JOBS_PER_GPU="${JOBS_PER_GPU:-4}"
GPU_MEM_FRACTION="${GPU_MEM_FRACTION:-}"
TOTAL_CPUS="${TOTAL_CPUS:-45}"
CORES_PER_JOB="${CORES_PER_JOB:-1}"
FIRST_CPU="${FIRST_CPU:-0}"
BUSY_PCT="${BUSY_PCT:-30}"
SAMPLE_SECONDS="${SAMPLE_SECONDS:-5}"
RECHECK="${RECHECK:-1}"
RECHECK_WAIT="${RECHECK_WAIT:-60}"
MAX_WAIT="${MAX_WAIT:-3600}"
DRY_RUN="${DRY_RUN:-0}"
SEED="${SEED:-0}"

DATA_DIR="${PROBTS_REPO}/datasets"
LOG_DIR="${LOG_DIR:-${PROBTS_REPO}/log_dir_gams}"
JOB_LOG_DIR="${LOG_DIR}/job_logs"
CONFIG_BASE="${THIS_REPO}/src/configs"
SCRIPT="${THIS_REPO}/src/run_commands/run_gams_on_probts.py"

export PYTHONPATH="${THIS_REPO}/src:${PROBTS_REPO}:${PYTHONPATH:-}"
export KERAS_BACKEND=jax
read -r -a GPU_IDS <<< "${GPUS}"
if [ "${#GPU_IDS[@]}" -eq 0 ]; then                 # CPU only
    export JAX_PLATFORMS=cpu
    export CUDA_VISIBLE_DEVICES=""
else                                                 # GPU: JAX picks the GPU set per job
    unset JAX_PLATFORMS
    export XLA_PYTHON_CLIENT_PREALLOCATE=false       # allocate as needed: several runs per GPU
    if [ -n "${GPU_MEM_FRACTION}" ]; then
        export XLA_PYTHON_CLIENT_MEM_FRACTION="${GPU_MEM_FRACTION}"
    fi
fi
# limit CPU thread pools to the cores of one worker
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
# Job list, roughly largest first. Format: "<kind> <config dir> <context> <prediction>"
#   kind = stsf (src/configs/stsf/<dir>) | ltsf (src/configs/ltsf/<dir>)
# ---------------------------------------------------------------------------
JOBS=(
    "ltsf traffic_ltsf 96 720"      "ltsf traffic_ltsf 96 336"      "ltsf electricity_ltsf 96 720"
    "ltsf traffic_ltsf 96 192"      "ltsf electricity_ltsf 96 336"  "stsf wiki 30 30"
    "ltsf traffic_ltsf 96 96"       "ltsf electricity_ltsf 96 192"  "stsf traffic 24 24"
    "ltsf weather_ltsf 96 720"      "ltsf electricity_ltsf 96 96"   "ltsf ettm1 96 720"
    "ltsf ettm2 96 720"             "stsf electricity 24 24"        "ltsf weather_ltsf 96 336"
    "ltsf ettm1 96 336"             "ltsf ettm2 96 336"             "stsf solar 24 24"
    "ltsf weather_ltsf 96 192"      "ltsf ettm1 96 192"             "ltsf ettm2 96 192"
    "ltsf weather_ltsf 96 96"       "ltsf ettm1 96 96"              "ltsf ettm2 96 96"
    "ltsf etth1 96 720"             "ltsf etth2 96 720"             "ltsf exchange_ltsf 96 720"
    "ltsf etth1 96 336"             "ltsf etth2 96 336"             "ltsf exchange_ltsf 96 336"
    "ltsf etth1 96 192"             "ltsf etth2 96 192"             "ltsf exchange_ltsf 96 192"
    "ltsf etth1 96 96"              "ltsf etth2 96 96"              "ltsf exchange_ltsf 96 96"
    "stsf exchange 30 30"
    "ltsf illness_ltsf 96 60"       "ltsf illness_ltsf 96 48"       "ltsf illness_ltsf 96 36"
    "ltsf illness_ltsf 96 24"
)


# optional subset: DATASETS="name1 name2 ..." keeps the jobs whose config dir is listed
if [ -n "${DATASETS:-}" ]; then
    KEEP=()
    for job in "${JOBS[@]}"; do
        read -r _kind _name _ctx _pred <<< "${job}"
        [[ " ${DATASETS} " == *" ${_name} "* ]] && KEEP+=("${job}")
    done
    JOBS=("${KEEP[@]}")
    [ "${#JOBS[@]}" -eq 0 ] && { echo "No jobs left for DATASETS=${DATASETS}"; exit 1; }
fi

job_cmd() {   # prints the python command for one job
    local kind=$1 name=$2 ctx=$3 pred=$4
    local extra=""
    [ "${kind}" == "ltsf" ] && extra="--dataset ${name} --max_epochs 50"
    echo python "${SCRIPT}" --probts_config "${CONFIG_BASE}/${kind}/${name}/dlinear_autoreg.yaml" \
        --gam_config "${GAM_CONFIG}" --seed "${SEED}" \
        --data_path "${DATA_DIR}" --root_dir "${LOG_DIR}" --split_val true \
        --context_length "${ctx}" --prediction_length "${pred}" ${extra}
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
    local i kind name ctx pred tag log cmd
    while true; do
        if [ "${DRY_RUN}" != "1" ]; then
            wait_until_free "${w}" "${cpus}" || break        # before taking a job: none is lost
        fi
        i=$(next_job)
        [ "${i}" -ge "${#JOBS[@]}" ] && break
        read -r kind name ctx pred <<< "${JOBS[$i]}"
        tag="${name}_ctx${ctx}_pred${pred}"
        log="${JOB_LOG_DIR}/${tag}.log"
        cmd=$(job_cmd "${kind}" "${name}" "${ctx}" "${pred}")
        if [ "${DRY_RUN}" == "1" ]; then
            echo "[worker ${w} | ${dev}] job ${i} ${tag}: ${cmd}"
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
echo "GAM config: ${GAM_CONFIG}"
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
    read -r _kind _name _ctx _pred <<< "${job}"
    t="${_name}_ctx${_ctx}_pred${_pred}"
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