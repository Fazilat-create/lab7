#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# tune — подбор параметров OpenMP; main — основное исследование.
# quick — короткая проверка самого скрипта.
stage=${1:-tune}
case "$stage" in
    tune|main|quick) ;;
    *) echo "Usage: bash run.sh tune|main|quick"; exit 1 ;;
esac

if [ "$(nproc)" -lt 4 ]; then
    echo "Four logical CPUs are required."
    exit 1
fi

mkdir -p bin data results
g++ -O2 creator.cpp -o bin/creator
g++ -O2 smooth.cpp -o bin/smooth
g++ -O2 -fopenmp smooth_omp.cpp -o bin/smooth_omp
mpic++ -O2 smooth_mpi.cpp -o bin/smooth_mpi
mpic++ -O2 -fopenmp smooth_hybrid.cpp -o bin/smooth_hybrid

export OMP_DYNAMIC=false
export OMP_PROC_BIND=false
export LC_ALL=C

{
    date -Is
    nproc
    lscpu || true
    g++ --version
    mpirun --version
} > "results/system_${stage}.txt"

csv="results/${stage}.csv"
if [ ! -f "$csv" ]; then
    echo 'repeat,method,m,n,d,processes,threads,schedule,iterations,time_seconds' > "$csv"
fi

# Одинаковое входное изображение для всех версий.
prepare_image(){
    n=$1
    ./bin/creator "$n" "$n" bench
    input="data/image_${n}x${n}_bench.dat"
    # При d=1 все пиксели этого изображения должны стать тёмными.
    sed '2,$s/1/0/g' "$input" > results/expected.dat
}

# Один запуск программы и запись результата после проверки.
measure(){
    local method=$1 p=$2 t=$3 schedule=$4 repeat=$5
    local output=results/output.dat
    local key="$repeat,$method,$n,$n,1,$p,$t,\"$schedule\","
    local result line cm cn1 cn2 cd cp ct iterations seconds cs

    # При повторном запуске пропускаем уже записанные измерения.
    if grep -Fq -- "$key" "$csv"; then
        return
    fi

    echo "$stage: ${n}x${n}, $method, processes=$p, threads=$t, schedule=$schedule, repeat=$repeat"
    case "$method" in
        seq)
            result=$(./bin/smooth "$input" 1 "$output")
            ;;
        omp)
            result=$(OMP_SCHEDULE="$schedule" ./bin/smooth_omp "$input" 1 "$output" "$t")
            ;;
        mpi)
            result=$(mpirun --use-hwthread-cpus --bind-to none -np "$p" ./bin/smooth_mpi "$input" 1 "$output")
            ;;
        hybrid)
            result=$(OMP_SCHEDULE="$schedule" mpirun --use-hwthread-cpus --bind-to none -np "$p" ./bin/smooth_hybrid "$input" 1 "$output" "$t")
            ;;
    esac

    line=$(printf '%s\n' "$result" | tail -n 1)
    IFS=, read -r cm cn1 cn2 cd cp ct iterations seconds cs <<< "$line"

    # Для квадратного тестового изображения ожидается n итераций.
    if [ "$cm,$cn1,$cn2,$cd,$cp,$ct,$iterations" != "$method,$n,$n,1,$p,$t,$n" ]; then
        echo "Unexpected result: $line"
        exit 1
    fi
    if [[ ! "$seconds" =~ ^[0-9]+\.[0-9]+$ ]]; then
        echo "Invalid time: $line"
        exit 1
    fi
    if [ "$method" = omp ] || [ "$method" = hybrid ]; then
        if [ "$cs" != "\"$schedule\"" ]; then
            echo "Unexpected schedule: $line"
            exit 1
        fi
    fi
    if ! cmp -s results/expected.dat "$output"; then
        echo "Incorrect image: $method"
        exit 1
    fi

    echo "$key$iterations,$seconds" >> "$csv"
    echo "  OK: $seconds s"
}

if [ "$stage" = quick ]; then
    prepare_image 32
    measure seq    1 1 none      1
    measure omp    1 4 dynamic,1 1
    measure mpi    4 1 none      1
    measure hybrid 2 2 guided,2  1
elif [ "$stage" = tune ]; then
    prepare_image 1024
    # Сравниваем режимы и размеры порций на одном размере задачи.
    for repeat in 1 2 3; do
        measure seq 1 1 none "$repeat"
        for t in 1 2 4; do
            for schedule in static static,1 static,16 static,64 dynamic,1 dynamic,16 dynamic,64 guided,1 guided,16 guided,64; do
                measure omp 1 "$t" "$schedule" "$repeat"
            done
        done
    done
else
    # Выбираем минимальную медиану трёх замеров для каждого числа потоков.
    best=$(python3 - <<'PY'
import csv
from statistics import median

schedules = ["static", "static,1", "static,16", "static,64",
             "dynamic,1", "dynamic,16", "dynamic,64",
             "guided,1", "guided,16", "guided,64"]
with open("results/tune.csv", newline="") as f:
    rows = list(csv.DictReader(f))

for t in (1, 2, 4):
    times = {}
    for s in schedules:
        group = [r for r in rows if r["method"] == "omp"
                 and int(r["threads"]) == t and r["schedule"] == s]
        if len(group) != 3 or {int(r["repeat"]) for r in group} != {1, 2, 3}:
            raise SystemExit("Finish the tune stage first.")
        times[s] = median(float(r["time_seconds"]) for r in group)
    print(min(times, key=times.get))
PY
)
    readarray -t best_schedules <<< "$best"
    # Сохраняем выбранные настройки для воспроизводимости.
    selection=$(printf 'threads,schedule\n1,"%s"\n2,"%s"\n4,"%s"\n' "${best_schedules[@]}")
    if [ -f results/best_schedules.csv ] &&
       [ "$(cat results/best_schedules.csv)" != "$selection" ]; then
        echo "Selected schedules differ from the previous main run."
        exit 1
    fi
    printf '%s\n' "$selection" > results/best_schedules.csv
    cat results/best_schedules.csv

    # Выбор режима по числу потоков в процессе.
    for n in 256 512 1024 2048; do
        prepare_image "$n"
        for repeat in 1 2 3; do
            measure seq 1 1 none "$repeat"
            measure omp 1 1 "${best_schedules[0]}" "$repeat"
            measure omp 1 2 "${best_schedules[1]}" "$repeat"
            measure omp 1 4 "${best_schedules[2]}" "$repeat"

            for p in 1 2 4; do
                measure mpi "$p" 1 none "$repeat"
            done

            measure hybrid 1 1 "${best_schedules[0]}" "$repeat"
            measure hybrid 1 2 "${best_schedules[1]}" "$repeat"
            measure hybrid 2 1 "${best_schedules[0]}" "$repeat"
            measure hybrid 1 4 "${best_schedules[2]}" "$repeat"
            measure hybrid 2 2 "${best_schedules[1]}" "$repeat"
            measure hybrid 4 1 "${best_schedules[0]}" "$repeat"
        done
    done
fi

echo "Finished: $csv"
wc -l "$csv"
