#!/usr/bin/env bash
# Evaluation of the GNN (h100_mixed) and the FNO (h100_fno) against NewmarkExplicit on the cpu and on the gpu.
#
# For every load and model, GNN/evaluate.py runs twice, with the model on the gpu both times. The solvers and the
# warm starts are computed once with every pair of a linear solver of LINEAR_SOLVERS and a preconditioner of
# PRECONDITIONERS, all of them by default (cg, gmres, bicgstab; none, jacobi, ssor, ilu):
#   newmark on the gpu: NewmarkExplicitGPU (cupy) with every pair, the surrogate (once, it solves no linear system
#                       after the initial acceleration), and with every pair the warm starts from the previous
#                       increment and from the model guess. SSOR and ILU are left out, with a message, until
#                       PuggleSolvers has SSORPreconditionerGPU and ILUPreconditionerGPU and NewmarkExplicitGPU
#                       takes them; then they run without a change here
#   newmark on the cpu: NewmarkExplicit (scipy) with every pair and the same warm starts; the surrogate is skipped,
#                       it runs on the gpu whatever the solver device and is already in the gpu run. The solvers and
#                       the previous-increment warm starts do not depend on the model, so on the cpu, where they
#                       take most of the time, they are computed with the GNN only: fno_<load>_cpu has only the FNO
#                       warm starts, compare them with the solver rows of mixed_<load>_cpu
# The gpu runs go first, they take hours where the cpu runs take days: with every pair, the cpu runs take at least
# ten times as long as with CG alone. LINEAR_SOLVERS, PRECONDITIONERS or MAX_STEPS shorten them.
#
# Each run writes summary.csv, settings.json and log.txt to $OUTPUT/<model>_<load>_<newmark device>,
# e.g. fno_moving_cpu. A run that fails does not stop the others; the failed ones are listed at the end.
#
# The evaluation can be stopped at any time with Ctrl+C: started again, it continues where it stopped, losing only
# the method in progress (see GNN/evaluate.py). The same holds when the network drive drops: the evaluations that
# could not read it are listed as failed at the end, start the script again once the drive is back. Methods that
# failed otherwise, e.g. out of gpu memory, are not computed again; delete their lines from summary.csv to retry
# them.
#
# MAX_STEPS, MAX_EQ, OUTPUT_INTERVAL, OUTPUT, LINEAR_SOLVERS and PRECONDITIONERS can be given on the command line,
# e.g.
#   MAX_STEPS=200 bash run_eval.sh
#   LINEAR_SOLVERS="cg bicgstab" PRECONDITIONERS="jacobi ilu" bash run_eval.sh
# Give the same MAX_STEPS, MAX_EQ and OUTPUT_INTERVAL every time: a folder computed with other values is refused,
# use another OUTPUT for them. LINEAR_SOLVERS and PRECONDITIONERS may change between starts: the pairs not yet in a
# folder are added to it. Folders written by evaluate.py before 2026-12-10, with CG and Jacobi only, are refused.
#
# Usage: bash run_eval.sh

set -uo pipefail

DATA=/mnt/p/11212716-026-newmarkai
# the test runs were never seen in training; the validation runs chose best.pt, and the H100 evaluation used the
# test runs as well
SPLIT=testing
OUTPUT=${OUTPUT:-GNN/new_evaluation}
# store every step, so that the time histories in time_history/ have the full time resolution; the errors are
# computed on the stored steps. The solvers keep u, v, a and the forces of every stored step in memory, about 32 MB
# per step on the largest test run (800k equations): with MAX_STEPS=200 that is 6.5 GB, with all steps 60-75 GB, so
# give OUTPUT_INTERVAL=10 when MAX_STEPS is empty. On the gpu every stored step is copied to the host inside the
# timed loop, so the times grow with the stored steps: compare them only with folders of the same OUTPUT_INTERVAL
OUTPUT_INTERVAL=${OUTPUT_INTERVAL:-1}
# compute only the first MAX_STEPS steps of every run, all of them if empty. The gpu and cpu runs use the same
# steps, so their times and CG iterations compare directly; the errors are those of the first steps only
MAX_STEPS=${MAX_STEPS:-200}
# skip the runs with more equations, none if empty
MAX_EQ=${MAX_EQ:-}
# linear solvers and preconditioners of the solvers and warm starts, separated by spaces, with the names of
# GNN/evaluate.py; every pair of them is computed
LINEAR_SOLVERS=${LINEAR_SOLVERS:-cg gmres bicgstab}
PRECONDITIONERS=${PRECONDITIONERS:-none jacobi ssor ilu}

declare -A CHECKPOINTS=(
    [mixed]=GNN/checkpoints/h100_mixed/best.pt
    [fno]=GNN/checkpoints/h100_fno/best.pt
)

# one argument per name
read -ra linear_solvers <<< "$LINEAR_SOLVERS"
read -ra preconditioners <<< "$PRECONDITIONERS"
common=(--ai_device gpu --output-interval "$OUTPUT_INTERVAL" --linear_solvers "${linear_solvers[@]}"
        --preconditioners "${preconditioners[@]}")
if [[ -n $MAX_STEPS ]]; then
    common+=(--max-steps "$MAX_STEPS")
fi
if [[ -n $MAX_EQ ]]; then
    common+=(--max-eq "$MAX_EQ")
fi

failed=()
for newmark in gpu cpu; do
    for load in pulse moving; do
        for model in mixed fno; do
            out="$OUTPUT/${model}_${load}_${newmark}"
            mkdir -p "$out"
            skip=()
            if [[ $newmark == cpu ]]; then
                skip+=(--skip_surrogate)
                if [[ $model == fno ]]; then
                    skip+=(--skip_solver)
                fi
            fi
            echo "=== $model, $load load, newmark on the $newmark: $out" | tee -a "$out/log.txt"
            python GNN/evaluate.py \
                --newmark_device "$newmark" \
                --data "$DATA/data_$load/$SPLIT" \
                --checkpoint "${CHECKPOINTS[$model]}" \
                --output "$out" \
                "${common[@]}" "${skip[@]}" 2>&1 | tee -a "$out/log.txt"
            if [[ ${PIPESTATUS[0]} -ne 0 ]]; then
                failed+=("$out")
            fi
        done
    done
done

if [[ ${#failed[@]} -gt 0 ]]; then
    echo "failed: ${failed[*]}"
    exit 1
fi
echo "all evaluations finished"
