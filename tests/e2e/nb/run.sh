#!/usr/bin/env bash
# End-to-end Nb run: vc-relax -> scf/ph/q2r/matdyn -> bands -> EPW stage 1 -> EPW stage 2 -> analysis.
#
#   ./run.sh                 # everything, in ./run
#   ./run.sh epw_base        # start from a step (earlier steps must have run)
#   NP=4 RUN=/scratch/nb ./run.sh
#
# Environment: NP (MPI processes, default 8), MPIRUN (default "mpirun -np $NP"),
#              RUN (run folder, default ./run), PYTHON (default python), QE_BIN (folder of the
#              QE executables, default: found on PATH), EPW_PP (EPW's pp.py, default next to epw.x).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN="${RUN:-$HERE/run}"
NP="${NP:-8}"
MPIRUN="${MPIRUN:-mpirun -np $NP}"
PYTHON="${PYTHON:-python}"
if [[ -n "${QE_BIN:-}" ]]; then export PATH="$QE_BIN:$PATH"; fi
# epw.x (Intel Fortran) segfaults in vmewan2bloch_batch with the default 8 MB stack
ulimit -s unlimited 2>/dev/null || echo "warning: could not raise the stack limit (ulimit -s $(ulimit -s))"
EPW_PP="${EPW_PP:-$(dirname "$(command -v epw.x)")/../EPW/bin/pp.py}"
[[ -f "$EPW_PP" ]] || EPW_PP="$(dirname "$(command -v epw.x)")/pp.py"

STEPS=(relax phonons pp bands post_ph epw_base epw_fine analyze)
FROM="${1:-relax}"

gen() { "$PYTHON" "$HERE/generate.py" "$1" --run "$RUN"; }

# run DIR OUTPUT COMMAND...: run in $RUN/DIR, stop on a non-zero exit or a QE error banner
run() {
    local name="$1/$2" dir="$RUN/$1" out="$2"; shift 2
    local t0=$SECONDS
    printf '  %-34s' "$name"
    if ! (cd "$dir" && "$@" > "$out" 2>&1) || grep -q '%%%%%%%%' "$dir/$out"; then
        echo "FAILED"; echo "----- tail of $dir/$out"; tail -n 30 "$dir/$out"; exit 1
    fi
    echo "$((SECONDS - t0)) s"
}
# like run, and also require QE's "JOB DONE." (pw.x, ph.x)
run_done() {
    run "$@"
    grep -q 'JOB DONE' "$RUN/$1/$2" || { echo "  no 'JOB DONE' in $RUN/$1/$2"; tail -n 30 "$RUN/$1/$2"; exit 1; }
}

step_relax() {
    gen relax
    run_done relax Nb_relax.out $MPIRUN pw.x -nk 4 -in Nb_relax.in
}
step_phonons() {
    gen phonons
    run_done phonons Nb_scf.out $MPIRUN pw.x -nk 4 -in Nb_scf.in
    run_done phonons Nb_ph.out  $MPIRUN ph.x -nk 4 -in Nb_ph.in
    run      phonons q2r.out    sh -c 'q2r.x < q2r.in'
}
step_pp() {  # collect dvscf and dyn files into phonons/save for EPW
    run phonons pp.out sh -c "echo nb | $PYTHON '$EPW_PP'"
    [[ -d "$RUN/phonons/save" ]] || { echo "  pp.py made no save/ folder"; exit 1; }
}
step_bands() {
    run_done bands Nb_scf.out   $MPIRUN pw.x -nk 4 -in Nb_scf.in
    run_done bands Nb_bands.out $MPIRUN pw.x -nk 4 -in Nb_bands.in
    run      bands bandsx.out   sh -c 'bands.x < Nb_bandsx.in'
}
step_post_ph() {
    gen post_ph
    run phonons matdyn.out     sh -c 'matdyn.x < matdyn.in'
    run phonons matdyn_dos.out sh -c 'matdyn.x < matdyn_dos.in'
}
step_epw_base() {
    run_done epw Nb_scf.out      $MPIRUN pw.x -nk 4 -in Nb_scf.in
    run_done epw Nb_nscf.out     $MPIRUN pw.x -nk 4 -in Nb_nscf.in
    run      epw Nb_epw_base.out $MPIRUN epw.x -nk "$NP" -in Nb_epw_base.in
}
step_epw_fine() {
    run epw Nb_epw_fine.out $MPIRUN epw.x -nk "$NP" -in Nb_epw_fine.in
}
step_analyze() {
    gen analyze
}

started=0
for s in "${STEPS[@]}"; do
    [[ "$s" == "$FROM" ]] && started=1
    if (( started )); then echo "== $s"; "step_$s"; fi
done
(( started )) || { echo "unknown step '$FROM'; steps: ${STEPS[*]}"; exit 2; }
echo "done: $RUN (summary.json)"
