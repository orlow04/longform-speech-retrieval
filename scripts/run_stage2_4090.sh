#!/usr/bin/env bash
# Stage 2 on the 4090 (lab150): SENSE, LCO-Embedding-Omni-3B and Ovis-Omni-Embedding-3B
# screened end to end, on native (CORAAL-QA) and assembled (Spoken-SQuAD, SPIRAL) long
# recordings at equal haystack lengths. docs/PLAN.md, "Stage 2". Run from the repo root,
# inside tmux (it takes most of a night), after `git pull`:
#
#   bash scripts/run_stage2_4090.sh              # retrieval, then generation
#   bash scripts/run_stage2_4090.sh retrieval    # data, builds, embedder check, retrieval
#   bash scripts/run_stage2_4090.sh rag          # generation + judge on the newest retrieval
#
# Each phase ends with a tarball in results/ to send back. Re-running is safe: downloads,
# builds, ASR, window embeddings and generated answers are cached, so an interrupted run
# resumes (for the rag phase: pass the directory, see below).
set -euo pipefail
export PYTHONUNBUFFERED=1   # output goes through tee

PHASE="${1:-all}"
[[ "$PHASE" == all || "$PHASE" == retrieval || "$PHASE" == rag ]] || {
    echo "unknown phase: $PHASE (all, retrieval, rag)"; exit 1; }
CONFIG=configs/stage2_4090.yaml
CLASP_ROOT="${CLASP_ROOT:-/timevoz/CLASP}"
STAMP="$(date +%Y%m%d-%H%M%S)"
mkdir -p logs results
LOG="logs/stage2_4090_$STAMP.log"
exec > >(tee -a "$LOG") 2>&1

newest() { find runs -maxdepth 1 -name "$1" | sort | tail -n 1; }

echo "== environment"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
free_gb=$(df -Pk . | awk 'NR==2 {print int($4 / 1048576)}')
echo "free disk: ${free_gb} GB (models ~55 GB in the Hugging Face cache, CORAAL ~12 GB)"
[[ "$free_gb" -ge 40 ]] || echo "WARNING: under 40 GB free here; check the HF cache's disk too"
command -v uv >/dev/null || {
    echo "uv not found: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
uv sync --extra clasp --extra cascade --extra embed --extra rag --extra dev

echo "== tests"
uv run pytest -q

if [[ "$PHASE" == all || "$PHASE" == retrieval ]]; then
    echo "== data"
    uv run python scripts/download_coraal.py     # CORAAL-QA + its 5 components; skips present
    uv run python scripts/download_spiral.py     # from the pilot: verified, not refetched
    mkdir -p data/datasets/spoken_squad data/datasets/squad
    [[ -f data/datasets/spoken_squad/spoken_test-v1.1.json ]] || curl -fsSL -o \
        data/datasets/spoken_squad/spoken_test-v1.1.json \
        https://raw.githubusercontent.com/Chia-Hsuan-Lee/Spoken-SQuAD/master/spoken_test-v1.1.json
    [[ -f data/datasets/squad/dev-v1.1.json ]] || curl -fsSL -o data/datasets/squad/dev-v1.1.json \
        https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json
    [[ -d "$CLASP_ROOT/data/datasets/spoken_squad/dev_wav" ]] || {
        echo "missing $CLASP_ROOT/data/datasets/spoken_squad/dev_wav"; exit 1; }

    echo "== builds"   # CORAAL-QA; answers into the pilot's builds; SPIRAL key sentences timed
    uv run python scripts/build_longaudio.py --config "$CONFIG"
    for b in coraal_native squad_dev spiral_sentence; do
        echo "-- $b"; python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['counts'])" \
            "data/builds/longaudio/$b/build.json" || true
    done

    echo "== embedder check (LibriSpeech dev-clean; picks Ovis's input format)"
    uv run python scripts/check_embedders.py --config "$CONFIG" --n 1000

    echo "== retrieval"
    rc=0
    time uv run python scripts/run_longaudio.py --config "$CONFIG" || rc=$?
    [[ $rc -eq 0 ]] || { echo "retrieval failed: exit code $rc (137 = out of memory)"; exit "$rc"; }
    summary=$(newest '*_longaudio_summary.tsv')
    ret=$(basename "$summary" _longaudio_summary.tsv)
    column -t "$summary" | cut -c1-200
    tar czf "results/stage2_retrieval_$STAMP.tar.gz" --exclude='embeddings.npz' \
        "$LOG" runs/"$ret"_* "$(newest '*_embedder_check.json')" \
        data/builds/longaudio/{coraal_native,squad_dev,spiral_sentence}/build.json
    echo "send back: $(pwd)/results/stage2_retrieval_$STAMP.tar.gz"
fi

if [[ "$PHASE" == all || "$PHASE" == rag ]]; then
    echo "== generation (Voxtral) and judging (Qwen2.5-7B-Instruct)"
    # To resume an interrupted run instead:
    #   uv run python scripts/run_rag.py --config configs/stage2_4090.yaml --resume runs/<stamp>_rag
    rc=0
    time uv run python scripts/run_rag.py --config "$CONFIG" || rc=$?
    [[ $rc -eq 0 ]] || { echo "rag failed: exit code $rc; resume with --resume $(newest '*_rag')"
                         exit "$rc"; }
    rag=$(newest '*_rag')
    column -t -s $'\t' "$rag/summary.tsv" | cut -c1-200
    tar czf "results/stage2_rag_$STAMP.tar.gz" "$LOG" "$rag"
    echo "send back: $(pwd)/results/stage2_rag_$STAMP.tar.gz"
fi
echo "  e.g. from the Mac: scp 'lab150:$(pwd)/results/stage2_*_$STAMP.tar.gz' ~/dev/lsr/results/"
