#!/usr/bin/env bash
# Stage 2b on the 4090 (lab150): the three controls stage 2 left open (docs/STAGE2.md, "Next";
# docs/PLAN.md, "Stage 2b").
#
#   1. Native or style: CORAAL haystacks whose filler comes from other CORAAL interviews
#      (build coraal_cross), retrieval and generation.
#   2. Model size: each embedder's own text side over the window transcripts (arms
#      <embedder>_text_clean / _text_asr).
#   3. Judge: prompt v2, which does not vote with the words "yes"/"no". Stage 2's 17,100
#      answers are regraded with it (grades_v2.jsonl next to the originals).
#
# It reuses stage 2's builds, window and question embeddings, and ASR, so it needs them on
# this machine (no downloads, no audio embedding). About 2-3 hours. Run from the repo root,
# after `git pull`, detached so that a dropped connection cannot stop it:
#
#   tmux new -d -s stage2b 'bash scripts/run_stage2b_4090.sh; echo "exit code $?"; exec bash'
#   tail -f logs/stage2b_4090_*.log
set -euo pipefail
export PYTHONUNBUFFERED=1   # output goes through tee

CONFIG=configs/stage2b_4090.yaml
STAGE2_RAG="${STAGE2_RAG:-runs/20261201-143025_rag}"   # stage 2's generation run
STAMP="$(date +%Y%m%d-%H%M%S)"
mkdir -p logs results
LOG="logs/stage2b_4090_$STAMP.log"
exec > >(tee -a "$LOG") 2>&1

newest() { find runs -maxdepth 1 -name "$1" | sort | tail -n 1; }

echo "== environment"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
[[ -f "$STAGE2_RAG/answers.jsonl" ]] || {
    echo "missing $STAGE2_RAG/answers.jsonl: set STAGE2_RAG to stage 2's runs/<stamp>_rag"; exit 1; }
for b in coraal_native squad_dev spiral_sentence; do
    [[ -d "data/builds/longaudio/$b/cache" ]] || {
        echo "missing data/builds/longaudio/$b/cache: run scripts/run_stage2_4090.sh first"; exit 1; }
done
uv sync --extra clasp --extra cascade --extra embed --extra rag --extra dev

echo "== tests"
uv run pytest -q

echo "== retrieval: native builds, the assembled CORAAL control, text-side arms"
rc=0
time uv run python scripts/run_longaudio.py --config "$CONFIG" || rc=$?
[[ $rc -eq 0 ]] || { echo "retrieval failed: exit code $rc (137 = out of memory)"; exit "$rc"; }
summary=$(newest '*_longaudio_summary.tsv')
ret=$(basename "$summary" _longaudio_summary.tsv)
column -t "$summary" | cut -c1-200

echo "== regrade stage 2's answers with judge prompt v2 ($STAGE2_RAG)"
rc=0
time uv run python scripts/run_rag.py --resume "$STAGE2_RAG" --stage judge --judge-prompt v2 \
    || rc=$?
[[ $rc -eq 0 ]] || { echo "regrade failed: exit code $rc (rerun the same command to resume)"
                     exit "$rc"; }

echo "== generation on the assembled CORAAL control (Voxtral; judge prompt v2)"
rc=0
time uv run python scripts/run_rag.py --config "$CONFIG" --retrieval "$ret" || rc=$?
[[ $rc -eq 0 ]] || { echo "rag failed: exit code $rc; resume with: uv run python" \
                     "scripts/run_rag.py --config $CONFIG --resume $(newest '*_rag')"
                     exit "$rc"; }
rag=$(newest '*_rag')
column -t -s $'\t' "$rag/summary_v2.tsv" | cut -c1-200

echo "== pack"
tar czf "results/stage2b_$STAMP.tar.gz" --exclude='embeddings.npz' \
    "$LOG" runs/"$ret"_* "$rag" \
    "$STAGE2_RAG"/grades_v2.jsonl "$STAGE2_RAG"/summary_v2.json "$STAGE2_RAG"/summary_v2.tsv \
    "$STAGE2_RAG"/judge_check_v2.json "$STAGE2_RAG"/pipeline_*.md
echo "send back: $(pwd)/results/stage2b_$STAMP.tar.gz"
echo "  from the Mac: scp 'lab150:$(pwd)/results/stage2b_$STAMP.tar.gz' ~/dev/lsr/results/"
