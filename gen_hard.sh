#!/usr/bin/env bash
# 用法: bash gen_hard.sh [--num N] [--min_len M] [--max_len L] [--out FILE]
# 默认: num=1000, min_len=5, max_len=50, 输出到 logic_hard.json

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

NUM=10000
MIN_LEN=5
MAX_LEN=50
OUT="./data/functionvectors/logic_hard.json"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --num)     NUM="$2";     shift 2 ;;
        --min_len) MIN_LEN="$2"; shift 2 ;;
        --max_len) MAX_LEN="$2"; shift 2 ;;
        --out)     OUT="$2";     shift 2 ;;
        *) echo "未知参数: $1"; exit 1 ;;
    esac
done

python "$SCRIPT_DIR/generate_logic_data_506.py" \
    --difficulty hard \
    --num        "$NUM" \
    --min_len    "$MIN_LEN" \
    --max_len    "$MAX_LEN" \
    --balance \
    --output     "$OUT"
