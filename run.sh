#!/usr/bin/env zsh
setopt ERR_EXIT PIPE_FAIL

CAT="${1:-standard}"
PART="${2:-2013-01}"
SPEED="${3:-all}"

(( $+commands[pzstd] )) && DECOMP=(pzstd -dc) || DECOMP=(zstd -dc -T0)

SPEED_ARGS=()
[[ "$CAT" == "standard" || "$SPEED" != "all" ]] && SPEED_ARGS=(--speed "$SPEED")

python3 partitions.py "$PART" --category "$CAT" --urls | while read -r YM URL; do
  echo "Streaming $CAT $YM from $URL..."
  curl -fsSL --retry 3 "$URL" \
    | "${DECOMP[@]}" \
    | python3 lichess_loader.py --category "$CAT" "${SPEED_ARGS[@]}" --partitions "$YM"
done
