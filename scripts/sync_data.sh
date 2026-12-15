#!/bin/bash
# Make this machine and lab hold the same demo shards: shards only here go up, shards only
# on lab come down, and the newer copy of each task's phrases.json wins. Nothing is ever
# deleted, so a shard deleted (or renamed away) on one side comes back from the other.
# Only shard_*.npz and phrases.json files are touched; anything else is left alone.
#
#   scripts/sync_data.sh            sync both ways
#   scripts/sync_data.sh --status   show what would move, change nothing
#
# MARTY_DATA_LOCAL / MARTY_DATA_REMOTE override the two ends (the tests use local dirs).
set -euo pipefail

LOCAL="${MARTY_DATA_LOCAL:-$(dirname "$0")/../dataset}"
REMOTE="${MARTY_DATA_REMOTE:-lab:/data/datasets/marty-v1/}"
mode=sync
for arg in "$@"; do
  case "$arg" in
    --status) mode=status ;;
    *) echo "usage: $0 [--status]" >&2; exit 2 ;;
  esac
done

LOCAL="$(cd "$LOCAL" 2>/dev/null && pwd -P)/" || { echo "no dataset at $LOCAL" >&2; exit 1; }
count() { find "$LOCAL" -name 'shard_*.npz' -type f | wc -l; }
# A broken symlink or unmounted /data shows up as an empty dataset: don't fill the wrong disk from lab
[ "$(count)" -gt 0 ] || { echo "no shards in $LOCAL: refusing to sync" >&2; exit 1; }

if [[ "$REMOTE" =~ ^[^/]+: ]]; then ssh "${REMOTE%%:*}" mkdir -p "${REMOTE#*:}"; else mkdir -p "$REMOTE"; fi

# Shards, each task's phrases.json and the folders holding them; nothing else is sent or compared.
# --update: a file newer on the receiving side is kept (phrases.json edited there).
FILTER=(--include='*/' --include='shard_*.npz' --include='phrases.json' --exclude='*' --prune-empty-dirs)
changes() { rsync -a --update --dry-run --itemize-changes "${FILTER[@]}" "$1" "$2" | grep -E '^[<>]f' | awk '{print $2}' || true; }
sends=$(changes "$LOCAL" "$REMOTE"); fetches=$(changes "$REMOTE" "$LOCAL")
n_send=$(grep -c . <<<"$sends" || true); n_fetch=$(grep -c . <<<"$fetches" || true)

if [ "$mode" = status ]; then
  echo "$(count) shards here. To send: $n_send. To fetch from lab: $n_fetch."
  [ -n "$sends" ] && sed 's/^/  send    /' <<<"$sends"
  [ -n "$fetches" ] && sed 's/^/  fetch   /' <<<"$fetches"
  exit 0
fi

# --partial: rerun after a dropped connection and rsync resumes rather than starting the file over
rsync -a --update --partial --info=progress2 "${FILTER[@]}" "$LOCAL" "$REMOTE"
rsync -a --update --partial --info=progress2 "${FILTER[@]}" "$REMOTE" "$LOCAL"

left=$( (changes "$LOCAL" "$REMOTE"; changes "$REMOTE" "$LOCAL") )
[ -z "$left" ] || { echo "Still differs after sync:" >&2; echo "$left" >&2; exit 1; }

# A rename on one side comes back as a second copy in the old task: the same demo counted twice
dupes=$(find "$LOCAL" -name 'shard_*.npz' -type f -printf '%f %P\n' | sort | awk '
  $1 == prev { if (!shown) print "  " prevpath; print "  " $2; shown = 1; next }
  { prev = $1; prevpath = $2; shown = 0 }')
[ -z "$dupes" ] || { echo "These shards are in more than one task (a rename on one machine?):" >&2; echo "$dupes" >&2; }
echo "In sync: $(count) shards ($n_send sent, $n_fetch fetched)."
