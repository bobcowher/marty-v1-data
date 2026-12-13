#!/bin/bash
# Make lab's copy of the demo shards match this machine's: new shards go up, shards
# deleted here are deleted there (after you confirm the list). Only shard_*.npz and
# phrases.json files are touched; anything else on lab is left alone.
#
#   scripts/sync_data.sh            push, ask before deleting anything on lab
#   scripts/sync_data.sh --yes      push and delete without asking
#   scripts/sync_data.sh --status   show what differs, change nothing
#
# MARTY_DATA_LOCAL / MARTY_DATA_REMOTE override the two ends (the tests use local dirs).
set -euo pipefail

LOCAL="${MARTY_DATA_LOCAL:-$(dirname "$0")/../dataset}"
REMOTE="${MARTY_DATA_REMOTE:-lab:/data/datasets/marty-v1/}"
mode=push; yes=0
for arg in "$@"; do
  case "$arg" in
    --yes) yes=1 ;;
    --status) mode=status ;;
    *) echo "usage: $0 [--yes | --status]" >&2; exit 2 ;;
  esac
done

LOCAL="$(cd "$LOCAL" 2>/dev/null && pwd -P)/" || { echo "no dataset at $LOCAL" >&2; exit 1; }
count=$(find "$LOCAL" -name 'shard_*.npz' -type f | wc -l)
# A broken symlink or unmounted /data looks like "every shard was deleted": never mirror that
[ "$count" -gt 0 ] || { echo "no shards in $LOCAL: refusing to sync (would empty lab)" >&2; exit 1; }

if [[ "$REMOTE" =~ ^[^/]+: ]]; then ssh "${REMOTE%%:*}" mkdir -p "${REMOTE#*:}"; else mkdir -p "$REMOTE"; fi

# Shards, each task's phrases.json and the folders holding them; nothing else is sent, compared or deleted
FILTER=(--include='*/' --include='shard_*.npz' --include='phrases.json' --exclude='*' --prune-empty-dirs)
plan=$(rsync -a --delete --dry-run --itemize-changes "${FILTER[@]}" "$LOCAL" "$REMOTE")
sends=$(grep -E '^[<>]f' <<<"$plan" | awk '{print $2}' || true)
deletes=$(grep -E '^\*deleting .*\.npz$' <<<"$plan" | awk '{print $2}' || true)
n_send=$(grep -c . <<<"$sends" || true); n_del=$(grep -c . <<<"$deletes" || true)

if [ "$mode" = status ]; then
  echo "$count shards here. To send: $n_send. To delete on lab: $n_del."
  [ -n "$sends" ] && sed 's/^/  send    /' <<<"$sends"
  [ -n "$deletes" ] && sed 's/^/  delete  /' <<<"$deletes"
  exit 0
fi

delete=()
if [ "$n_del" -gt 0 ]; then
  echo "These $n_del shards are on lab but no longer here:"
  sed 's/^/  /' <<<"$deletes"
  if [ "$yes" = 0 ]; then
    read -r -p "Delete them on lab? [y/N] " reply || reply=
    [[ "$reply" =~ ^[Yy] ]] || { echo "Nothing changed." >&2; exit 1; }
  fi
  delete=(--delete)
fi

# --partial: rerun after a dropped connection and rsync resumes rather than starting the file over
rsync -a --partial --info=progress2 "${delete[@]}" "${FILTER[@]}" "$LOCAL" "$REMOTE"

left=$(rsync -a --delete --dry-run --itemize-changes "${FILTER[@]}" "$LOCAL" "$REMOTE" | grep -E '^([<>]f|\*deleting .*\.npz$)' || true)
[ -z "$left" ] || { echo "Still differs after sync:" >&2; echo "$left" >&2; exit 1; }
echo "In sync: $count shards ($n_send sent, $n_del deleted on lab)."
