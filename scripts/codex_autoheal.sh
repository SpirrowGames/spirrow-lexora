#!/bin/bash
# Reopen codex after a timeout latch, or say what a human must do
# (deploy/RUNBOOK.md §12). Run every 5 minutes by the systemd user timer
# deploy/systemd-user/lexora-codex-autoheal.timer.
#
# Like scripts/post_restart.sh, runs the tool with the running service's own
# environment, read from /proc/<MainPID>/environ: verify_codex has to hash
# the same ro_binds the service does (LEXORA_CODEX_RO_BINDS from the unit's
# root-only EnvironmentFile), and the Discord webhook URL comes from there too.
# With the service down there is no such environment; the tool then only
# reports that the status cannot be read (board, after 10 minutes).
#
# LEXORA_AUTOHEAL_BOARD_URL (set by the timer's service unit): magickit base
# URL for the board's stop section. Unset = no board report.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNIT="${LEXORA_UNIT:-spirrow-lexora.service}"
args=()
if [ -n "${LEXORA_AUTOHEAL_BOARD_URL:-}" ]; then
    args+=(--board-url "$LEXORA_AUTOHEAL_BOARD_URL")
fi
args+=("$@")

cd "$REPO_DIR"
pid="$(systemctl show -p MainPID --value "$UNIT" 2>/dev/null || true)"
if [ -z "$pid" ] || [ "$pid" = "0" ] || [ ! -r "/proc/$pid/environ" ]; then
    echo "note: $UNIT has no readable main process; running without its environment"
    exec "$REPO_DIR/venv/bin/python" -m lexora.tools.codex_autoheal "${args[@]}"
fi
mapfile -d '' service_env < "/proc/$pid/environ"
exec env -i "${service_env[@]}" "$REPO_DIR/venv/bin/python" -m lexora.tools.codex_autoheal "${args[@]}"
