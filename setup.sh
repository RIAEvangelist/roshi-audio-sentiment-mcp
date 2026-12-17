#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLUGIN_ID="roshi-audio-sentiment-mcp"
PLUGINS_DIR="${HOME}/.gemini/config/plugins/${PLUGIN_ID}"

INSTALL_PLUGIN=0
OPEN_DASHBOARD=0
for arg in "$@"; do
  case "$arg" in
    --install-plugin) INSTALL_PLUGIN=1 ;;
    --open-dashboard) OPEN_DASHBOARD=1 ;;
  esac
done

echo "Bootstrapping ${PLUGIN_ID} isolated virtual environment..."
python3 "${REPO_ROOT}/bootstrap_mcp.py" --cli doctor >/dev/null

if [[ "${INSTALL_PLUGIN}" == "1" ]]; then
  echo "Installing plugin bundle to ${PLUGINS_DIR}..."
  mkdir -p "${PLUGINS_DIR}"
  rsync -a --delete \
    --exclude '.git' --exclude '.venv' --exclude 'venv' --exclude '__pycache__' --exclude '.pytest_cache' --exclude '*.egg-info' \
    "${REPO_ROOT}/" "${PLUGINS_DIR}/"
fi

if [[ "${OPEN_DASHBOARD}" == "1" ]]; then
  python3 "${REPO_ROOT}/bootstrap_mcp.py" --cli hosting open-dashboard
fi

echo "Done! Canonical Studio URL: https://roshi.audio-sentiment.local/"
