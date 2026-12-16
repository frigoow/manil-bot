#!/usr/bin/env bash
# Download the app's networks (not in git: ~320 MB) into the Android assets.
#   scripts/fetch_models.sh            # release models-v2
#   MODELS_TAG=models-v1 scripts/fetch_models.sh
set -euo pipefail
cd "$(dirname "$0")/.."
TAG="${MODELS_TAG:-models-v2}"
URL="https://github.com/frigoow/manil-bot/releases/download/$TAG/manille-app-models.zip"
DEST=android/app/src/main/assets/models
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
echo "Fetching $URL"
curl -fL --retry 3 -o "$TMP/models.zip" "$URL"
if command -v unzip >/dev/null 2>&1; then
  unzip -o -q "$TMP/models.zip" -d "$DEST"
elif command -v 7z >/dev/null 2>&1; then
  ZIP_PATH="$TMP/models.zip"
  if command -v cygpath >/dev/null 2>&1; then ZIP_PATH="$(cygpath -w "$ZIP_PATH")"; fi
  7z x -y "-o$DEST" "$ZIP_PATH" >/dev/null
elif command -v powershell.exe >/dev/null 2>&1; then
  ZIP_WIN="$(cygpath -w "$TMP/models.zip")"
  DEST_WIN="$(cygpath -w "$DEST")"
  powershell.exe -NoProfile -Command "Expand-Archive -Force -LiteralPath '$ZIP_WIN' -DestinationPath '$DEST_WIN'"
else
  python3 -m zipfile -e "$TMP/models.zip" "$DEST"
fi
echo "Models in $DEST:"
ls -1 "$DEST"
