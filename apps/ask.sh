#!/bin/sh
# Plain-English search over an indexed repo (see ~/vecdb).
#   codeask "where is the login token refreshed?"
#   codeask "sleep score" --path SwiftUI/
#   codeask --refresh ~/some-repo         # pick up changed files (only those are re-read)
PY="$HOME/vecdb/.venv/bin/python"
APP="$HOME/vecdb/apps/codesearch.py"
if [ "$1" = "--refresh" ]; then
  shift
  exec "$PY" "$APP" index "$@"
fi
exec "$PY" "$APP" ask "$@"
