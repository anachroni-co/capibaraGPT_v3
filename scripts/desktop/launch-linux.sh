#!/bin/bash
set -euo pipefail
umask 077
root=/opt/capibara-training-studio
# AppRun sets this to its own mounted/extracted immutable payload.
if [[ -n "${CAPIBARA_APPIMAGE_ROOT:-}" ]]; then
    root="$CAPIBARA_APPIMAGE_ROOT"
fi
config="${XDG_CONFIG_HOME:-$HOME/.config}/capibara-training-studio"
data="${XDG_DATA_HOME:-$HOME/.local/share}/capibara-training-studio"
mkdir -p "$config" "$data"
profile="$config/profile.json"
if [[ ! -f "$profile" ]]; then
    printf 'Configure the local profile first: %s\n' "$profile" >&2
    exit 1
fi
# Do not create or reset an existing database or rewrite a user profile.
export CAPIBARA_TRAINING_PROFILE="$profile"
export CAPIBARA_DESKTOP_REPO="$root/controller"
export CAPIBARA_DESKTOP_PYTHON="$root/venv/bin/python"
export CAPIBARA_DESKTOP_PHOENIX="$root/phoenix/bin/training_studio"
export CAPIBARA_DESKTOP_SUPERVISED=1 CAPIBARA_DESKTOP_RELEASE=1
export CAPIBARA_DESKTOP_CREDENTIALS=secret-service CAPIBARA_DESKTOP_WORKERS=1
export PYTHONDONTWRITEBYTECODE=1
exec "$root/bin/capibara-training-studio"
