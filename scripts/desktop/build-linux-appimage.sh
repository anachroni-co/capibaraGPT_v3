#!/bin/bash
# Convert a verified local deb candidate; no second build of application code.
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$repo"
deb="$repo/dist/capibara-training-studio_0.1.0_amd64.deb"
tool="${APPIMAGETOOL:?Set absolute path to verified appimagetool}"
digest="${APPIMAGETOOL_SHA256:?Set trusted SHA-256 of appimagetool}"
[[ "$tool" = /* && -f "$tool" && -x "$tool" && "$digest" =~ ^[0-9a-f]{64}$ ]]
printf '%s  %s\n' "$digest" "$tool" | sha256sum -c -
(cd dist; sha256sum -c SHA256SUMS)
stage="$(mktemp -d)"
trap 'rm -rf -- "$stage"' EXIT
app="$stage/Capibara.AppDir"
mkdir -p "$app"
dpkg-deb -x "$deb" "$app"
install -m 0755 scripts/desktop/AppRun "$app/AppRun"
install -m 0644 "$app/usr/share/applications/capibara-training-studio.desktop" "$app/capibara-training-studio.desktop"
sed -i '/^Terminal=/a Icon=capibara-training-studio' "$app/capibara-training-studio.desktop"
install -m 0644 apps/training_studio_desktop/src-tauri/icons/icon.png "$app/capibara-training-studio.png"
# Exercise relocated Python imports before packing, not from the source tree.
"$app/AppRun" --check-runtime
export ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1
"$tool" "$app" "$repo/dist/Capibara-Training-Studio-0.1.0-x86_64.AppImage"
chmod +x "$repo/dist/Capibara-Training-Studio-0.1.0-x86_64.AppImage"
"$repo/dist/Capibara-Training-Studio-0.1.0-x86_64.AppImage" --check-runtime
(cd dist; sha256sum Capibara-Training-Studio-0.1.0-x86_64.AppImage > SHA256SUMS.AppImage)
