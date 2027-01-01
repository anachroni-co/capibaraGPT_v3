#!/bin/bash
# Build a Linux amd64 development candidate. Run on Ubuntu 24.04 CI only.
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$repo"
version=0.1.0
stage="$(mktemp -d)"
trap 'rm -rf -- "$stage"' EXIT
root="$stage/opt/capibara-training-studio"
mkdir -p "$root"/{bin,controller,phoenix} "$stage/DEBIAN" "$stage/usr/bin" "$stage/usr/share/applications" "$repo/dist"
# Only controller packages: no models, corpora, checkpoints, .git or secrets.
for package in services/training training/hpc scan_profiles; do
    mkdir -p "$root/controller/$package"
    git ls-files -z "$package" | while IFS= read -r -d '' p; do
        case "$p" in *.py) install -D -m 0644 "$p" "$root/controller/$p";; esac
    done
done
install -D -m 0644 training/__init__.py "$root/controller/training/__init__.py"
install -D -m 0644 services/__init__.py "$root/controller/services/__init__.py"
# Build venv at final path inside a staging prefix. Use copied interpreter
# and invoke it with -m; pip-generated console scripts may retain build paths.
python3 -m venv --copies "$root/venv"
"$root/venv/bin/python" -m pip install -r requirements-training-api.txt numpy==2.2.6 sentencepiece==0.2.1
(cd "$root/controller"; "$root/venv/bin/python" -c 'from services.training.app import app_factory; from services.training.local_dispatcher import dispatch; from services.training.native_input_cli import main; from scan_profiles.catalog import ScanProfileCatalog')
(cd "$root/controller"; "$root/venv/bin/python" -m scan_profiles.cli --help >/dev/null)
"$root/venv/bin/python" -m pip check
"$root/venv/bin/python" -m pip freeze > "$root/python-dependencies.txt"
if grep -Ei '^(torch|jax|jaxlib|nvidia-|cupy|tensorflow|triton)' "$root/python-dependencies.txt"; then
    echo "Unexpected ML runtime" >&2; exit 1
fi
(cd apps/training_studio; export MIX_ENV=prod; mix deps.get --only prod; mix release --path "$root/phoenix" --overwrite)
cargo build --release --manifest-path apps/training_studio_desktop/src-tauri/Cargo.toml
install -m 0755 apps/training_studio_desktop/src-tauri/target/release/capibara-training-studio "$root/bin/"
install -m 0755 scripts/desktop/launch-linux.sh "$stage/usr/bin/capibara-training-studio"
install -m 0644 scripts/desktop/capibara-training-studio.desktop "$stage/usr/share/applications/"
cat > "$stage/DEBIAN/control" <<EOF
Package: capibara-training-studio
Version: $version
Architecture: amd64
Maintainer: Anachroni
Depends: python3 (>= 3.12), python3 (<< 3.13), libwebkit2gtk-4.1-0, libgtk-3-0, libssl3t64, libsecret-tools, openssh-client, git, libayatana-appindicator3-1, libncurses6, libstdc++6
Description: Capibara Training Studio Linux development candidate
 Local CPU preparation and remote HPC control.
EOF
# No maintainer scripts touching home directories or databases.
dpkg-deb --root-owner-group --build "$stage" "$repo/dist/capibara-training-studio_${version}_amd64.deb"
(cd dist; sha256sum "capibara-training-studio_${version}_amd64.deb" > SHA256SUMS)
