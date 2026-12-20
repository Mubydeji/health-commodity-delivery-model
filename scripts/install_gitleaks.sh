#!/usr/bin/env bash
# Installs a pinned gitleaks (MIT licence) after checking its SHA-256. Linux x64 only.
set -euo pipefail
VERSION="8.30.1"
SHA256="551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb"
DEST="${1:-$HOME/.local/bin}"
mkdir -p "$DEST"
tmp="$(mktemp -d)"
curl -sSL --fail -o "$tmp/gl.tgz" "https://github.com/gitleaks/gitleaks/releases/download/v${VERSION}/gitleaks_${VERSION}_linux_x64.tar.gz"
echo "${SHA256}  $tmp/gl.tgz" | sha256sum -c -
tar -xzf "$tmp/gl.tgz" -C "$tmp" gitleaks
install -m 0755 "$tmp/gitleaks" "$DEST/gitleaks"
"$DEST/gitleaks" version
