#!/bin/sh
# Installs the latest weight-surgeon release on Linux (x86_64, aarch64) or macOS (Apple
# Silicon): downloads the archive and SHA256SUMS from GitHub, checks the archive's SHA-256,
# then copies surgeon and surgeon-gui to ~/.local/bin and the license files to
# ~/.local/share/weight-surgeon.
#
#   curl -fsSL https://raw.githubusercontent.com/truekiwwy/LLM-Surgeon/main/install.sh | sh
#
# WS_VERSION=0.2.0 installs that version instead of the latest; WS_INSTALL_DIR changes the
# folder of the executables.
set -eu

repo="truekiwwy/LLM-Surgeon"
bin_dir="${WS_INSTALL_DIR:-$HOME/.local/bin}"
share_dir="${XDG_DATA_HOME:-$HOME/.local/share}/weight-surgeon"

fail() {
  echo "install.sh: $*" >&2
  exit 1
}

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) platform=linux-x64 ;;
  Linux-aarch64 | Linux-arm64) platform=linux-arm64 ;;
  Darwin-arm64) platform=macos-arm64 ;;
  *) fail "no prebuilt binary for $(uname -s) $(uname -m); build from source (README.md)" ;;
esac

if [ -n "${WS_VERSION:-}" ]; then
  tag="v${WS_VERSION#v}"
else
  # Drafts and pre-releases are not "latest": only a published release installs.
  tag=$(curl -fsSL "https://api.github.com/repos/$repo/releases/latest" |
    sed -n 's/^ *"tag_name": *"\([^"]*\)".*/\1/p' | head -n 1)
  [ -n "$tag" ] || fail "no published release found for $repo"
fi
version="${tag#v}"
archive="weight-surgeon-$version-$platform.tar.gz"
url="https://github.com/$repo/releases/download/$tag"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
echo "downloading $archive"
curl -fsSL -o "$tmp/$archive" "$url/$archive" || fail "cannot download $url/$archive"
curl -fsSL -o "$tmp/SHA256SUMS" "$url/SHA256SUMS" || fail "cannot download $url/SHA256SUMS"

expected=$(awk -v name="$archive" '$2 == name || $2 == "*" name { print $1 }' "$tmp/SHA256SUMS")
[ -n "$expected" ] || fail "$archive is not listed in SHA256SUMS"
if command -v sha256sum >/dev/null 2>&1; then
  actual=$(sha256sum "$tmp/$archive" | cut -d ' ' -f 1)
else
  actual=$(shasum -a 256 "$tmp/$archive" | cut -d ' ' -f 1)
fi
[ "$actual" = "$expected" ] || fail "SHA-256 mismatch for $archive (expected $expected, got $actual)"
echo "SHA-256 verified: $actual"

tar -xzf "$tmp/$archive" -C "$tmp"
src="$tmp/weight-surgeon-$version-$platform"
mkdir -p "$bin_dir" "$share_dir/licenses"
for exe in surgeon surgeon-gui; do
  install -m 755 "$src/$exe" "$bin_dir/$exe"
done
cp "$src/LICENSE" "$src/NOTICE" "$share_dir/"
cp "$src"/licenses/* "$share_dir/licenses/"

echo "installed surgeon and surgeon-gui $version in $bin_dir"
case ":$PATH:" in
  *":$bin_dir:"*) "$bin_dir/surgeon" --version ;;
  *) echo "$bin_dir is not on your PATH; add it, for example: export PATH=\"$bin_dir:\$PATH\"" ;;
esac
