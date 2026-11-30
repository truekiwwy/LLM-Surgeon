#!/usr/bin/env bash
# Builds the Linux or macOS release archive into dist/: surgeon and surgeon-gui with LICENSE,
# NOTICE and licenses/ (the data and fonts the binaries embed), packed as
# weight-surgeon-<version>-<platform>.tar.gz, plus its line in dist/SHA256SUMS.
#
#   packaging/build-unix.sh <version> <platform>     platform: linux-x64, linux-arm64, macos-arm64
#
# The platform is only a name: the binaries are built for the machine that runs the script.
set -euo pipefail

version=${1:?usage: build-unix.sh <version> <platform>}
platform=${2:?usage: build-unix.sh <version> <platform>}
root=$(cd "$(dirname "$0")/.." && pwd)
out="$root/dist"
base="weight-surgeon-$version-$platform"
stage="$out/$base"

rm -rf "$out"
mkdir -p "$stage/licenses"
cd "$root"
cargo build --release --locked --bin surgeon
cargo build --profile dist --locked -p surgeon-gui

cp target/release/surgeon target/dist/surgeon-gui LICENSE NOTICE "$stage/"
cp src/bench/builtin/*.LICENSE.txt crates/surgeon-gui/assets/fonts/*-OFL.txt "$stage/licenses/"
"$stage/surgeon" --version

tar -C "$out" -czf "$out/$base.tar.gz" "$base"
rm -rf "$stage"
(cd "$out" && shasum -a 256 "$base.tar.gz" > SHA256SUMS)
cat "$out/SHA256SUMS"
