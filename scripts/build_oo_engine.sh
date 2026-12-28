#!/usr/bin/env bash
# Build the engine's own program and place it where the application looks for it.
#
# Never tracked: rebuilt from the pinned crate (rust/oo_engine, Cargo.lock committed). Where it is absent, a file asked
# of this engine is refused with the way to build it. Requires cargo.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARGET="${CARGO_TARGET_DIR:-$ROOT/rust/oo_engine/target}"
DEST="$ROOT/opti_oignon/native"
CARGO_TARGET_DIR="$TARGET" cargo build --release --locked --manifest-path "$ROOT/rust/oo_engine/Cargo.toml"
# Installed by rename: a session that runs the old program keeps it.
staged="$DEST/.oo-engine-$$"
trap 'rm -f "$staged"' EXIT
cp "$TARGET/release/oo_engine" "$staged"
mv -f "$staged" "$DEST/oo-engine"
echo "oo engine: $DEST/oo-engine"
