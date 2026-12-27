#!/usr/bin/env bash
# Build `oo code`'s own program and place it where the command looks for it.
#
# Never tracked: rebuilt from the pinned crate (rust/oo_code, Cargo.lock committed). Where it is absent, `oo code`
# runs its Python reference. Requires cargo.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARGET="${CARGO_TARGET_DIR:-$ROOT/rust/oo_code/target}"
DEST="$ROOT/opti_oignon/native"
CARGO_TARGET_DIR="$TARGET" cargo build --release --locked --manifest-path "$ROOT/rust/oo_code/Cargo.toml"
# Installed by rename: a session that runs the old program keeps it.
staged="$DEST/.oo-code-$$"
trap 'rm -f "$staged"' EXIT
cp "$TARGET/release/oo-code" "$staged"
mv -f "$staged" "$DEST/oo-code"
echo "oo code: $DEST/oo-code"
