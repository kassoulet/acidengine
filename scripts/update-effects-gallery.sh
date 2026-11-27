#!/usr/bin/env bash
# Regenerate the committed effects gallery and stage it for the current commit.
#
# Wired up as the `effects-gallery` pre-commit hook. It only runs when a LUT
# generator, palette, software renderer or gallery source changed, so normal
# code commits do not pay for a full rebuild.
set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

# 256 is the fast, deterministic gallery resolution documented in the README.
cargo run --quiet --release --no-default-features -- \
    --lut 256 --seed 1 --gallery docs/gallery

git add docs/gallery
