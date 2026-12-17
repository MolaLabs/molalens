#!/bin/sh
# Use a clean environment with the target Python, maturin and build installed.
set -eu
cd "$(dirname "$0")/.."
python schema/generate.py --check
(cd viewer && npm ci && npm run build)
for package in moladata molamodel; do
    maturin build --locked --release --manifest-path "python/$package/Cargo.toml" --interpreter "$(command -v python)" --out dist
done
python -m build --wheel --outdir "$PWD/dist" python/molalens
