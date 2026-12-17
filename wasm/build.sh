set -eu
cargo build --manifest-path ../Cargo.toml --locked --release --target wasm32-unknown-unknown -p lens-reader
mkdir -p dist
cp ../target/wasm32-unknown-unknown/release/lens_reader.wasm dist/reader.wasm
cp ../viewer/src/schema.ts src/schema.ts
tsc --target es2022 --module esnext --lib es2022,webworker --strict --declaration --outDir dist src/*.ts
