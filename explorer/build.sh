#!/bin/sh
set -eu
cd "$(dirname "$0")"
node_modules/.bin/tsc --noEmit
node_modules/.bin/esbuild app.tsx --bundle --jsx=automatic --external:/geist.woff2 --minify --outfile=dist/app.js
cp index.html dist/index.html
