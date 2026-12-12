#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ "$(uname -sm)" != "Linux x86_64" ]; then
    echo "Set LIBTORCH to a local LibTorch 2.15 installation on this platform." >&2
    exit 1
fi
mkdir -p .libtorch
cd .libtorch
if [ -f libtorch/build-version ] && [ "$(cat libtorch/build-version)" = '2.15.0+cpu' ]; then
    exit 0
fi
curl -fL -o torch.zip 'https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-2.15.0%2Bcpu.zip'
echo 'f26d7550019005bac238fec4ae316b220b006cfcca29b40d7313c50f26875f60  torch.zip' | sha256sum -c -
unzip -qo torch.zip
