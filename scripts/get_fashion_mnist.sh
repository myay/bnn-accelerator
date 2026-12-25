#!/bin/bash
# =============================================================================
# Downloads the Fashion-MNIST test set (10000 images and labels, IDX format)
# into data/fashion-mnist/ and checks the SHA-256 of the files.
#
# Source: https://github.com/zalandoresearch/fashion-mnist (MIT license)
# Usage:  scripts/get_fashion_mnist.sh
# =============================================================================
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dst="${ROOT}/data/fashion-mnist"
url=http://fashion-mnist.s3-website.eu-central-1.amazonaws.com

# SHA-256 of the unpacked files
declare -A sha=(
   [t10k-images-idx3-ubyte]=5b4141f0afbad91edebe8549f8fcffe087ea10ca49f1dbef5c9a5cd8815ce37b
   [t10k-labels-idx1-ubyte]=0402a96d92fd2663957122ceb108a494c5af83dab82d92729df917d7dec38c34
)

mkdir -p "${dst}"
for f in t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
   if [ -f "${dst}/${f}" ] && echo "${sha[$f]}  ${dst}/${f}" | sha256sum -c --quiet - 2> /dev/null; then
      echo "ok          ${f} (already there)"
      continue
   fi
   echo "download    ${f}"
   curl -fsSL "${url}/${f}.gz" -o "${dst}/${f}.gz"
   gunzip -f "${dst}/${f}.gz"
   if ! echo "${sha[$f]}  ${dst}/${f}" | sha256sum -c --quiet -; then
      echo "SHA-256 of ${f} does not match"; rm -f "${dst}/${f}"; exit 1
   fi
   echo "ok          ${f}"
done
