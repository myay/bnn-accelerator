#!/bin/bash
# =============================================================================
# Downloads the CIFAR-10 test set (binary version, 10000 images) into
# data/cifar-10/ and checks the SHA-256 of the archive and of the test batch.
#
# Source: https://www.cs.toronto.edu/~kriz/cifar.html
# Usage:  scripts/get_cifar10.sh
# =============================================================================
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dst="${ROOT}/data/cifar-10"
url=https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz
sha_tar=c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd
sha_test=8e2eb146ae340b09e24670f29cabc6326dba54da8789dab6768acf480273f65b

mkdir -p "${dst}"
if [ -f "${dst}/test_batch.bin" ] && echo "${sha_test}  ${dst}/test_batch.bin" | sha256sum -c --quiet - 2> /dev/null; then
   echo "ok          test_batch.bin (already there)"
   exit 0
fi
echo "download    cifar-10-binary.tar.gz (162 MiB)"
curl -fsSL "${url}" -o "${dst}/cifar-10-binary.tar.gz"
if ! echo "${sha_tar}  ${dst}/cifar-10-binary.tar.gz" | sha256sum -c --quiet -; then
   echo "SHA-256 of cifar-10-binary.tar.gz does not match"; rm -f "${dst}/cifar-10-binary.tar.gz"; exit 1
fi
tar -xzf "${dst}/cifar-10-binary.tar.gz" -C "${dst}" --strip-components=1 \
    cifar-10-batches-bin/test_batch.bin cifar-10-batches-bin/batches.meta.txt
rm -f "${dst}/cifar-10-binary.tar.gz"
if ! echo "${sha_test}  ${dst}/test_batch.bin" | sha256sum -c --quiet -; then
   echo "SHA-256 of test_batch.bin does not match"; exit 1
fi
echo "ok          test_batch.bin"
