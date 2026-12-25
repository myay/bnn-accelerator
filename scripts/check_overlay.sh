#!/bin/bash
# =============================================================================
# Overlay check: for every SoC file that this repository replaces
# (scripts/overlay.txt), reports whether the original in the submodule
# changed since the copy was made (submodule commit of the copy vs. the
# pinned commit). Run it after moving the submodule pin; for every CHANGED
# file, merge the change into the copy and update the commit in overlay.txt:
#   git -C deps/Edge-MPSoC diff <copy commit> HEAD -- <path>
# Exit code: 0 if no original changed, 1 otherwise.
# =============================================================================
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SUB="${ROOT}/deps/Edge-MPSoC"
pin=$(git -C "${SUB}" rev-parse --short HEAD)
changed=0
echo "submodule deps/Edge-MPSoC at ${pin}"
while read -r orig copy commit; do
   [[ -z "${orig}" || "${orig}" == \#* ]] && continue
   if [ ! -f "${ROOT}/${copy}" ]; then
      echo "MISSING   ${copy}"; changed=1; continue
   fi
   if git -C "${SUB}" diff --quiet "${commit}" HEAD -- "${orig}"; then
      echo "ok        ${orig}"
   else
      echo "CHANGED   ${orig}   (copy ${copy} from ${commit}: git -C deps/Edge-MPSoC diff ${commit} HEAD -- ${orig})"
      changed=1
   fi
done < "${ROOT}/scripts/overlay.txt"
exit ${changed}
