#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EDA_VENV="${ROOT_DIR}/.eda-venv"
ASAP7_DIR="${ROOT_DIR}/hardware/asap7"

python3 -m venv "${EDA_VENV}"
"${EDA_VENV}/bin/pip" install --upgrade pip
"${EDA_VENV}/bin/pip" install yowasp-yosys z3-solver

mkdir -p "${ASAP7_DIR}"
echo "Fetching OpenROAD ASAP7 7.5T RVT TT NLDM Liberty files into ${ASAP7_DIR}..."
BASE_URL="https://raw.githubusercontent.com/The-OpenROAD-Project/asap7/master/asap7sc7p5t_28/LIB/NLDM"
for f in \
  asap7sc7p5t_AO_RVT_TT_nldm_211120.lib.gz \
  asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib.gz \
  asap7sc7p5t_OA_RVT_TT_nldm_211120.lib.gz \
  asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib.gz \
  asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib.gz
do
  out="${ASAP7_DIR}/${f%.gz}"
  if [ ! -f "${out}" ]; then
    curl -fsSL "${BASE_URL}/${f}" -o "${ASAP7_DIR}/${f}"
    gunzip -f "${ASAP7_DIR}/${f}"
  fi
done
echo "EDA environment and ASAP7 Liberty files ready."
