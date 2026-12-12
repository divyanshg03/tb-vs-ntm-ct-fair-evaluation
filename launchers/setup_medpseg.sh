#!/bin/bash
# MEDPSeg (MIT) in its OWN virtual environment on E: (it pins torch < 2.9, the project environment has torch 2.11). Weights: GitHub release v4.0.0 data_poly.zip (733 MB).
# Everything lands under E:\AI_Models\MEDPSeg. Log: output/setup_medpseg.log
set -u
ROOT="${MEDPSEG_HOME:-/e/AI_Models/MEDPSeg}"
BASEPY="${BASEPY:-python3}"          # python >= 3.13 for MEDPSeg 5.0; set BASEPY to its path
cd $ROOT
echo "$(date +%T) creating venv"
[ -d venv ] || "$BASEPY" -m venv venv
if [ -x "$ROOT/venv/bin/python" ]; then PY="$ROOT/venv/bin/python"; else PY="$ROOT/venv/Scripts/python.exe"; fi
$PY -m pip install --upgrade pip 2>&1 | tail -1
echo "$(date +%T) installing torch 2.8.0 (cu128)"
$PY -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -2
echo "$(date +%T) downloading weights"
cd $ROOT/medpseg/medpseg
[ -f data_poly.zip ] || curl -L -C - -o data_poly.zip https://github.com/MICLab-Unicamp/medpseg/releases/download/v4.0.0/data_poly.zip 2>&1 | tail -1
ls -la data_poly.zip
unzip -o -q data_poly.zip && ls *.ckpt
echo "$(date +%T) installing medpseg"
cd $ROOT/medpseg
$PY -m pip install . 2>&1 | tail -3
$PY -c "import torch, medpseg; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| medpseg imported')"
echo "$(date +%T) setup finished"
