#!/usr/bin/env bash
set -euo pipefail

apt-get update -qq
apt-get install -y -qq fonts-noto-core fonts-hosny-amiri fonts-kacst fonts-arabeyes
fc-cache -fv >/dev/null 2>&1 || true
echo "Arabic fonts installed."
