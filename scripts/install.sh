#!/bin/sh

./scripts/install_strana.sh
./scripts/uninstall.sh
python3 -m pip install -e .