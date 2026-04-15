#!/bin/sh

./scripts/uninstall_strana.sh
python3 -m pip install -e ../strana/ --config-settings editable_mode=strict