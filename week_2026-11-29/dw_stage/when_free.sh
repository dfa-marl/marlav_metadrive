#!/usr/bin/env bash
# Wait until fewer than 3 train_stage.py processes run, then run the given command (keeps <= 3 trainings at once).
while [ "$(pgrep -f 'Python week_2026-11-29/dw_stage/train_stage.py' | wc -l)" -ge 3 ]; do sleep 30; done
"$@"
