#!/bin/bash

SRC="./checkpoint/qwen2.5_1.5b-finetuned-ep-001/checkpoint-12800"
DST="./checkpoint/qwen2.5-1.5b-finetuned-ep-002"

while true; do
    if [ -d "$SRC" ]; then
        echo "$(date): Found $SRC — copying to $DST"
        cp -r "$SRC" "$DST"
        echo "$(date): Copy complete. Exiting."
        break
    else
        echo "$(date): $SRC not found yet. Checking again in 15 minutes."
        sleep 900
    fi
done