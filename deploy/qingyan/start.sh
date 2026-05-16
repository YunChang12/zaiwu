#!/usr/bin/env bash
set -euo pipefail
ENV_BIN="/root/miniconda3/envs/sam3d/bin"
CONFIG="/root/autodl-fs/Zaiwu/runtime/config.toml"
LOG_DIR="/root/autodl-fs/Zaiwu/runtime/logs"
mkdir -p "$LOG_DIR"
nohup "$ENV_BIN/zaiwu-gateway" --config "$CONFIG" >"$LOG_DIR/gateway.out" 2>&1 &
echo $! >"$LOG_DIR/gateway.pid"
echo "gateway started"
