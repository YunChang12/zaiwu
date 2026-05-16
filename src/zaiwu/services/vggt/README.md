# VGGT3D MCP

This package exposes VGGT in three layers:

1. `core.py`
   Shared VGGT inference logic.
2. `http_server.py`
   Local HTTP service for reconstruction.
3. `server.py`
   MCP wrapper that proxies to the HTTP service.

## Workspace Convention

These instructions assume the repository root is available as `HOME_WORKSPACE`.

Example:

```bash
export HOME_WORKSPACE=/path/to/zaiwu
cd "$HOME_WORKSPACE"
```

## Prerequisites

- A Python environment with the required runtime packages installed
- `thirdparty/VGGT` checked out under the workspace root
- A capture directory containing `jpg`, `jpeg`, or `png` images

Example capture directory used by the smoke tests:

```text
$HOME_WORKSPACE/simulator/SyncTwin/data/cup_scan_001_jpg
```

## Start The HTTP Service

Run the VGGT HTTP backend first:

```bash
cd "$HOME_WORKSPACE"
conda activate py313

PYTHONPATH="$HOME_WORKSPACE/src" \
python -m zaiwu.services.vggt.http_server \
  --vggt-repo "$HOME_WORKSPACE/thirdparty/VGGT" \
  --output-dir "$HOME_WORKSPACE/simulator/SyncTwin/output" \
  --host 127.0.0.1 \
  --port 8120 \
  --device cpu
```

Notes:

- `--device cpu` is recommended on Apple Silicon for stability.
- `device=auto` currently means `cuda` if available, otherwise `cpu`.

## Test The HTTP Service

The direct HTTP smoke test checks:

- `GET /health`
- `GET /info`
- `POST /reconstruct/scene_from_dir`

Run:

```bash
cd "$HOME_WORKSPACE"
conda activate py313

HOME_WORKSPACE="$HOME_WORKSPACE" \
PYTHONPATH="$HOME_WORKSPACE/src" \
python test/test_vggt_http.py
```

Expected output includes:

- service health
- model info
- reconstruction result with absolute artifact paths

Expected artifacts:

```text
$HOME_WORKSPACE/simulator/SyncTwin/output/cup_scan_001_vggt_http/reconstruction/scene_points.ply
$HOME_WORKSPACE/simulator/SyncTwin/output/cup_scan_001_vggt_http/reconstruction/scene_points.npy
```

## Start The MCP Wrapper

The MCP server can either manage the HTTP backend itself or connect to an already-running backend.

To connect to the already-running HTTP backend:

```bash
cd "$HOME_WORKSPACE"
conda activate py313

PYTHONPATH="$HOME_WORKSPACE/src" \
python -m zaiwu.services.vggt.server \
  --vggt-repo "$HOME_WORKSPACE/thirdparty/VGGT" \
  --output-dir "$HOME_WORKSPACE/simulator/SyncTwin/output" \
  --backend-host 127.0.0.1 \
  --backend-port 8120 \
  --no-manage-backend
```

This is a stdio MCP server. Do not type into that terminal after it starts.

To run the MCP server over SSE like the other services:

```bash
cd "$HOME_WORKSPACE"
conda activate py313

PYTHONPATH="$HOME_WORKSPACE/src" \
python -m zaiwu.services.vggt.server \
  --vggt-repo "$HOME_WORKSPACE/thirdparty/VGGT" \
  --output-dir "$HOME_WORKSPACE/simulator/SyncTwin/output" \
  --backend-host 127.0.0.1 \
  --backend-port 8120 \
  --host 127.0.0.1 \
  --port 8083 \
  --no-manage-backend
```

In this mode:

- `--port` is the MCP SSE port
- `--backend-port` is the VGGT HTTP backend port

## Test The MCP Wrapper

The MCP smoke test starts a stdio client, connects to the MCP wrapper, and calls:

- `vggt_info`
- `reconstruct_scene_from_dir`

Run:

```bash
cd "$HOME_WORKSPACE"
conda activate py313

HOME_WORKSPACE="$HOME_WORKSPACE" \
PYTHONPATH="$HOME_WORKSPACE/src" \
python test/test_vggt_mcp.py
```

Expected artifacts:

```text
$HOME_WORKSPACE/simulator/SyncTwin/output/cup_scan_001_vggt_mcp/reconstruction/scene_points.ply
$HOME_WORKSPACE/simulator/SyncTwin/output/cup_scan_001_vggt_mcp/reconstruction/scene_points.npy
```

## Object Reconstruction

For object-level extraction, provide masks arranged like:

```text
capture_dir/
  IMG_0001.jpg
  IMG_0002.jpg
  masks/
    cup/
      IMG_0001.png
      IMG_0002.png
```

Then call the object endpoint/tool:

- HTTP: `POST /reconstruct/objects_from_dir`
- MCP: `reconstruct_objects_from_dir`

## Troubleshooting

- If the HTTP test makes the machine unresponsive on macOS, restart the service with `--device cpu`.
- If the MCP server logs JSON parse errors when you press Enter, that is expected for stdio MCP servers. They expect machine-generated JSON-RPC on stdin, not interactive terminal input.
- If model loading fails, verify `thirdparty/VGGT` exists and its dependencies are installed in the active environment.
