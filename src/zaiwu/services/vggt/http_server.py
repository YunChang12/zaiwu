from __future__ import annotations

import argparse
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

from .core import VGGTReconstructor, discover_image_paths, load_masks_from_dir, to_jsonable

logger = logging.getLogger(__name__)


class SceneRequest(BaseModel):
    capture_dir: str
    scene_id: str | None = None


class ObjectsRequest(BaseModel):
    capture_dir: str
    masks_dir: str
    scene_id: str | None = None


def create_app(
    model_name: str = "facebook/VGGT-1B",
    device: str = "auto",
    output_dir: str = "/tmp/zaiwu/runs/vggt",
) -> FastAPI:
    state: dict[str, Any] = {}
    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("Loading VGGT model: %s on device: %s", model_name, device)
        reconstructor = VGGTReconstructor(
            model_name=model_name,
            device=device,
        )
        state["reconstructor"] = reconstructor
        state["output_dir"] = out_path
        logger.info("VGGT model loaded successfully")
        yield
        state.clear()

    app = FastAPI(title="vggt-http", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/info")
    async def info() -> dict[str, Any]:
        reconstructor: VGGTReconstructor = state["reconstructor"]
        payload = reconstructor.info()
        payload["output_dir"] = str(state["output_dir"])
        return payload

    @app.post("/reconstruct/scene_from_dir")
    async def reconstruct_scene_from_dir(request: SceneRequest) -> dict[str, Any]:
        reconstructor: VGGTReconstructor = state["reconstructor"]
        image_paths = discover_image_paths(request.capture_dir)
        scene_id = request.scene_id or Path(request.capture_dir).resolve().name
        scene_output_dir = state["output_dir"] / scene_id
        scene_output_dir.mkdir(parents=True, exist_ok=True)
        result = reconstructor.reconstruct_scene(image_paths=image_paths, output_dir=scene_output_dir)
        return to_jsonable(result)

    @app.post("/reconstruct/objects_from_dir")
    async def reconstruct_objects_from_dir(request: ObjectsRequest) -> dict[str, Any]:
        reconstructor: VGGTReconstructor = state["reconstructor"]
        image_paths = discover_image_paths(request.capture_dir)
        masks = load_masks_from_dir(request.masks_dir, image_paths)
        scene_id = request.scene_id or Path(request.capture_dir).resolve().name
        scene_output_dir = state["output_dir"] / scene_id
        scene_output_dir.mkdir(parents=True, exist_ok=True)
        result = reconstructor.reconstruct_objects(
            image_paths=image_paths,
            masks=masks,
            output_dir=scene_output_dir,
        )
        return to_jsonable(result)

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VGGT HTTP service.")
    parser.add_argument("--vggt-model", type=str, default="facebook/VGGT-1B")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=str, default="/tmp/zaiwu/runs/vggt")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8120)
    return parser.parse_args()


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    app = create_app(
        model_name=args.vggt_model,
        device=args.device,
        output_dir=args.output_dir,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
