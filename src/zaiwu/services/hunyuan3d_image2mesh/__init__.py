"""Hunyuan3D image-to-mesh MCP service."""

SERVICE_METADATA = {
    "service_id": "services.hunyuan3d_image2mesh",
    "summary": "Reconstruct object meshes from single images with Hunyuan3D, with optional texture baking.",
    "resource_profile": {
        "gpu": "required",
        "execution_targets": ["gpu-host", "remote-runner"],
    },
    "config_schema": [
        {
            "name": "model",
            "description": "Local Hunyuan3D snapshot path or HuggingFace model id",
            "required": False,
            "default": "tencent/Hunyuan3D-2.1",
        },
        {
            "name": "model_subfolder",
            "description": "Shape model subfolder inside the Hunyuan3D snapshot",
            "required": False,
            "default": "hunyuan3d-dit-v2-1",
        },
        {"name": "paint_root", "description": "Local hy3dpaint source tree for with_texture=true", "required": False},
        {
            "name": "paint_model_subfolder",
            "description": "Paint model subfolder inside the Hunyuan3D snapshot",
            "required": False,
            "default": "hunyuan3d-paintpbr-v2-1",
        },
        {"name": "dino_ckpt_path", "description": "Local DINOv2 checkpoint directory for with_texture=true", "required": False},
        {"name": "texture_max_num_view", "description": "Maximum texture generation views", "required": False, "default": 6},
        {"name": "texture_resolution", "description": "Texture generation view resolution", "required": False, "default": 512},
        {"name": "device", "description": "Torch device", "required": False, "default": "cuda"},
        {"name": "output_dir", "description": "Local mesh output directory", "required": False},
        {"name": "warm_model", "description": "Pre-warm model at startup", "required": False, "default": False},
    ],
    "runtime": {
        "module": "zaiwu.services.hunyuan3d_image2mesh.server",
        "required_config_key": "enabled",
        "tool_rename": {
            "h3d_info": "hunyuan3d_image2mesh_info",
            "h3d_reconstruct_object": "h3d_reconstruct_object",
            "h3d_reconstruct_object_async": "h3d_reconstruct_object_async",
            "h3d_job_status": "h3d_job_status",
        },
        "default_internal_port": 19015,
    },
    "tags": ["mesh", "reconstruction", "hunyuan3d", "image-to-3d"],
}
