"""Static service catalog for the first Zaiwu platform domain."""
from __future__ import annotations

from zaiwu.platform.config import DEFAULT_SERVICE_DOMAIN
from zaiwu.platform.models import (
    ArtifactCapability,
    ConfigFieldSpec,
    HealthCheckSpec,
    JobCapability,
    ModelRef,
    ResourceProfile,
    ServiceDescriptor,
    ServiceRuntimeSpec,
)


def _config_field(name: str, description: str, required: bool = False, default: object = None) -> ConfigFieldSpec:
    return ConfigFieldSpec(name=name, description=description, required=required, default=default)


def _default_health_checks() -> list[HealthCheckSpec]:
    return [
        HealthCheckSpec(name="process", kind="process"),
        HealthCheckSpec(name="readiness", kind="mcp_sse", target="/sse"),
        HealthCheckSpec(name="artifact_storage", kind="filesystem", target="storage_dir"),
    ]


def _artifact_capability() -> ArtifactCapability:
    return ArtifactCapability(
        input_modes=["artifact_ref", "local_path"],
        output_modes=["artifact_ref"],
        reference_kinds=["artifact_ref", "file_id"],
        default_ttl_hours=24.0,
    )


def build_service_catalog() -> list[ServiceDescriptor]:
    """Return the first platform service catalog backed by model services."""
    common_owner = "team-infra"
    common_version = "0.1.0"
    common_domain = DEFAULT_SERVICE_DOMAIN
    common_exposes = ["mcp"]
    common_tags = ["ai-platform", common_domain]

    entries = [
        ServiceDescriptor(
            service_id=f"{common_domain}.depth_anything3",
            domain=common_domain,
            owner=common_owner,
            version=common_version,
            summary="Estimate depth maps from videos or image directories.",
            exposes=list(common_exposes),
            resource_profile=ResourceProfile(gpu="optional", execution_targets=["local", "gpu-host", "remote-runner"]),
            config_schema=[
                _config_field("model", "Depth Anything model name or local path", default="depth-anything/DA3MONO-LARGE"),
                _config_field("device", "Execution device", default="cuda"),
                _config_field("job_state_dir", "Shared persisted queue directory", default="/tmp/zaiwu/jobs"),
                _config_field("warm_model", "Pre-warm the model on service startup", default=True),
            ],
            health_checks=_default_health_checks(),
            artifact_capabilities=_artifact_capability(),
            job_capabilities=[
                JobCapability(name="estimate_from_video", async_supported=True, result_kind="artifact"),
                JobCapability(name="estimate_from_dir", async_supported=True, result_kind="artifact"),
            ],
            runtime=ServiceRuntimeSpec(
                module="zaiwu.services.depth_anything3.server",
                tool_rename={
                    "depth_info": "depth_anything3_info",
                    "estimate_from_video": "depth_anything3_estimate_from_video",
                    "estimate_from_dir": "depth_anything3_estimate_from_dir",
                    "estimate_from_video_async": "depth_anything3_estimate_from_video_async",
                    "estimate_from_dir_async": "depth_anything3_estimate_from_dir_async",
                    "depth_job_status": "depth_anything3_job_status",
                },
                default_internal_port=19001,
            ),
            models=[
                ModelRef(
                    model_id="depth-anything/DA3MONO-LARGE",
                    runtime="python",
                    provider="huggingface",
                    location="depth-anything/DA3MONO-LARGE",
                    capabilities=["depth-estimation"],
                )
            ],
            tags=common_tags + ["depth"],
        ),
        ServiceDescriptor(
            service_id=f"{common_domain}.streamsplat",
            domain=common_domain,
            owner=common_owner,
            version=common_version,
            summary="Run dynamic reconstruction with StreamSplat.",
            exposes=list(common_exposes),
            resource_profile=ResourceProfile(gpu="required", execution_targets=["gpu-host", "remote-runner"]),
            config_schema=[
                _config_field("checkpoint_path", "Path to StreamSplat checkpoint", required=True),
                _config_field("device", "Execution device", default="cuda"),
            ],
            health_checks=_default_health_checks(),
            artifact_capabilities=_artifact_capability(),
            job_capabilities=[JobCapability(name="reconstruct", async_supported=True, result_kind="artifact")],
            runtime=ServiceRuntimeSpec(
                module="zaiwu.services.streamsplat.server",
                required_config_key="checkpoint_path",
                tool_rename={
                    "streamsplat_info": "streamsplat_info",
                    "reconstruct": "streamsplat_reconstruct",
                },
                default_internal_port=19002,
            ),
            models=[
                ModelRef(
                    model_id="streamsplat",
                    runtime="python",
                    provider="local",
                    location="{checkpoint_path}",
                    capabilities=["dynamic-reconstruction"],
                )
            ],
            tags=common_tags + ["reconstruction"],
        ),
        ServiceDescriptor(
            service_id=f"{common_domain}.sam3d",
            domain=common_domain,
            owner=common_owner,
            version=common_version,
            summary="Reconstruct meshes from single-view body/object assets.",
            exposes=list(common_exposes),
            resource_profile=ResourceProfile(gpu="required", execution_targets=["gpu-host", "remote-runner"]),
            config_schema=[_config_field("workspace_dir", "Workspace for SAM3D assets", required=True)],
            health_checks=_default_health_checks(),
            artifact_capabilities=_artifact_capability(),
            job_capabilities=[
                JobCapability(name="reconstruct_body", async_supported=True, result_kind="artifact"),
                JobCapability(name="reconstruct_objects", async_supported=True, result_kind="artifact"),
            ],
            runtime=ServiceRuntimeSpec(
                module="zaiwu.services.sam3d.server",
                required_config_key="workspace_dir",
                tool_rename={
                    "reconstruction_info": "sam3d_info",
                    "reconstruct_body": "sam3d_reconstruct_body",
                    "reconstruct_objects": "sam3d_reconstruct_objects",
                },
                default_internal_port=19003,
            ),
            tags=common_tags + ["reconstruction", "sam3d"],
        ),
        ServiceDescriptor(
            service_id=f"{common_domain}.sam3",
            domain=common_domain,
            owner=common_owner,
            version=common_version,
            summary="Parse frames and videos with SAM3.",
            exposes=list(common_exposes),
            resource_profile=ResourceProfile(gpu="optional", execution_targets=["local", "gpu-host", "remote-runner"]),
            config_schema=[_config_field("model_path", "Path to perception model", required=True)],
            health_checks=_default_health_checks(),
            artifact_capabilities=_artifact_capability(),
            job_capabilities=[
                JobCapability(name="parse_frame", async_supported=True, result_kind="json"),
                JobCapability(name="parse_video", async_supported=True, result_kind="artifact"),
            ],
            runtime=ServiceRuntimeSpec(
                module="zaiwu.services.sam3.server",
                required_config_key="model_path",
                tool_rename={
                    "perception_info": "sam3_info",
                    "parse_frame": "sam3_parse_frame",
                    "parse_video": "sam3_parse_video",
                },
                default_internal_port=19004,
            ),
            tags=common_tags + ["perception", "video"],
        ),
        ServiceDescriptor(
            service_id=f"{common_domain}.grounding_dino",
            domain=common_domain,
            owner=common_owner,
            version=common_version,
            summary="Open-vocabulary detection with Grounding DINO.",
            exposes=list(common_exposes),
            resource_profile=ResourceProfile(gpu="optional", execution_targets=["local", "gpu-host", "remote-runner"]),
            config_schema=[_config_field("model_name", "Model identifier or local path", required=True)],
            health_checks=_default_health_checks(),
            artifact_capabilities=_artifact_capability(),
            job_capabilities=[JobCapability(name="detect", async_supported=True, result_kind="json")],
            runtime=ServiceRuntimeSpec(
                module="zaiwu.services.grounding_dino.server",
                required_config_key="model_name",
                tool_rename={
                    "grounding_dino_info": "gdino_info",
                    "detect": "gdino_detect",
                },
                default_internal_port=19005,
            ),
            tags=common_tags + ["detection"],
        ),
        ServiceDescriptor(
            service_id=f"{common_domain}.sam2",
            domain=common_domain,
            owner=common_owner,
            version=common_version,
            summary="Segmentation and propagation with SAM2.",
            exposes=list(common_exposes),
            resource_profile=ResourceProfile(gpu="required", execution_targets=["gpu-host", "remote-runner"]),
            config_schema=[
                _config_field("checkpoint", "Path to SAM2 checkpoint", required=True),
                _config_field("model_cfg", "SAM2 model config", default="configs/sam2.1/sam2.1_hiera_l.yaml"),
            ],
            health_checks=_default_health_checks(),
            artifact_capabilities=_artifact_capability(),
            job_capabilities=[
                JobCapability(name="segment_image", async_supported=True, result_kind="json"),
                JobCapability(name="propagate", async_supported=True, result_kind="artifact"),
            ],
            runtime=ServiceRuntimeSpec(
                module="zaiwu.services.sam2.server",
                required_config_key="checkpoint",
                tool_rename={
                    "sam2_info": "sam2_info",
                    "segment_image": "sam2_segment_image",
                    "init_video": "sam2_init_video",
                    "add_masks": "sam2_add_masks",
                    "propagate": "sam2_propagate",
                    "reset_video": "sam2_reset_video",
                },
                default_internal_port=19006,
            ),
            tags=common_tags + ["segmentation"],
        ),
        ServiceDescriptor(
            service_id=f"{common_domain}.grounding_dino_sam2",
            domain=common_domain,
            owner=common_owner,
            version=common_version,
            summary="Continuous-ID open-vocabulary segmentation by orchestrating Grounding DINO and SAM2.",
            exposes=list(common_exposes),
            resource_profile=ResourceProfile(gpu="mixed", execution_targets=["gpu-host", "remote-runner"]),
            config_schema=[_config_field("enabled", "Enable grounded SAM2", default=True)],
            health_checks=_default_health_checks(),
            artifact_capabilities=_artifact_capability(),
            job_capabilities=[
                JobCapability(name="gsam2_parse_video", async_supported=True, result_kind="artifact"),
                JobCapability(name="gsam2_parse_frame", async_supported=True, result_kind="json"),
            ],
            runtime=ServiceRuntimeSpec(
                module="zaiwu.services.grounding_dino_sam2.server",
                required_config_key="enabled",
                dependency_url_args={
                    f"{common_domain}.grounding_dino": "--gdino-url",
                    f"{common_domain}.sam2": "--sam2-url",
                },
                tool_rename={
                    "gsam2_info": "grounding_dino_sam2_info",
                    "gsam2_parse_video": "grounding_dino_sam2_parse_video",
                    "gsam2_parse_frame": "grounding_dino_sam2_parse_frame",
                },
                default_internal_port=19007,
            ),
            tags=common_tags + ["segmentation", "orchestration"],
        ),
        ServiceDescriptor(
            service_id=f"{common_domain}.vggt",
            domain=common_domain,
            owner=common_owner,
            version=common_version,
            summary="3D scene and object reconstruction with VGGT.",
            exposes=list(common_exposes),
            resource_profile=ResourceProfile(gpu="required", execution_targets=["gpu-host", "remote-runner"]),
            config_schema=[_config_field("vggt_model", "Path to VGGT model", required=True)],
            health_checks=_default_health_checks(),
            artifact_capabilities=_artifact_capability(),
            job_capabilities=[
                JobCapability(name="reconstruct_scene_from_dir", async_supported=True, result_kind="artifact"),
                JobCapability(name="reconstruct_objects_from_dir", async_supported=True, result_kind="artifact"),
            ],
            runtime=ServiceRuntimeSpec(
                module="zaiwu.services.vggt.server",
                required_config_key="vggt_model",
                tool_rename={
                    "vggt_info": "vggt_info",
                    "reconstruct_scene_from_dir": "vggt_reconstruct_scene",
                    "reconstruct_objects_from_dir": "vggt_reconstruct_objects",
                },
                default_internal_port=19008,
            ),
            tags=common_tags + ["reconstruction", "vggt"],
        ),
        ServiceDescriptor(
            service_id=f"{common_domain}.mv_sam3d",
            domain=common_domain,
            owner=common_owner,
            version=common_version,
            summary="Multi-view reconstruction service.",
            exposes=list(common_exposes),
            resource_profile=ResourceProfile(gpu="required", execution_targets=["gpu-host", "remote-runner"]),
            config_schema=[_config_field("mv_sam3d_repo", "Repo path for multi-view SAM3D", required=True)],
            health_checks=_default_health_checks(),
            artifact_capabilities=_artifact_capability(),
            job_capabilities=[JobCapability(name="mv_sam3d_reconstruct", async_supported=True, result_kind="artifact")],
            runtime=ServiceRuntimeSpec(
                module="zaiwu.services.mv_sam3d.server",
                required_config_key="mv_sam3d_repo",
                tool_rename={
                    "mv_sam3d_info": "mv_sam3d_info",
                    "mv_sam3d_reconstruct": "mv_sam3d_reconstruct",
                },
                default_internal_port=19009,
            ),
            tags=common_tags + ["reconstruction", "multi-view"],
        ),
        ServiceDescriptor(
            service_id=f"{common_domain}.seg2track_sam2",
            domain=common_domain,
            owner=common_owner,
            version=common_version,
            summary="Tracking-oriented segmentation orchestration built on SAM2.",
            exposes=list(common_exposes),
            resource_profile=ResourceProfile(gpu="required", execution_targets=["gpu-host", "remote-runner"]),
            config_schema=[_config_field("enabled", "Enable seg2track orchestration", default=False)],
            health_checks=_default_health_checks(),
            artifact_capabilities=_artifact_capability(),
            job_capabilities=[JobCapability(name="seg2track_parse_video", async_supported=True, result_kind="artifact")],
            runtime=ServiceRuntimeSpec(
                module="zaiwu.services.seg2track_sam2.server",
                required_config_key="enabled",
                dependency_url_args={f"{common_domain}.grounding_dino": "--gdino-url"},
                tool_rename={
                    "seg2track_info": "seg2track_info",
                    "seg2track_init": "seg2track_init",
                    "seg2track_add_frame": "seg2track_add_frame",
                    "seg2track_parse_video": "seg2track_parse_video",
                    "seg2track_close": "seg2track_close",
                },
                default_internal_port=19010,
            ),
            tags=common_tags + ["tracking"],
        ),
        ServiceDescriptor(
            service_id=f"{common_domain}.wildgs_slam",
            domain=common_domain,
            owner=common_owner,
            version=common_version,
            summary="WildGS SLAM reconstruction service.",
            exposes=list(common_exposes),
            resource_profile=ResourceProfile(gpu="required", execution_targets=["gpu-host", "remote-runner"]),
            config_schema=[
                _config_field("droid_pretrained", "Pretrained DROID weights", required=True),
                _config_field("export_depth_every_frame", "Optional request flag for dense per-frame depth and pose export", required=False, default=False),
                _config_field("depth_export_stride", "Optional dense depth export stride", required=False, default=1),
                _config_field("pose_export_stride", "Optional dense pose export stride", required=False, default=1),
                _config_field("extract_every_input_frame", "Optional request flag to extract every source video frame", required=False, default=False),
                _config_field("frame_stride", "Optional source video frame extraction stride", required=False, default=1),
                _config_field("wildgs_run_timeout_sec", "WildGS subprocess wall-clock timeout in seconds", required=False, default=3600),
                _config_field("wildgs_no_output_timeout_sec", "WildGS no-output-change timeout in seconds", required=False, default=600),
                _config_field("min_free_gpu_memory_mb", "Minimum free GPU memory before starting WildGS", required=False, default=0),
                _config_field("metric3d_repo_dir", "Local Metric3D torch hub repository containing hubconf.py", required=False, default="/autodl-fs/data/models/metric3d"),
                _config_field("metric3d_depth_model", "Metric3D torch hub model name used by WildGS", required=False, default="metric3d_vit_large"),
                _config_field("metric3d_preflight_load", "Load Metric3D with torch.hub.load before starting WildGS", required=False, default=True),
                _config_field("metric3d_preflight_timeout_sec", "Metric3D torch.hub.load preflight timeout in seconds", required=False, default=300),
            ],
            health_checks=_default_health_checks(),
            artifact_capabilities=_artifact_capability(),
            job_capabilities=[JobCapability(name="wildgs_run_slam", async_supported=True, result_kind="artifact")],
            runtime=ServiceRuntimeSpec(
                module="zaiwu.services.wildgs_slam.server",
                required_config_key="droid_pretrained",
                tool_rename={
                    "wildgs_info": "wildgs_info",
                    "wildgs_run_slam": "wildgs_run_slam",
                },
                default_internal_port=19011,
            ),
            tags=common_tags + ["slam"],
        ),
        ServiceDescriptor(
            service_id=f"{common_domain}.mesh4d",
            domain=common_domain,
            owner=common_owner,
            version=common_version,
            summary="Mesh reconstruction service.",
            exposes=list(common_exposes),
            resource_profile=ResourceProfile(gpu="required", execution_targets=["gpu-host", "remote-runner"]),
            config_schema=[_config_field("ckpt_path", "Path to mesh4d checkpoint", required=True)],
            health_checks=_default_health_checks(),
            artifact_capabilities=_artifact_capability(),
            job_capabilities=[JobCapability(name="mesh4d_reconstruct", async_supported=True, result_kind="artifact")],
            runtime=ServiceRuntimeSpec(
                module="zaiwu.services.mesh4d.server",
                required_config_key="ckpt_path",
                tool_rename={
                    "mesh4d_info": "mesh4d_info",
                    "mesh4d_reconstruct": "mesh4d_reconstruct",
                },
                default_internal_port=19012,
            ),
            tags=common_tags + ["mesh"],
        ),
        ServiceDescriptor(
            service_id=f"{common_domain}.gotrack",
            domain=common_domain,
            owner=common_owner,
            version=common_version,
            summary="Single-image object pose estimation plus legacy pose refinement service.",
            exposes=list(common_exposes),
            resource_profile=ResourceProfile(gpu="optional", execution_targets=["local", "gpu-host", "remote-runner"]),
            config_schema=[
                _config_field("enabled", "Enable gotrack", default=False),
                _config_field("repo_dir", "Path to cloned GoTrack source", required=False),
                _config_field("checkpoint_path", "Path to gotrack checkpoint", required=False),
                _config_field("fastsam_checkpoint_path", "Path to FastSAM-x.pt checkpoint", required=False),
                _config_field("python_bin", "Python executable for GoTrack script", required=False),
            ],
            health_checks=_default_health_checks(),
            artifact_capabilities=_artifact_capability(),
            job_capabilities=[
                JobCapability(name="gotrack_estimate_pose", async_supported=True, result_kind="json"),
                JobCapability(name="gotrack_refine_pose", async_supported=True, result_kind="json"),
            ],
            runtime=ServiceRuntimeSpec(
                module="zaiwu.services.gotrack.server",
                required_config_key="enabled",
                tool_rename={
                    "gotrack_info": "gotrack_info",
                    "gotrack_estimate_pose": "gotrack_estimate_pose",
                    "gotrack_refine_pose": "gotrack_refine_pose",
                },
                default_internal_port=19013,
            ),
            tags=common_tags + ["tracking", "pose"],
        ),
        ServiceDescriptor(
            service_id=f"{common_domain}.hunyuan3d_image2mesh",
            domain=common_domain,
            owner=common_owner,
            version=common_version,
            summary="Reconstruct object meshes from single images with Hunyuan3D, with optional texture baking.",
            exposes=list(common_exposes),
            resource_profile=ResourceProfile(gpu="required", execution_targets=["gpu-host", "remote-runner"]),
            config_schema=[
                _config_field("model", "Hunyuan3D-2.1 model path or HuggingFace ID", default="tencent/Hunyuan3D-2.1"),
                _config_field("model_subfolder", "Shape generation subfolder", default="hunyuan3d-dit-v2-1"),
                _config_field("paint_root", "Local hy3dpaint source tree for with_texture=true", required=False),
                _config_field("paint_model_subfolder", "Paint model subfolder", default="hunyuan3d-paintpbr-v2-1"),
                _config_field("dino_ckpt_path", "Local DINOv2 checkpoint directory for with_texture=true", required=False),
                _config_field("texture_max_num_view", "Maximum texture generation views", default=6),
                _config_field("texture_resolution", "Texture generation view resolution", default=512),
                _config_field("device", "Execution device", default="cuda"),
                _config_field("warm_model", "Pre-warm the model on service startup", default=False),
            ],
            health_checks=_default_health_checks(),
            artifact_capabilities=_artifact_capability(),
            job_capabilities=[
                JobCapability(name="h3d_reconstruct_object", async_supported=True, result_kind="artifact"),
            ],
            runtime=ServiceRuntimeSpec(
                module="zaiwu.services.hunyuan3d_image2mesh.server",
                required_config_key="enabled",
                tool_rename={
                    "h3d_info": "hunyuan3d_image2mesh_info",
                    "h3d_reconstruct_object": "h3d_reconstruct_object",
                    "h3d_reconstruct_object_async": "h3d_reconstruct_object_async",
                    "h3d_job_status": "h3d_job_status",
                },
                default_internal_port=19015,
            ),
            models=[
                ModelRef(
                    model_id="tencent/Hunyuan3D-2.1",
                    runtime="python",
                    provider="huggingface",
                    location="tencent/Hunyuan3D-2.1",
                    capabilities=["image-to-3d", "mesh-generation", "texture-generation"],
                )
            ],
            tags=common_tags + ["mesh", "hunyuan3d", "image-to-3d"],
        ),
        ServiceDescriptor(
            service_id=f"{common_domain}.hunyuan3d_shapevae",
            domain=common_domain,
            owner=common_owner,
            version=common_version,
            summary="Encode and decode meshes with Hunyuan3D-2mini ShapeVAE.",
            exposes=list(common_exposes),
            resource_profile=ResourceProfile(gpu="required", execution_targets=["gpu-host", "remote-runner"]),
            config_schema=[
                _config_field("model", "Hunyuan3D-2mini model path or HuggingFace ID", default="tencent/Hunyuan3D-2mini"),
                _config_field("model_subfolder", "ShapeVAE subfolder", default="hunyuan3d-vae-v2-mini-withencoder"),
                _config_field("device", "Execution device", default="cuda"),
                _config_field("warm_model", "Pre-warm the model on service startup", default=False),
            ],
            health_checks=_default_health_checks(),
            artifact_capabilities=_artifact_capability(),
            job_capabilities=[
                JobCapability(name="h3d_shapevae_encode_mesh", async_supported=True, result_kind="artifact"),
                JobCapability(name="h3d_shapevae_decode_latents", async_supported=True, result_kind="artifact"),
                JobCapability(name="h3d_shapevae_reconstruct_mesh", async_supported=True, result_kind="artifact"),
            ],
            runtime=ServiceRuntimeSpec(
                module="zaiwu.services.hunyuan3d_shapevae.server",
                required_config_key="enabled",
                tool_rename={
                    "h3d_shapevae_info": "h3d_shapevae_info",
                    "h3d_shapevae_encode_mesh": "h3d_shapevae_encode_mesh",
                    "h3d_shapevae_decode_latents": "h3d_shapevae_decode_latents",
                    "h3d_shapevae_reconstruct_mesh": "h3d_shapevae_reconstruct_mesh",
                    "h3d_shapevae_encode_mesh_async": "h3d_shapevae_encode_mesh_async",
                    "h3d_shapevae_decode_latents_async": "h3d_shapevae_decode_latents_async",
                    "h3d_shapevae_reconstruct_mesh_async": "h3d_shapevae_reconstruct_mesh_async",
                    "h3d_shapevae_job_status": "h3d_shapevae_job_status",
                },
                default_internal_port=19014,
            ),
            models=[
                ModelRef(
                    model_id="tencent/Hunyuan3D-2mini",
                    runtime="python",
                    provider="huggingface",
                    location="tencent/Hunyuan3D-2mini",
                    capabilities=["mesh-vae", "shape-autoencoding"],
                )
            ],
            tags=common_tags + ["mesh", "hunyuan3d", "shapevae"],
        ),
    ]
    return entries


def build_platform_service_catalog() -> list[ServiceDescriptor]:
    owner = "team-infra"
    version = "0.1.0"
    return [
        ServiceDescriptor(
            service_id="platform.gateway",
            domain="platform",
            owner=owner,
            version=version,
            summary="HTTP resource gateway exposing services, jobs, artifacts, models, and runtimes.",
            exposes=["api"],
            resource_profile=ResourceProfile(execution_targets=["local", "gpu-host", "remote-runner"]),
            config_schema=[
                _config_field("host", "Gateway listen host", default="127.0.0.1"),
                _config_field("port", "Gateway listen port", default=8181),
                _config_field("worker_run_root", "Root directory used to discover supervised workers", default="/tmp/zaiwu/runs"),
                _config_field("worker_run_group", "Subdirectory used for supervised service runs", default="services"),
                _config_field("worker_refresh_seconds", "Auto-refresh interval for the worker dashboard", default=5),
            ],
            health_checks=[
                HealthCheckSpec(name="healthz", kind="http", target="/healthz"),
                HealthCheckSpec(name="readyz", kind="http", target="/readyz"),
            ],
            artifact_capabilities=_artifact_capability(),
            job_capabilities=[
                JobCapability(name="registry.snapshot", async_supported=True, result_kind="json"),
                JobCapability(name="artifacts.cleanup", async_supported=True, result_kind="json"),
            ],
            runtime=ServiceRuntimeSpec(module="zaiwu.transports.http.gateway"),
            tags=["platform", "gateway"],
        ),
        ServiceDescriptor(
            service_id="platform.jobs",
            domain="platform",
            owner=owner,
            version=version,
            summary="Asynchronous job submission, persistence, and status tracking.",
            exposes=["api"],
            resource_profile=ResourceProfile(execution_targets=["local"]),
            config_schema=[
                _config_field("state_dir", "Persistent job state directory", default="/tmp/zaiwu/jobs"),
                _config_field("max_workers", "Maximum concurrent workers", default=4),
            ],
            health_checks=[HealthCheckSpec(name="job_state_dir", kind="filesystem", target="/tmp/zaiwu/jobs")],
            artifact_capabilities=ArtifactCapability(),
            job_capabilities=[
                JobCapability(name="registry.snapshot", async_supported=True, result_kind="json"),
                JobCapability(name="artifacts.cleanup", async_supported=True, result_kind="json"),
            ],
            runtime=ServiceRuntimeSpec(module="zaiwu.platform.jobs.manager"),
            tags=["platform", "jobs"],
        ),
        ServiceDescriptor(
            service_id="platform.registry",
            domain="platform",
            owner=owner,
            version=version,
            summary="Service directory and contract registry for platform services.",
            exposes=["api"],
            resource_profile=ResourceProfile(execution_targets=["local"]),
            config_schema=[_config_field("owner", "Default catalog owner", default="team-infra")],
            health_checks=[HealthCheckSpec(name="catalog", kind="in_memory")],
            artifact_capabilities=ArtifactCapability(),
            job_capabilities=[JobCapability(name="registry.snapshot", async_supported=True, result_kind="json")],
            runtime=ServiceRuntimeSpec(module="zaiwu.platform.registry.service_registry"),
            tags=["platform", "registry"],
        ),
        ServiceDescriptor(
            service_id="platform.ops",
            domain="platform",
            owner=owner,
            version=version,
            summary="Operational tooling for doctor, catalog inspection, and service description.",
            exposes=["cli"],
            resource_profile=ResourceProfile(execution_targets=["local"]),
            config_schema=[_config_field("doctor_output", "Doctor report output mode", default="stdout")],
            health_checks=[HealthCheckSpec(name="cli", kind="process")],
            artifact_capabilities=ArtifactCapability(),
            job_capabilities=[],
            runtime=ServiceRuntimeSpec(module="zaiwu.ops.cli"),
            tags=["platform", "ops"],
        ),
    ]
