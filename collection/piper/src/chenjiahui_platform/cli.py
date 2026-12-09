from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .config import ConfigError
from .errors import PlatformError
from .paths import WorkspacePaths, validate_identifier
from .registry import ProjectRegistry
from .runs import prepare_run, resolve_run_config


def _json_print(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def _registry() -> ProjectRegistry:
    return ProjectRegistry(WorkspacePaths.discover())


def command_root(_args: argparse.Namespace) -> int:
    print(WorkspacePaths.discover().root)
    return 0


def command_list(args: argparse.Namespace) -> int:
    projects = _registry().list_projects(include_disabled=not args.enabled_only)
    if not projects:
        print("No registered projects.")
        return 0
    for project in projects:
        state = "enabled" if project.enabled else "disabled"
        print(f"{project.project_id}\t{state}\t{project.display_name}")
    return 0


def command_validate(args: argparse.Namespace) -> int:
    registry = _registry()
    profile_count = registry.validate_all_profiles()
    if args.project:
        project = registry.get_project(args.project)
        print(
            f"OK project={project.project_id} enabled={str(project.enabled).lower()} "
            f"digest={project.digest} profiles={profile_count}"
        )
        return 0
    projects = registry.list_projects(include_disabled=True)
    print(f"OK projects={len(projects)} profiles={profile_count}")
    return 0


def command_show(args: argparse.Namespace) -> int:
    registry = _registry()
    project = registry.get_project(args.project)
    result = {
        "project": project.raw,
        "project_digest": project.digest,
        "derived_storage": {
            "data_root": str(registry.paths.data_root(project.project_id)),
            "checkpoint_root": str(registry.paths.checkpoint_root(project.project_id)),
            "run_root": str(registry.paths.run_root(project.project_id)),
            "artifact_root": str(registry.paths.artifact_root(project.project_id)),
        },
    }
    if project.collection is not None:
        from .collection_adapter import collection_preview

        result["collection"] = collection_preview(registry, project.project_id)
    _json_print(result)
    return 0


def command_resolve(args: argparse.Namespace) -> int:
    _json_print(
        resolve_run_config(
            _registry(),
            args.project,
            args.mode,
            collection_type_id=args.collection_type,
        )
    )
    return 0


def command_prepare_run(args: argparse.Namespace) -> int:
    manifest = prepare_run(
        _registry(),
        args.project,
        args.mode,
        run_id=args.run_id,
        collection_type_id=args.collection_type,
    )
    print(manifest)
    return 0


def command_collection_preview(args: argparse.Namespace) -> int:
    from .collection_adapter import collection_preview

    _json_print(
        collection_preview(_registry(), args.project, args.collection_type)
    )
    return 0


def command_collection_check(args: argparse.Namespace) -> int:
    from .collection_adapter import static_check_collection

    result = static_check_collection(
        _registry(), args.project, args.collection_type
    )
    _json_print(result)
    return 0 if result["ok"] else 2


def command_launch_collection(args: argparse.Namespace) -> int:
    from .collection_adapter import launch_collection

    return launch_collection(
        _registry(),
        args.project,
        args.collection_type,
        confirmation=args.confirm_target,
        confirmation_token=args.confirm_token,
    )


def command_checkpoint_list(args: argparse.Namespace) -> int:
    from .checkpoint_assets import list_checkpoint_assets, verify_checkpoint_asset

    assets = list_checkpoint_assets(_registry().paths, args.project)
    _json_print(
        [
            {
                "model_id": asset.model_id,
                "asset_id": asset.asset_id,
                "display_name": asset.display_name,
                "status": asset.status,
                "global_step": asset.global_step,
                "task_type_id": asset.task_type_id,
                "model_sha256": asset.model_sha256,
                "norm_sha256": asset.norm_sha256,
                "fast_verification": verify_checkpoint_asset(
                    asset, verify_hashes=False
                ),
            }
            for asset in assets
        ]
    )
    return 0


def command_checkpoint_verify(args: argparse.Namespace) -> int:
    from .checkpoint_assets import load_checkpoint_asset, verify_checkpoint_asset

    asset = load_checkpoint_asset(
        _registry().paths, args.project, args.model, args.asset
    )
    result = verify_checkpoint_asset(asset, verify_hashes=not args.fast)
    _json_print(result)
    return 0 if result["ok"] else 2


def command_inference_mock(args: argparse.Namespace) -> int:
    from .workflow_plans import prepare_inference_mock

    path = prepare_inference_mock(
        _registry(),
        args.project,
        args.model,
        args.asset,
        merge_strategy=args.merge_strategy,
        run_id=args.run_id,
    )
    print(path)
    return 0


def command_inference_runtime_check(args: argparse.Namespace) -> int:
    """Validate one exact Logistics model contract, optionally loading it safely."""

    if args.project != "logistics":
        raise ConfigError(
            "inference-runtime-check currently supports only the logistics project"
        )
    if args.merge_strategy == "rtc":
        raise ConfigError("Inference-guidance RTC is not implemented; use the matching rtc_prefix checkpoint strategy")
    from .hard_sft_contract import strategy_for
    if args.merge_strategy != strategy_for(args.model):
        raise ConfigError("Selected strategy does not match the checkpoint training contract")

    registry = _registry()
    from .logistics_pi05_server import load_server_contract

    contract = load_server_contract(
        registry.paths,
        args.project,
        args.model,
        args.asset,
    )
    result = {
        **contract.server_metadata(),
        "schema_version": 1,
        "status": "passed",
        "ok": True,
        "check_mode": "contract_only",
        "merge_strategy": args.merge_strategy,
        "contract_validated": True,
        "runtime_instantiated": False,
        "model_loaded": False,
        "transport_preflight_passed": False,
        "hardware_accessed": False,
        "camera_accessed": False,
        "can_accessed": False,
        "robot_control_accessed": False,
        "runtime_cleaned_up": False,
    }
    if not args.load_warmup:
        _json_print(result)
        return 0

    from .checkpoint_assets import load_checkpoint_asset
    from .inference_runtime import LogisticsPi05RuntimeAdapter
    from .inference_session import InferenceSelection
    from .workflow_plans import inference_preview

    asset = load_checkpoint_asset(
        registry.paths,
        args.project,
        args.model,
        args.asset,
    )
    preview = inference_preview(
        registry,
        args.project,
        asset,
        args.merge_strategy,
    )
    if preview.get("model_load_ready") is not True:
        blockers = preview.get("model_load_blockers")
        details = "; ".join(str(item) for item in blockers or ())
        raise ConfigError(
            "Exact inference selection is not ready for model load"
            + (f": {details}" if details else "")
        )
    selection = InferenceSelection(
        project_id=args.project,
        asset_identity=asset.identity,
        merge_strategy=args.merge_strategy,
        selection_contract_sha256=str(preview["selection_contract_sha256"]),
    )

    adapter = None
    try:
        adapter = LogisticsPi05RuntimeAdapter(registry)
        adapter.load(selection)
        adapter.transport_preflight(selection)
        result.update(
            {
                "check_mode": "load_warmup",
                "selection_contract_sha256": selection.selection_contract_sha256,
                "runtime_instantiated": True,
                "model_loaded": True,
                "transport_preflight_passed": True,
            }
        )
    finally:
        if adapter is not None:
            try:
                adapter.unload()
            finally:
                adapter.shutdown()

    result["runtime_cleaned_up"] = True
    _json_print(result)
    return 0


def command_post_train_methods(_args: argparse.Namespace) -> int:
    from .workflow_plans import list_post_training_methods

    _json_print([method.raw for method in list_post_training_methods(_registry())])
    return 0


def command_post_train_plan(args: argparse.Namespace) -> int:
    from .workflow_plans import prepare_post_training_plan

    path = prepare_post_training_plan(
        _registry(),
        args.project,
        args.method,
        args.model,
        args.asset,
        run_id=args.run_id,
    )
    print(path)
    return 0


def command_init_project(args: argparse.Namespace) -> int:
    paths = WorkspacePaths.discover()
    project_id = validate_identifier(args.project, label="project ID")
    display_name = args.display_name.strip()
    if not display_name:
        raise ConfigError("display name cannot be empty")
    target_dir = paths.project_dir(project_id)
    if target_dir.exists():
        raise ConfigError(f"Project directory already exists: {target_dir}")

    config = {
        "schema_version": 2,
        "project_id": project_id,
        "display_name": display_name,
        "enabled": False,
        "task": {
            "prompt": "REPLACE_WITH_REVIEWED_TASK_PROMPT",
            "prompt_reviewed": False,
            "annotation_family": project_id,
            "start_pose": [0.0] * 14,
            "failure_labels": ["operator_abort", "bad_recording"],
        },
        "profiles": {
            "robot": "piper_dual_arm_4cam",
            "policy": "pi05_h50_30hz",
        },
        "modes": ["human_collect", "inference", "rollout", "dagger", "online_rl"],
        "collection": {
            "schema_version": 2,
            "adapter_id": "human_collect_v2",
            "default_type_id": "default_task",
            "types": [
                {
                    "type_id": "default_task",
                    "display_name": "Default task",
                    "dataset_name": f"{project_id}_default_task_c0001",
                    "capture_contract_id": "capture_c0001",
                    "stream_id": "demonstrations",
                    "task_prompt": "REPLACE_WITH_REVIEWED_COLLECTION_PROMPT",
                    "prompt_reviewed": False,
                    "annotation_family": f"{project_id}_default",
                    "protocol_id": "default_task_protocol_v0001",
                    "protocol_reviewed": False,
                    "annotation_schema_id": "default_task_episode_v0001",
                    "failure_schema_id": "default_task_failures_v0001",
                    "success_definition": (
                        "REPLACE_WITH_EXACT_REVIEWED_SUCCESS_DEFINITION"
                    ),
                }
            ],
            "capture_view_id": "piper_rgb_4cam_v1",
            "capture_camera_roles": [
                "head",
                "left_wrist",
                "right_wrist",
                "front_view",
            ],
            "canonical_video_roles": [
                "head",
                "left_wrist",
                "right_wrist",
                "front_view",
            ],
            "default_training_view_id": "rgb_3cam_v1",
            "training_views": [
                {
                    "view_id": "rgb_3cam_v1",
                    "display_name": "Three-camera training view",
                    "camera_roles": ["head", "left_wrist", "right_wrist"],
                },
                {
                    "view_id": "rgb_4cam_v1",
                    "display_name": "Four-camera training view",
                    "camera_roles": [
                        "head",
                        "left_wrist",
                        "right_wrist",
                        "front_view",
                    ],
                },
            ],
            "fps": 30,
            "num_episodes": 500,
            "episode_time_s": 120,
            "resume": True,
            "camera_width": 640,
            "camera_height": 480,
        },
        "migration_status": "new_unreviewed_project",
    }
    target_dir.mkdir(parents=False, exist_ok=False)
    target_file = target_dir / "project.json"
    try:
        with target_file.open("x", encoding="utf-8") as handle:
            json.dump(config, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except Exception:
        try:
            target_dir.rmdir()
        except OSError:
            pass
        raise
    print(target_file)
    print("Project is disabled; review every contract before setting enabled=true.")
    return 0


def command_web(args: argparse.Namespace) -> int:
    from .web_server import serve

    serve(_registry(), args.port)
    return 0


def command_gui(_args: argparse.Namespace) -> int:
    try:
        from .qt_gui import launch_gui
    except ImportError as exc:
        try:
            from .gui import launch_gui
        except ImportError:
            raise ConfigError(
                "Neither PyQt5 nor Tkinter is available in the selected Python. "
                "Set CHENJIAHUI_PYTHON to a reviewed Python 3.11+ GUI interpreter."
            ) from exc

    launch_gui()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cjh",
        description="Safely manage configuration-driven robotics projects.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    root_parser = subparsers.add_parser("root", help="Print the verified workspace root")
    root_parser.set_defaults(handler=command_root)

    list_parser = subparsers.add_parser("list", help="List registered projects")
    list_parser.add_argument(
        "--enabled-only", action="store_true", help="Hide disabled projects"
    )
    list_parser.set_defaults(handler=command_list)

    validate_parser = subparsers.add_parser("validate", help="Validate profiles/projects")
    validate_parser.add_argument("--project", help="Validate one project")
    validate_parser.set_defaults(handler=command_validate)

    show_parser = subparsers.add_parser("show", help="Show a project and derived paths")
    show_parser.add_argument("project")
    show_parser.set_defaults(handler=command_show)

    resolve_parser = subparsers.add_parser("resolve", help="Resolve a run without writing")
    resolve_parser.add_argument("project")
    resolve_parser.add_argument("--mode", required=True)
    resolve_parser.add_argument(
        "--collection-type",
        help="Required when resolving human_collect",
    )
    resolve_parser.set_defaults(handler=command_resolve)

    prepare_parser = subparsers.add_parser(
        "prepare-run", help="Create a contained run directory and immutable manifest"
    )
    prepare_parser.add_argument("project")
    prepare_parser.add_argument("--mode", required=True)
    prepare_parser.add_argument("--run-id")
    prepare_parser.add_argument(
        "--collection-type",
        help="Required when preparing human_collect",
    )
    prepare_parser.set_defaults(handler=command_prepare_run)

    preview_parser = subparsers.add_parser(
        "collection-preview",
        help="Show the shared GUI binding and contained dataset paths without hardware access",
    )
    preview_parser.add_argument("project")
    preview_parser.add_argument("--collection-type", required=True)
    preview_parser.set_defaults(handler=command_collection_preview)

    check_parser = subparsers.add_parser(
        "collection-check",
        help="Verify collection configuration and pinned read-only GUI dependencies",
    )
    check_parser.add_argument("project")
    check_parser.add_argument("--collection-type", required=True)
    check_parser.set_defaults(handler=command_collection_check)

    launch_parser = subparsers.add_parser(
        "launch-collection",
        help="Launch the shared real-hardware collection GUI after fail-closed checks",
    )
    launch_parser.add_argument("project")
    launch_parser.add_argument("--collection-type", required=True)
    launch_parser.add_argument(
        "--confirm-target",
        required=True,
        help="Must exactly match <project_id>/<collection_type_id>",
    )
    launch_parser.add_argument(
        "--confirm-token",
        required=True,
        help="Must exactly match launch_confirmation_token from collection-preview",
    )
    launch_parser.set_defaults(handler=command_launch_collection)

    checkpoint_list_parser = subparsers.add_parser(
        "checkpoint-list", help="List immutable checkpoint assets for one project"
    )
    checkpoint_list_parser.add_argument("project")
    checkpoint_list_parser.set_defaults(handler=command_checkpoint_list)

    checkpoint_verify_parser = subparsers.add_parser(
        "checkpoint-verify", help="Verify one immutable checkpoint asset"
    )
    checkpoint_verify_parser.add_argument("project")
    checkpoint_verify_parser.add_argument("--model", required=True)
    checkpoint_verify_parser.add_argument("--asset", required=True)
    checkpoint_verify_parser.add_argument(
        "--fast", action="store_true", help="Check files and sizes without hashing"
    )
    checkpoint_verify_parser.set_defaults(handler=command_checkpoint_verify)

    inference_mock_parser = subparsers.add_parser(
        "inference-mock", help="Prepare a no-hardware legacy or RTC inference mock run"
    )
    inference_mock_parser.add_argument("project")
    inference_mock_parser.add_argument("--model", required=True)
    inference_mock_parser.add_argument("--asset", required=True)
    inference_mock_parser.add_argument(
        "--merge-strategy", choices=("legacy", "rtc", "rtc_prefix"), default="legacy"
    )
    inference_mock_parser.add_argument("--run-id")
    inference_mock_parser.set_defaults(handler=command_inference_mock)

    inference_runtime_parser = subparsers.add_parser(
        "inference-runtime-check",
        help=(
            "Validate an exact Logistics PI0.5 contract, optionally loading and "
            "running a hardware-free synthetic transport preflight"
        ),
    )
    inference_runtime_parser.add_argument("project")
    inference_runtime_parser.add_argument("--model", required=True)
    inference_runtime_parser.add_argument("--asset", required=True)
    inference_runtime_parser.add_argument(
        "--merge-strategy", choices=("legacy", "rtc", "rtc_prefix"), default="legacy"
    )
    inference_runtime_parser.add_argument(
        "--load-warmup",
        action="store_true",
        help="Load, warm up and run a synthetic 3-camera/14D transport check",
    )
    inference_runtime_parser.set_defaults(handler=command_inference_runtime_check)

    post_methods_parser = subparsers.add_parser(
        "post-train-methods", help="List configured post-training methods"
    )
    post_methods_parser.set_defaults(handler=command_post_train_methods)

    post_plan_parser = subparsers.add_parser(
        "post-train-plan", help="Prepare a no-launch post-training plan"
    )
    post_plan_parser.add_argument("project")
    post_plan_parser.add_argument("--method", required=True)
    post_plan_parser.add_argument("--model", required=True)
    post_plan_parser.add_argument("--asset", required=True)
    post_plan_parser.add_argument("--run-id")
    post_plan_parser.set_defaults(handler=command_post_train_plan)

    init_parser = subparsers.add_parser("init-project", help="Create a disabled project config")
    init_parser.add_argument("project")
    init_parser.add_argument("--display-name", required=True)
    init_parser.set_defaults(handler=command_init_project)

    web_parser = subparsers.add_parser("web", help="Open the local HTTP experiment console")
    web_parser.add_argument("--port", type=int, default=8765)
    web_parser.set_defaults(handler=command_web)

    gui_parser = subparsers.add_parser(
        "gui", help="Open the unified reviewed-workflow browser"
    )
    gui_parser.set_defaults(handler=command_gui)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (PlatformError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
