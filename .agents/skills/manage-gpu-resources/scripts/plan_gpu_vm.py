"""Print one GCE creation command for review. Never run it or contact GCP."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import shlex

STUDIO_VM_NAME = "assetink-gpu-studio-a100"
GPU_TYPES = ("a100", "h100")
MACHINES = {
    ("a100", 1): "a2-highgpu-1g",
    ("h100", 1): "a3-highgpu-1g",
    ("h100", 2): "a3-highgpu-2g",
}
PROFILES = {
    "a100-1g": ("a100", 1),
    "h100-1g": ("h100", 1),
    "h100-2g": ("h100", 2),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, help="Google Cloud project ID")
    parser.add_argument("--zone", required=True, help="GCE zone, e.g. asia-northeast1-c")
    parser.add_argument("--name", required=True, help="Unique name starting with assetink-gpu-")
    parser.add_argument(
        "--gpu",
        choices=GPU_TYPES,
        help="GPU family (a100 or h100); optional when --profile is set",
    )
    parser.add_argument(
        "--gpu-count",
        type=int,
        default=None,
        help="Number of GPUs (1 for a100; 1 or 2 for h100; defaults to 1 with --gpu)",
    )
    parser.add_argument(
        "--profile",
        choices=tuple(PROFILES),
        help="Preset GPU profile (a100-1g, h100-1g, or h100-2g)",
    )
    parser.add_argument("--minutes", required=True, type=int, help="Lifetime including setup and export")
    parser.add_argument("--provisioning", required=True, choices=("standard", "spot", "flex-start"))
    parser.add_argument("--disk-gb", type=int, default=100)
    parser.add_argument("--subnet", default="default")
    parser.add_argument("--no-address", action="store_true", help="Use private networking only")
    parser.add_argument("--studio-owner", help="Opt in to a reusable, auto-stopping Studio A100")
    return parser


def resolve_gpu_config(
    parser: argparse.ArgumentParser,
    gpu: str | None,
    gpu_count: int | None,
    profile: str | None,
) -> tuple[str, int, str]:
    if profile is not None:
        profile_gpu, profile_count = PROFILES[profile]
        if gpu is not None and gpu != profile_gpu:
            parser.error(f"--profile {profile} conflicts with --gpu {gpu}.")
        if gpu_count is not None and gpu_count != profile_count:
            parser.error(f"--profile {profile} conflicts with --gpu-count {gpu_count}.")
        resolved_gpu, resolved_count = profile_gpu, profile_count
    else:
        if gpu is None:
            parser.error("Specify either --gpu or --profile.")
        resolved_gpu = gpu
        resolved_count = 1 if gpu_count is None else gpu_count

    machine_type = MACHINES.get((resolved_gpu, resolved_count))
    if machine_type is None:
        parser.error(
            f"Unsupported GPU configuration: {resolved_gpu} x{resolved_count}. "
            "Supported configurations: a100 (1 GPU), h100 (1 or 2 GPUs)."
        )
    return resolved_gpu, resolved_count, machine_type


def plan_command(argv: list[str] | None = None) -> list[str]:
    parser = build_parser()
    args = parser.parse_args(argv)
    gpu, gpu_count, machine_type = resolve_gpu_config(
        parser, args.gpu, args.gpu_count, args.profile
    )

    if args.studio_owner is not None:
        if (
            not re.fullmatch("[0-9a-f]{24}", args.studio_owner)
            or gpu != "a100"
            or gpu_count != 1
            or args.provisioning != "standard"
            or args.name != STUDIO_VM_NAME
            or not 1 <= args.minutes <= 720
        ):
            parser.error(
                "Studio requires a fixed name, owner ID and a standard single A100 limited to 12 hours."
            )
    elif args.name == STUDIO_VM_NAME:
        parser.error(
            f"VM name {STUDIO_VM_NAME!r} is reserved for Studio A100 (--studio-owner); "
            "choose a distinct temporary VM name."
        )

    if not re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", args.project):
        parser.error("Use a Google Cloud project ID (6–30 characters).")
    if not re.fullmatch(r"[a-z]+-[a-z]+[0-9]+-[a-z]", args.zone):
        parser.error("Specify a zone, including its final letter.")
    if not re.fullmatch(r"assetink-gpu-[a-z0-9-]{0,49}[a-z0-9]", args.name):
        parser.error("Use an assetink-gpu- name of up to 63 characters.")
    if not re.fullmatch(r"[a-z](?:[a-z0-9-]{0,61}[a-z0-9])?", args.subnet):
        parser.error("Specify the subnet name in the selected project.")
    if gpu == "h100" and args.provisioning == "standard":
        parser.error(
            f"H100 ({machine_type}) requires --provisioning flex-start or spot; "
            "standard on-demand provisioning is disallowed."
        )
    if args.provisioning == "flex-start" and not 10 <= args.minutes <= 7 * 24 * 60:
        parser.error("Flex-start requires a duration from 10 minutes to 7 days.")
    if not 1 <= args.minutes <= 120 * 24 * 60:
        parser.error("Choose a duration from one minute to 120 days.")
    if args.disk_gb < 10:
        parser.error("Ubuntu requires a boot disk of at least 10 GB.")

    # Machine types already bundle their GPUs (1x A100, 1x H100, or 2x H100).
    # Keep the development VM separate.
    command = [
        "gcloud", "compute", "instances", "create", args.name,
        f"--project={args.project}", f"--zone={args.zone}",
        f"--machine-type={machine_type}",
        "--image-project=ubuntu-os-cloud", "--image-family=ubuntu-2404-lts-amd64",
        "--boot-disk-type=pd-balanced", f"--boot-disk-size={args.disk_gb}GB",
        "--boot-disk-auto-delete", "--no-service-account", "--no-scopes",
        "--maintenance-policy=TERMINATE", "--no-restart-on-failure",
        f"--provisioning-model={args.provisioning.upper().replace('-', '_')}",
        f"--max-run-duration={args.minutes}m",
    ]
    if args.studio_owner:
        watchdog = Path(__file__).resolve().parents[4] / "server/studio/watchdog.sh"
        command.extend([
            "--instance-termination-action=STOP",
            f"--labels=app=assetink,role=diffusion,temporary=false,studio={args.studio_owner}",
            f"--metadata-from-file=startup-script={watchdog}",
        ])
    else:
        command.extend([
            "--instance-termination-action=DELETE",
            "--labels=app=assetink,role=diffusion,temporary=true",
        ])
    if args.provisioning == "flex-start":
        command.extend(["--request-valid-for-duration=90s", "--reservation-affinity=none"])
    if gpu == "h100":
        # A3 High (1g and 2g) requires gVNIC. Keep all NIC settings in a single flag.
        nic = f"--network-interface=subnet={args.subnet},nic-type=GVNIC"
        command.append(nic + (",no-address" if args.no_address else ""))
    else:
        command.append(f"--subnet={args.subnet}")
        if args.no_address:
            command.append("--no-address")
    return command


def main(argv: list[str] | None = None) -> None:
    print(shlex.join(plan_command(argv)))


if __name__ == "__main__":
    main()
