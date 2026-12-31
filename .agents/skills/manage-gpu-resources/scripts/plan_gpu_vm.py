"""Print one GCE creation command for review. Never run it or contact GCP."""

import argparse
import re
import shlex

MACHINES = {"a100": "a2-highgpu-1g", "h100": "a3-highgpu-1g"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, help="Google Cloud project ID")
    parser.add_argument("--zone", required=True, help="GCE zone, e.g. asia-northeast1-c")
    parser.add_argument("--name", required=True, help="Unique name starting with assetink-gpu-")
    parser.add_argument("--gpu", required=True, choices=MACHINES)
    parser.add_argument("--minutes", required=True, type=int, help="Lifetime including setup and export")
    parser.add_argument("--provisioning", required=True, choices=("standard", "spot", "flex-start"))
    parser.add_argument("--disk-gb", type=int, default=100)
    parser.add_argument("--subnet", default="default")
    parser.add_argument("--no-address", action="store_true", help="Use private networking only")
    args = parser.parse_args()

    if not re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", args.project):
        parser.error("Use a Google Cloud project ID (6–30 characters).")
    if not re.fullmatch(r"[a-z]+-[a-z]+[0-9]+-[a-z]", args.zone):
        parser.error("Specify a zone, including its final letter.")
    if not re.fullmatch(r"assetink-gpu-[a-z0-9-]{0,49}[a-z0-9]", args.name):
        parser.error("Use an assetink-gpu- name of up to 63 characters.")
    if not re.fullmatch(r"[a-z](?:[a-z0-9-]{0,61}[a-z0-9])?", args.subnet):
        parser.error("Specify the subnet name in the selected project.")
    if args.gpu == "h100" and args.provisioning == "standard":
        parser.error("A single H100 requires --provisioning flex-start or spot.")
    if args.provisioning == "flex-start" and not 10 <= args.minutes <= 7 * 24 * 60:
        parser.error("Flex-start requires a duration from 10 minutes to 7 days.")
    if not 1 <= args.minutes <= 120 * 24 * 60:
        parser.error("Choose a duration from one minute to 120 days.")
    if args.disk_gb < 10:
        parser.error("Ubuntu requires a boot disk of at least 10 GB.")

    # Both machine types already include one GPU. Keep the development VM separate.
    command = [
        "gcloud", "compute", "instances", "create", args.name,
        f"--project={args.project}", f"--zone={args.zone}",
        f"--machine-type={MACHINES[args.gpu]}",
        "--image-project=ubuntu-os-cloud", "--image-family=ubuntu-2404-lts-amd64",
        "--boot-disk-type=pd-balanced", f"--boot-disk-size={args.disk_gb}GB",
        "--boot-disk-auto-delete", "--no-service-account", "--no-scopes",
        "--maintenance-policy=TERMINATE", "--no-restart-on-failure",
        f"--provisioning-model={args.provisioning.upper().replace('-', '_')}",
        f"--max-run-duration={args.minutes}m", "--instance-termination-action=DELETE",
        "--labels=app=assetink,role=diffusion,temporary=true",
    ]
    if args.provisioning == "flex-start":
        command.extend(["--request-valid-for-duration=90s", "--reservation-affinity=none"])
    if args.gpu == "h100":
        # A3 High requires gVNIC. Keep all NIC settings in a single flag.
        nic = f"--network-interface=subnet={args.subnet},nic-type=GVNIC"
        command.append(nic + (",no-address" if args.no_address else ""))
    else:
        command.append(f"--subnet={args.subnet}")
        if args.no_address:
            command.append("--no-address")
    print(shlex.join(command))


if __name__ == "__main__":
    main()
