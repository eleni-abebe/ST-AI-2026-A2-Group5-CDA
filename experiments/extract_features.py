"""CLI utility to extract and cache ResNet-50 features for Office-Home or DomainNet."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets import (
    DOMAINNET126_DOMAINS,
    DOMAINNET_DOMAINS,
    OFFICE_HOME_DOMAINS,
    extract_resnet50_features_for_root,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen ResNet-50 features per domain.")
    parser.add_argument("--dataset", required=True, choices=["office_home", "domainnet126", "domainnet"])
    parser.add_argument("--data-root", required=True, help="Directory containing domain subfolders.")
    parser.add_argument("--cache-dir", required=True, help="Output directory for .pt feature caches.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--class-list",
        default="",
        help="Optional text file with one class-folder name per line (required for DomainNet-126, "
        "which is a 126-class subset of the 345 DomainNet classes).",
    )
    args = parser.parse_args()

    if args.dataset == "domainnet126" and not args.class_list:
        print(
            "WARNING: --dataset domainnet126 without --class-list will use every class folder "
            "found under --data-root (345 for the full DomainNet release)."
        )

    if args.dataset == "office_home":
        domains = OFFICE_HOME_DOMAINS
    elif args.dataset == "domainnet126":
        domains = DOMAINNET126_DOMAINS
    else:
        domains = DOMAINNET_DOMAINS

    extract_resnet50_features_for_root(
        dataset_root=args.data_root,
        domain_names=domains,
        cache_dir=args.cache_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        class_list=args.class_list or None,
    )


if __name__ == "__main__":
    main()
