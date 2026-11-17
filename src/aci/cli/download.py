#!/usr/bin/env python3
"""
ACI Next v2 — Dataset Downloader.

Downloads curated datasets for each curriculum stage from Hugging Face,
focused on cognitive abilities: reasoning, memory, metacognition,
planning, generation, and tool use.
"""
import argparse
import sys

from aci.data.downloader import (
    download_all_stages,
    download_stage_datasets,
    list_available_datasets,
)


def main():
    parser = argparse.ArgumentParser(description="Download ACI Next datasets")
    parser.add_argument(
        "--stage", type=int, choices=[1, 2, 3, 4, 5], default=None,
        help="Curriculum stage to download (1-5). If omitted, downloads all."
    )
    parser.add_argument(
        "--output-dir", type=str, default="datasets/raw",
        help="Output directory for raw datasets"
    )
    parser.add_argument(
        "--max-records", type=int, default=None,
        help="Max records per dataset"
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List available datasets by stage and exit"
    )
    args = parser.parse_args()

    if args.list:
        datasets = list_available_datasets()
        for stage_key, items in datasets.items():
            print(f"\n{stage_key}:")
            for item in items:
                print(f"  - {item['name']} ({item['task']}) — {item['description']}")
                print(f"    License: {item['license']} | Max: {item['max_records']}")
        return

    if args.stage:
        print(f"Downloading stage {args.stage} datasets...")
        files = download_stage_datasets(
            args.stage,
            output_dir=args.output_dir,
            max_records_per_dataset=args.max_records,
        )
        print(f"\nDownloaded {len(files)} files for stage {args.stage}")
    else:
        print("Downloading all stages (1-5)...")
        results = download_all_stages(
            output_dir=args.output_dir,
            max_records_per_dataset=args.max_records,
        )
        total = sum(len(v) for v in results.values())
        print(f"\nDownloaded {total} files across all stages")


if __name__ == "__main__":
    main()
