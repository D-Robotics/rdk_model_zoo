"""Explicit YOLOv5 artifact preparation from the active manifest."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from utils.py_utils.assets import download_asset
from samples.vision.yolov5.runtime.python.cli import (
    list_models,
    list_segmentation_models,
    resolve_segmentation_asset,
    resolve_selection,
)


def download_target(target, output_dir=None, *, variant=None, asset_id=None, task='detect'):
    if task in ('segment', 'seg'):
        selection = resolve_segmentation_asset(target, variant=variant, asset_id=asset_id)
    else:
        selection = resolve_selection(target, variant=variant, asset_id=asset_id)
    path = Path(output_dir).expanduser() / selection.asset.filename if output_dir is not None else selection.model_path
    digest = download_asset(selection.asset, path)
    return selection.asset, path, digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('detect', 'segment', 'seg'), default='detect')
    parser.add_argument('--target', choices=('x5', 's100', 's100p', 's600'))
    parser.add_argument('--variant')
    parser.add_argument('--asset-id')
    parser.add_argument('--output-dir')
    parser.add_argument('--list-models', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.list_models:
        target = args.target or 'auto'
        return list_segmentation_models(target) if args.task in ('segment', 'seg') else list_models(target)
    if not args.target:
        parser.error('--target is required unless --list-models is given.')
    try:
        if args.dry_run:
            selection = (
                resolve_segmentation_asset(args.target, variant=args.variant, asset_id=args.asset_id)
                if args.task in ('segment', 'seg')
                else resolve_selection(args.target, variant=args.variant, asset_id=args.asset_id)
            )
            path = Path(args.output_dir).expanduser() / selection.asset.filename if args.output_dir is not None else selection.model_path
            print(f'{selection.asset.reference}\nTarget path: {path}\nURL: {selection.asset.url}\nPublisher SHA-256: {selection.asset.sha256 or "unknown"}')
            return 0
        asset, path, digest = download_target(
            args.target, args.output_dir, variant=args.variant, asset_id=args.asset_id, task=args.task
        )
        print(f'{asset.reference}\nSaved: {path}\nObserved SHA-256: {digest}\nPublisher SHA-256: {asset.sha256 or "unknown"}')
        return 0
    except (ValueError, OSError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
