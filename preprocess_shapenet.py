#!/usr/bin/env python3
"""Validate ShapeNet scenes, create splits and compute training statistics."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys
import tempfile

from tqdm import tqdm

import preprocess as common
from gen_data_shapenet import (IMAGE_ROOT, DEFAULT_MAX_SPLATS, DEFAULT_TRAIN_STEPS,
                              checkpoint_name, gs_dataset_root, metrics_name,
                              scene_root)

FIELDS = ['scene_id', 'synset_id', 'image_count', 'num_gs', 'psnr', 'ssim', 'lpips', 'ellipse_time']
SPLITS = ('train', 'val', 'test')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image-dataset-root', '--image_dataset_root', type=Path, default=IMAGE_ROOT)
    p.add_argument('--gs-dataset-root', '--gs_dataset_root', type=Path)
    p.add_argument('--strategy', choices=['mcmc', 'default'], default='mcmc')
    p.add_argument('--max-splats', type=int, default=DEFAULT_MAX_SPLATS)
    p.add_argument('--resolutions', '--resolution', type=int, nargs='+', default=[128])
    p.add_argument('--split-ratios', type=float, nargs=3, metavar=('TRAIN', 'VAL', 'TEST'), default=[0.9, 0.05, 0.05])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--train-steps', type=int, default=DEFAULT_TRAIN_STEPS)
    p.add_argument('--psnr-threshold', '--psnr_threshold', type=float, default=common.DEFAULT_PSNR_THRESHOLD)
    p.add_argument('--skip-statistics', action='store_true', help='Generate splits and counts without loading checkpoints')
    p.add_argument('--statistics-max-gs-num', type=int, default=1_000_000)
    p.add_argument('--statistics-remove-outlier-ndevs', type=float, default=0.0)
    p.add_argument('--grid-statistics-only', action='store_true', help='Compute cube statistics from every scene in existing training manifests')
    p.add_argument('--grid-gs-count', type=int, default=4096, help='Fixed number of Gaussians per grid target')
    p.add_argument('--grid-remove-outlier-ndevs', type=float, default=3.0)
    p.add_argument('--grid-statistics-output', type=Path, help='Override dataset-local grid_statistics.json (one resolution only)')
    args = p.parse_args(argv)
    if min(args.resolutions) <= 0 or len(args.resolutions) != len(set(args.resolutions)):
        p.error('resolutions must be distinct positive integers')
    if args.statistics_max_gs_num <= 0 or args.train_steps <= 0 or args.max_splats < 4:
        p.error('train steps and maximum Gaussian count must be positive, and max splats at least 4')
    if any(not math.isfinite(x) or x < 0 for x in args.split_ratios) or not math.isclose(sum(args.split_ratios), 1.0, abs_tol=1e-8):
        p.error('split ratios must be finite, non-negative, and sum to 1')
    if not math.isfinite(args.psnr_threshold) or not math.isfinite(args.statistics_remove_outlier_ndevs) or args.statistics_remove_outlier_ndevs < 0:
        p.error('thresholds must be finite and outlier threshold non-negative')
    if args.grid_statistics_only:
        side = round(args.grid_gs_count ** (1 / 3)) if args.grid_gs_count > 0 else 0
        if side < 2 or side ** 3 != args.grid_gs_count:
            p.error('--grid-gs-count must be a perfect cube of at least 8')
        if not math.isfinite(args.grid_remove_outlier_ndevs) or args.grid_remove_outlier_ndevs < 0:
            p.error('--grid-remove-outlier-ndevs must be finite and nonnegative')
        if args.skip_statistics:
            p.error('--grid-statistics-only cannot be combined with --skip-statistics')
        if args.grid_statistics_output is not None and len(args.resolutions) != 1:
            p.error('--grid-statistics-output requires one resolution')
    elif args.grid_statistics_output is not None:
        p.error('--grid-statistics-output requires --grid-statistics-only')
    if args.gs_dataset_root is None:
        args.gs_dataset_root = gs_dataset_root(args.strategy, args.max_splats)
    return args


def discover_scenes(image_root, gs_root, resolution):
    result = set()
    with tqdm(desc=f'{resolution}px discovering', unit='entries', dynamic_ncols=True) as progress:
        for root, kind in ((image_root, 'colmap'), (gs_root, 'gsplat')):
            progress.set_postfix_str(kind)
            base = root / 'shapenet' / str(resolution) / kind
            if base.is_dir():
                for category in base.iterdir():
                    if category.is_dir():
                        for model in category.iterdir():
                            if model.is_dir():
                                result.add(f'{category.name}/{model.name}')
                            progress.update(1)
    return sorted(result)


def scan_scenes(image_root, gs_root, resolution, train_steps=DEFAULT_TRAIN_STEPS):
    rows, invalid = [], Counter()
    scenes = discover_scenes(image_root, gs_root, resolution)
    for scene in tqdm(scenes, desc=f'{resolution}px checking', unit='scene', dynamic_ncols=True):
        image_dir = scene_root(image_root, resolution, 'colmap', scene)
        gs_dir = scene_root(gs_root, resolution, 'gsplat', scene)
        try:
            with os.scandir(image_dir / 'images') as entries:
                count = sum(1 for entry in entries if entry.name.endswith('.png'))
            if count != common.EXPECTED_IMAGE_COUNT:
                raise ValueError(f'Expected {common.EXPECTED_IMAGE_COUNT} PNG images, found {count}')
            checkpoint = gs_dir / 'ckpts' / checkpoint_name(train_steps)
            if not checkpoint.is_file(): raise FileNotFoundError(checkpoint)
            if not checkpoint.stat().st_size: raise ValueError('Empty checkpoint')
            metrics = common.load_render_metrics(gs_dir / 'stats' / metrics_name(train_steps))
            rows.append({'scene_id': scene, 'synset_id': scene.split('/')[0], 'image_count': count,
                         'num_gs': metrics['num_GS'], **{k: float(metrics[k]) for k in ('psnr', 'ssim', 'lpips', 'ellipse_time')}})
        except FileNotFoundError: invalid['missing_file'] += 1
        except OSError: invalid['filesystem_error'] += 1
        except ValueError: invalid['invalid_data'] += 1
    return rows, invalid


def split_scenes(scene_ids, ratios, seed):
    """Assign every scene once; stratify independently for each synset."""
    groups, assignments = {}, {}
    for scene in sorted(scene_ids): groups.setdefault(scene.split('/')[0], []).append(scene)
    for category, ids in sorted(groups.items()):
        category_seed = int.from_bytes(hashlib.sha256(f'{seed}:{category}'.encode()).digest(), 'big')
        random.Random(category_seed).shuffle(ids)
        n = len(ids)
        positive = [i for i, ratio in enumerate(ratios) if ratio > 0]
        if n < len(positive) and ratios[0] > 0:
            counts = [n, 0, 0]
        else:
            exact = [n * ratio for ratio in ratios]
            counts = [int(x) for x in exact]
            for i in sorted(range(3), key=lambda j: (-(exact[j] - counts[j]), j))[:n - sum(counts)]:
                counts[i] += 1
            if n >= len(positive):
                for i in positive:
                    if counts[i] == 0:
                        donor = max(positive, key=lambda j: counts[j])
                        counts[donor] -= 1
                        counts[i] += 1
        offset = 0
        for split, count in zip(SPLITS, counts):
            for scene in ids[offset:offset + count]: assignments[scene] = split
            offset += count
    return assignments


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def calculate_statistics(rows, root, resolution, max_count, outlier, train_steps=DEFAULT_TRAIN_STEPS):
    scenes, failures, reference, optional = {}, [], None, {}
    for row in tqdm(rows, desc=f'{resolution}px statistics', unit='scene', dynamic_ncols=True):
        scene = row['scene_id']
        checkpoint = scene_root(root, resolution, 'gsplat', scene) / 'ckpts' / checkpoint_name(train_steps)
        try:
            stats, shapes = common.compute_scene_statistics(checkpoint, max_count, outlier)
            required = {k: v for k, v in shapes.items() if k not in common.OPTIONAL_SPLAT_KEYS}
            if reference is None: reference = required
            elif reference != required: raise ValueError('Parameter channel shapes differ between scenes')
            for key in common.OPTIONAL_SPLAT_KEYS:
                if key in shapes:
                    if key in optional and optional[key] != shapes[key]: raise ValueError(f'Inconsistent {key} shape')
                    optional[key] = shapes[key]
            scenes[scene] = stats
        except (EOFError, OSError, pickle.UnpicklingError, RuntimeError, TypeError, ValueError) as exc:
            failures.append({'scene_id': scene, 'stage': 'statistics', 'error': str(exc)})
            tqdm.write(f'[ERROR] Statistics failed for {scene}: {exc}', file=sys.stderr)
    return scenes, common.aggregate_scene_statistics(scenes), failures


def calculate_grid_statistics(root, resolution, count, outlier):
    """Compute cube moments using the same targets as the training GPU cache."""
    # Avoid DataGenerator/utils.py shadowing the repository's utils package.
    script_dir = Path(__file__).resolve().parent
    sys.path[:] = [str(script_dir.parent)] + [entry for entry in sys.path if Path(entry).resolve() not in (script_dir, script_dir.parent)]
    import torch
    from dataset import gs_io
    from dataset.gs_processing import GaussianProcessor
    from utils.gaussian_cube import grid_target, morton_grid
    from utils.gs_normalization import STATISTIC_KEYS

    morton_grid(count)
    base = root / 'shapenet' / str(resolution)
    manifest = base / 'train_scenes.csv'
    scene_ids = gs_io.read_scene_names(manifest)
    if len(set(scene_ids)) != len(scene_ids):
        raise ValueError(f'Duplicate scene IDs in {manifest}')
    processor = GaussianProcessor(outlier, count)
    scenes, reference = {}, None
    for scene in tqdm(scene_ids, desc=f'{resolution}px grid statistics', unit='scene', dynamic_ncols=True):
        try:
            gaussians, checkpoint = gs_io.load_gsplat(base / 'gsplat' / scene)
            normalized, _ = processor.process_native(gaussians)
            target = grid_target(normalized, count)
            shapes = {key: tuple(value.shape[1:]) for key, value in target.items()}
            expected = {'means': (3,), 'scales': (3,), 'opacities': (1,), 'quats': (4,), 'features_dc': (3,)}
            if any(shapes[key] != shape for key, shape in expected.items()):
                raise ValueError(f'Invalid Gaussian attribute shapes: {shapes}')
            if len(shapes['features_rest']) != 2 or shapes['features_rest'][-1] != 3:
                raise ValueError('Higher-order SH channels must have shape [coefficients, 3]')
            if reference is not None and reference != shapes:
                raise ValueError('Parameter channel shapes differ between scenes')
            reference = shapes
            moments = {}
            for key, stored_key in STATISTIC_KEYS.items():
                value = target[key].double()
                if not torch.isfinite(value).all():
                    raise ValueError(f'Nonfinite grid target: {key}')
                variance, mean = torch.var_mean(value, dim=0, unbiased=False)
                moments[stored_key] = {'mean': mean.tolist(), 'variance': variance.tolist(), 'std': variance.sqrt().tolist()}
            scenes[scene] = {'checkpoint': str(Path(checkpoint).resolve()), 'selected_gaussian_count': len(normalized['means']),
                             'normalized': {'output': moments}}
        except (OSError, EOFError, pickle.UnpicklingError, RuntimeError, TypeError, ValueError, KeyError) as error:
            raise RuntimeError(f'Grid statistics failed for {scene}: {error}') from error

    # Include both within-scene variance and variation between scene means.
    output = {}
    for key in STATISTIC_KEYS.values():
        means = torch.tensor([scene['normalized']['output'][key]['mean'] for scene in scenes.values()], dtype=torch.float64)
        variances = torch.tensor([scene['normalized']['output'][key]['variance'] for scene in scenes.values()], dtype=torch.float64)
        mean = means.mean(dim=0)
        variance = (variances + (means - mean).square()).mean(dim=0)
        output[key] = {'mean': mean.tolist(), 'variance': variance.tolist(), 'std': variance.sqrt().tolist()}
    return {'generated_at': datetime.now(timezone.utc).isoformat(), 'status': 'complete',
            'config': {'dataset_split': 'train', 'gs_dataset_root': str(root.resolve()), 'resolution': resolution,
                       'train_scene_list': str(manifest.resolve()), 'checkpoint_selection': 'latest'},
            'grid_config': {'representation': 'morton_grid_activated_v1', 'count': count, 'scene_ids': scene_ids,
                            'outlier_ndevs': outlier, 'splat_dir': str((base / 'gsplat').resolve()),
                            'grid_bounds': [0, 1], 'padding': 'noise_to_gs'},
            'summary': {'training_scenes': len(scene_ids), 'statistics_scenes': len(scenes), 'failure_count': 0},
            'aggregate': {'normalized': {'weighting': 'equal_scene_mixture', 'scene_count': len(scenes), 'output': output}},
            'scenes': scenes}


def main(argv=None):
    args = parse_args(argv)
    if args.grid_statistics_only:
        for resolution in args.resolutions:
            path = args.grid_statistics_output or args.gs_dataset_root / 'shapenet' / str(resolution) / 'grid_statistics.json'
            temporary_path = None
            try:
                statistics = calculate_grid_statistics(args.gs_dataset_root, resolution, args.grid_gs_count,
                                                      args.grid_remove_outlier_ndevs)
                # Publish only complete JSON and preserve previous statistics on failure.
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as handle:
                    temporary_path = Path(handle.name)
                    json.dump(statistics, handle, indent=2, allow_nan=False)
                    handle.write('\n')
                temporary_path.replace(path)
                print(f'Wrote grid statistics for {statistics["summary"]["training_scenes"]} training scenes to {path}', flush=True)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
                print(f'[ERROR] {error}', file=sys.stderr)
                return 1
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)
        return 0
    rows_by_resolution, counts = {}, {}
    for resolution in args.resolutions:
        base = args.gs_dataset_root / 'shapenet' / str(resolution) / 'gsplat'
        image_base = args.image_dataset_root / 'shapenet' / str(resolution) / 'colmap'
        if not base.is_dir() or not image_base.is_dir():
            print(f'[ERROR] Image or gsplat directory does not exist for resolution {resolution}', file=sys.stderr)
            return 1
        rows, invalid = scan_scenes(args.image_dataset_root, args.gs_dataset_root, resolution, args.train_steps)
        passing = common.filter_scenes(rows, args.psnr_threshold)
        rows_by_resolution[resolution] = {row['scene_id']: row for row in passing}
        counts[str(resolution)] = {'discovered': len(rows) + sum(invalid.values()), 'valid_before_psnr': len(rows),
                                   'passing_psnr': len(passing), 'rejected_psnr': len(rows) - len(passing),
                                   'invalid': sum(invalid.values()), 'invalid_reasons': dict(sorted(invalid.items()))}
        print(f'[{resolution}px] Discovered {counts[str(resolution)]["discovered"]}; '
              f'valid {len(rows)}; PSNR passed {len(passing)}; invalid {sum(invalid.values())}', flush=True)
    common_ids = set.intersection(*(set(rows) for rows in rows_by_resolution.values()))
    assignments = split_scenes(common_ids, args.split_ratios, args.seed)
    split_counts = {split: sum(value == split for value in assignments.values()) for split in SPLITS}
    config = {'image_dataset_root': str(args.image_dataset_root), 'gs_dataset_root': str(args.gs_dataset_root),
              'strategy': args.strategy, 'max_splats': args.max_splats, 'train_steps': args.train_steps,
              'checkpoint_step': args.train_steps - 1, 'checkpoint_name': checkpoint_name(args.train_steps),
              'metrics_name': metrics_name(args.train_steps), 'psnr_threshold': args.psnr_threshold,
              'expected_image_count': common.EXPECTED_IMAGE_COUNT, 'resolutions': args.resolutions,
              'seed': args.seed, 'split_ratios': dict(zip(SPLITS, args.split_ratios)),
              'statistics_max_gs_num': args.statistics_max_gs_num,
              'statistics_remove_outlier_ndevs': args.statistics_remove_outlier_ndevs}
    report = {'generated_at': datetime.now(timezone.utc).isoformat(), 'config': config,
              'resolutions': counts, 'passing_all_resolutions': len(common_ids), 'split_counts': split_counts}
    failures = []
    for resolution in args.resolutions:
        root = args.gs_dataset_root / 'shapenet' / str(resolution)
        rows = rows_by_resolution[resolution]
        for split in SPLITS:
            selected = [rows[scene] for scene in sorted(common_ids) if assignments[scene] == split]
            write_csv(selected, root / f'{split}_scenes.csv')
        if not args.skip_statistics:
            train_rows = [rows[scene] for scene in sorted(common_ids) if assignments[scene] == 'train']
            scenes, aggregate, errors = calculate_statistics(train_rows, args.gs_dataset_root, resolution,
                args.statistics_max_gs_num, args.statistics_remove_outlier_ndevs, args.train_steps)
            failures.extend(errors)
            stats = {'generated_at': report['generated_at'], 'config': dict(config, resolution=resolution, dataset_split='train'),
                     'status': 'complete' if not errors else 'partial',
                     'summary': {'training_scenes': len(train_rows), 'statistics_scenes': len(scenes), 'failure_count': len(errors)},
                     'aggregate': aggregate, 'scenes': scenes, 'failures': errors}
            common.write_json(stats, root / 'gs_statistics.json')
        else:
            common.write_json({'generated_at': report['generated_at'],
                               'config': dict(config, resolution=resolution, dataset_split='train'),
                               'status': 'skipped'}, root / 'gs_statistics.json')
    report['statistics_failures'] = len(failures)
    report['statistics_status'] = 'skipped' if args.skip_statistics else ('partial' if failures else 'complete')
    common.write_json(report, args.gs_dataset_root / 'shapenet' / 'gen_data.json')
    print(f'Passing all resolutions: {len(common_ids)}; splits: {split_counts}', flush=True)
    print(f'Wrote counts to {args.gs_dataset_root / "shapenet" / "gen_data.json"}', flush=True)
    return int(bool(failures))


if __name__ == '__main__':
    sys.exit(main())
