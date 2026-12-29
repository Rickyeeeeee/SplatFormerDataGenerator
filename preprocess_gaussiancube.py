#!/usr/bin/env python3
"""Build GaussianCube volumes and training statistics from ShapeNet checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys

import numpy as np
import ot
import torch
import torch.nn.functional as F
from lapjv import lapjv
from tqdm import tqdm

SPLITS = ('train', 'val', 'test')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image-dataset-root', type=Path, default=Path('/project/ricky/shapenet-sr-data'))
    p.add_argument('--gs-dataset-root', type=Path)
    p.add_argument('--output-root', type=Path, required=True)
    p.add_argument('--strategy', choices=('mcmc', 'default'), default='mcmc')
    p.add_argument('--max-splats', type=int, default=4096)
    p.add_argument('--resolutions', type=int, nargs='+', default=[128])
    p.add_argument('--train-steps', type=int, default=15000)
    p.add_argument('--psnr-threshold', type=float, default=20.0)
    p.add_argument('--split-ratios', type=float, nargs=3, default=[0.99, 0.0, 0.01])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--grid-size', type=int, default=16)
    p.add_argument('--bound', type=float, default=0.45)
    p.add_argument('--num-workers', type=int, default=1)
    args = p.parse_args(argv)
    if args.grid_size < 2 or args.grid_size % 2:
        p.error('--grid-size must be an even integer of at least 2')
    if args.max_splats < 4 or args.train_steps < 1 or args.num_workers < 1:
        p.error('--max-splats must be at least 4; --train-steps and --num-workers must be positive')
    if min(args.resolutions) < 1 or len(set(args.resolutions)) != len(args.resolutions):
        p.error('--resolutions must be distinct positive integers')
    if not math.isfinite(args.bound) or args.bound <= 0 or not math.isfinite(args.psnr_threshold):
        p.error('--bound must be positive and finite; --psnr-threshold must be finite')
    if any(not math.isfinite(x) or x < 0 for x in args.split_ratios) or not math.isclose(sum(args.split_ratios), 1.0, abs_tol=1e-8):
        p.error('--split-ratios must be non-negative and sum to 1')
    if args.gs_dataset_root is None:
        args.gs_dataset_root = Path(f'/project/ricky/shapenet-sr-data-{args.strategy}-{args.max_splats}')
    return args


def discover_scenes(image_root, gs_root, resolution, steps, threshold):
    image_base = image_root / 'shapenet' / str(resolution) / 'colmap'
    gs_base = gs_root / 'shapenet' / str(resolution) / 'gsplat'
    if not image_base.is_dir() or not gs_base.is_dir():
        raise FileNotFoundError(f'Missing image or gsplat directory for {resolution}px')
    
    # Collect scene IDs from both dataset roots.
    ids = set()
    for base in (image_base, gs_base):
        for category in base.iterdir():
            if category.is_dir():
                ids.update(f'{category.name}/{scene.name}' for scene in category.iterdir() if scene.is_dir())
    
    # Validate scene inputs and filter by rendering quality.
    passing, invalid = set(), Counter()
    for scene in tqdm(sorted(ids), desc=f'{resolution}px checking'):
        try:
            # Check number of images
            image_dir = image_base / scene / 'images'
            with os.scandir(image_dir) as entries:
                count = sum(entry.name.endswith('.png') for entry in entries)
            if count != 128:
                raise ValueError(f'expected 128 PNGs, found {count}')

            # Check splat checkpoint exists
            checkpoint = gs_base / scene / 'ckpts' / f'ckpt_{steps - 1}_rank0.pt'
            if not checkpoint.is_file() or not checkpoint.stat().st_size:
                raise FileNotFoundError(f'missing or empty checkpoint: {checkpoint}')

            # Load metrics and PSNR check
            metrics_path = gs_base / scene / 'stats' / f'val_step{steps - 1:04d}.json'
            with metrics_path.open() as handle:
                metrics = json.load(handle)
            for key in ('num_GS', 'psnr', 'ssim', 'lpips', 'ellipse_time'):
                if not math.isfinite(float(metrics[key])):
                    raise ValueError(f'nonfinite metric: {key}')
            if float(metrics['psnr']) >= threshold:
                passing.add(scene)
            else:
                invalid['psnr'] += 1
        
        except (OSError, ValueError, TypeError, KeyError) as exc:
            invalid['invalid'] += 1
            print(f'[SKIP] {resolution}/{scene}: {exc}', file=sys.stderr)

    print(f'{resolution}px: {len(passing)} passing, {dict(invalid)}')
    return passing


def split_scenes(scene_ids, ratios, seed):
    groups, assignments = {}, {}
    for scene in sorted(scene_ids):
        groups.setdefault(scene.split('/')[0], []).append(scene)
    
    # Assign deterministic splits independently for each category.
    for category, ids in sorted(groups.items()):
        category_seed = int.from_bytes(hashlib.sha256(f'{seed}:{category}'.encode()).digest(), 'big')
        random.Random(category_seed).shuffle(ids)
        positive = [i for i, ratio in enumerate(ratios) if ratio > 0]
        if len(ids) < len(positive) and ratios[0] > 0:
            counts = [len(ids), 0, 0]
        else:
            exact = [len(ids) * ratio for ratio in ratios]
            counts = [int(x) for x in exact]
            for i in sorted(range(3), key=lambda j: (-(exact[j] - counts[j]), j))[:len(ids) - sum(counts)]:
                counts[i] += 1
            if len(ids) >= len(positive):
                for i in positive:
                    if counts[i] == 0:
                        donor = max(positive, key=lambda j: counts[j])
                        counts[donor] -= 1
                        counts[i] += 1
        offset = 0
        for split, count in zip(SPLITS, counts):
            assignments.update((scene, split) for scene in ids[offset:offset + count])
            offset += count
    return assignments


def load_splats(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    splats = checkpoint['splats']
    means = splats['means'].float()
    n = len(means)
    if n == 0 or means.shape != (n, 3):
        raise ValueError('means must have shape (N, 3), with N > 0')
    sh0 = splats['sh0'].float()
    shn = splats.get('shN', torch.empty(n, 0, 3)).float()
    opacity = splats['opacities'].float().reshape(n, -1)
    scale, quat = splats['scales'].float(), splats['quats'].float()
    if sh0.shape != (n, 1, 3) or shn.ndim != 3 or shn.shape[0] != n or shn.shape[2] != 3:
        raise ValueError('invalid spherical harmonic shapes')
    degree = math.isqrt(shn.shape[1] + 1) - 1
    if (degree + 1) ** 2 != shn.shape[1] + 1 or opacity.shape != (n, 1) or scale.shape != (n, 3) or quat.shape != (n, 4):
        raise ValueError('invalid Gaussian attribute shapes')
    
    # GaussianCube stores higher SH coefficients in channel-major order.
    attrs = {'xyz': means, 'features_dc': sh0[:, 0], 'features_rest': shn.transpose(1, 2).reshape(n, -1),
             'opacity': opacity, 'scaling': scale, 'rotation': quat}
    if any(not torch.isfinite(value).all() for value in attrs.values()):
        raise ValueError('nonfinite Gaussian attributes')
    return attrs


def structuralize(attrs, k, bound):
    n, target = len(attrs['xyz']), k ** 3
    if n > target:
        raise ValueError(f'{n} splats exceed grid capacity {target}')
    
    # Pad unused grid slots with nearly invisible Gaussians.
    missing = target - n
    if missing:
        padding = {'xyz': torch.full((missing, 3), bound), 'features_dc': torch.zeros(missing, 3),
                   'features_rest': torch.zeros(missing, attrs['features_rest'].shape[1]),
                   'opacity': torch.full((missing, 1), math.log(1e-6 / (1 - 1e-6))),
                   'scaling': torch.full((missing, 3), math.log(1e-6)),
                   'rotation': F.normalize(torch.ones(missing, 4), dim=1)}
        attrs = {key: torch.cat((value, padding[key])) for key, value in attrs.items()}
    
    # Sort splats and build the reference grid.
    xyz = attrs['xyz'].numpy()
    order = np.lexsort((xyz[:, 2], xyz[:, 1], xyz[:, 0]))
    xyz = xyz[order]
    axis = np.linspace(-bound, bound, k)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), axis=-1).reshape(-1, 3)
    
    # Match four corresponding segments using squared distances.
    grid_to_splat, splat_to_grid = [], []
    segment = target // 4
    for start in range(0, target, segment):
        cost = np.rint(ot.dist(xyz[start:start + segment], grid[start:start + segment], metric='sqeuclidean') * 1000).astype(int)
        x, y, _ = lapjv(cost)
        grid_to_splat.append(y + start)
        splat_to_grid.append(x + start)
    grid_to_splat = np.concatenate(grid_to_splat)
    splat_to_grid = np.concatenate(splat_to_grid)
    
    # Store matched attributes and positions relative to grid points.
    indices = order[grid_to_splat]
    raw = {key: value[indices] for key, value in attrs.items()}
    raw['xyz'] = torch.from_numpy(xyz[grid_to_splat] - grid)
    volume = torch.cat([raw[key] for key in ('xyz', 'features_dc', 'features_rest', 'opacity', 'scaling', 'rotation')], dim=1).reshape(k, k, k, -1)
    
    # Activate opacity, scale, and rotation for diffusion training.
    activated = volume.clone()
    sh_dim = raw['features_rest'].shape[1]
    activated[..., 6 + sh_dim:7 + sh_dim] = activated[..., 6 + sh_dim:7 + sh_dim].sigmoid()
    activated[..., 7 + sh_dim:10 + sh_dim] = activated[..., 7 + sh_dim:10 + sh_dim].exp()
    activated[..., 10 + sh_dim:] = F.normalize(activated[..., 10 + sh_dim:], dim=-1)
    colors = (grid[splat_to_grid] + bound) / (2 * bound)
    return raw, volume, activated, xyz, colors


def write_visualization(path, xyz, colors):
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = np.rint(np.clip(colors, 0, 1) * 255).astype(np.uint8)
    with path.open('w') as handle:
        handle.write('ply\nformat ascii 1.0\nelement vertex %d\n' % len(xyz))
        handle.write('property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        np.savetxt(handle, np.column_stack((xyz, rgb)), fmt=['%.9g'] * 3 + ['%d'] * 3)


def process_scene(gs_root, output, resolution, scene, steps, k, bound):
    source = gs_root / 'shapenet' / str(resolution) / 'gsplat' / scene / 'ckpts' / f'ckpt_{steps - 1}_rank0.pt'
    raw, volume, activated, xyz, colors = structuralize(load_splats(source), k, bound)
    for name, value in (('raw', raw), ('volume', volume), ('volume_act', activated)):
        path = output / name / (scene + '.pt')
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(value, path)
    write_visualization(output / 'point_cloud' / (scene + '.ply'), xyz, colors)


def save_statistics(output, training_scenes):
    if not training_scenes:
        raise ValueError('training split is empty; cannot calculate statistics')
    
    # Accumulate per-grid population statistics over training scenes.
    mean, m2 = None, None
    for count, scene in enumerate(training_scenes, 1):
        value = torch.load(output / 'volume_act' / (scene + '.pt'), map_location='cpu', weights_only=True).double()
        if mean is None:
            mean = torch.zeros_like(value)
            m2 = torch.zeros_like(value)
        if value.shape != mean.shape or not torch.isfinite(value).all():
            raise ValueError(f'invalid volume shape or values for {scene}')
        delta = value - mean
        mean += delta / count
        m2 += delta * (value - mean)
    std = (m2 / len(training_scenes)).clamp_min(0).sqrt()
    torch.save(mean, output / 'mean_volume_act.pt')
    torch.save(std, output / 'std_volume_act.pt')
    print(f'{output}: {len(training_scenes)} training scenes; {int((std == 0).sum())} zero standard deviations')


def main(argv=None):
    args = parse_args(argv)
    
    # Keep scenes that pass validation at every requested resolution.
    passing = [discover_scenes(args.image_dataset_root, args.gs_dataset_root, r, args.train_steps, args.psnr_threshold) for r in args.resolutions]
    scene_ids = set.intersection(*passing)
    if not scene_ids:
        raise ValueError('No scenes pass validation at every resolution')
    assignments = split_scenes(scene_ids, args.split_ratios, args.seed)
    train = sorted(scene for scene, split in assignments.items() if split == 'train')
    if not train:
        raise ValueError('training split is empty; cannot calculate statistics')
    failures = []

    # Loop over resolutions
    for resolution in args.resolutions:
        output = args.output_root / 'shapenet' / str(resolution)
        output.mkdir(parents=True, exist_ok=True)
        for name in ('mean_volume_act.pt', 'std_volume_act.pt'):
            (output / name).unlink(missing_ok=True)
        for split in SPLITS:
            ids = sorted(scene for scene, assigned in assignments.items() if assigned == split)
            (output / f'{split}.txt').write_text(''.join(scene + '\n' for scene in ids))
        
        # Structuralize each scene and collect failures.
        errors = []
        with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
            futures = {executor.submit(process_scene, args.gs_dataset_root, output, resolution, scene, args.train_steps, args.grid_size, args.bound): scene for scene in sorted(scene_ids)}
            for future in tqdm(as_completed(futures), total=len(futures), desc=f'{resolution}px structuralizing'):
                scene = futures[future]
                try:
                    future.result()
                except Exception as exc:
                    errors.append(scene)
                    failures.append((resolution, scene, str(exc)))
                    print(f'[ERROR] {resolution}/{scene}: {exc}', file=sys.stderr)
        
        # Write statistics only when every training scene succeeds.
        if not any(scene in errors for scene in train):
            try:
                save_statistics(output, train)
            except (OSError, RuntimeError, ValueError) as exc:
                failures.append((resolution, 'statistics', str(exc)))
                print(f'[ERROR] {resolution}/statistics: {exc}', file=sys.stderr)
        else:
            print(f'[ERROR] {resolution}: training scene failed; statistics not written', file=sys.stderr)
    return int(bool(failures))


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError) as exc:
        print(f'[ERROR] {exc}', file=sys.stderr)
        sys.exit(1)
