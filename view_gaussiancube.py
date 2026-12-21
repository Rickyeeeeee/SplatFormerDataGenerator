#!/usr/bin/env python3
"""Interactively inspect a GaussianCube and its interpolation with noise."""
import argparse
import math
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def load_volume(path):
    return torch.load(path, map_location='cpu', weights_only=True).float()


def validate(volume, mean, std):
    if volume.ndim != 4 or len(set(volume.shape[:3])) != 1 or volume.shape[0] < 2:
        raise ValueError('volume must have shape (k, k, k, channels)')
    if mean.shape != volume.shape or std.shape != volume.shape:
        raise ValueError('volume and statistics must have identical shapes')
    if volume.shape[-1] < 14:
        raise ValueError('invalid GaussianCube channel count')
    degree = math.isqrt((volume.shape[-1] - 11) // 3) - 1
    if degree < 0 or 11 + 3 * (degree + 1) ** 2 != volume.shape[-1]:
        raise ValueError('invalid GaussianCube channel count')
    if not all(torch.isfinite(x).all() for x in (volume, mean, std)) or (std < 0).any():
        raise ValueError('volume and statistics must be finite, with nonnegative std')
    return degree


def decode(volume, bound, degree):
    k = volume.shape[0]
    axis = torch.linspace(-bound, bound, k, device=volume.device, dtype=volume.dtype)
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), dim=-1)
    values = volume.reshape(-1, volume.shape[-1])
    sh_extra = 3 * ((degree + 1) ** 2 - 1)
    means = values[:, :3] + grid.reshape(-1, 3)
    dc = values[:, 3:6].reshape(-1, 1, 3)
    rest = values[:, 6:6 + sh_extra].reshape(values.shape[0], 3, sh_extra // 3).transpose(1, 2)
    opacity = values[:, 6 + sh_extra].clamp(0, 1)
    scales = values[:, 7 + sh_extra:10 + sh_extra].clamp(0, 1)
    quats = F.normalize(values[:, 10 + sh_extra:14 + sh_extra], dim=-1)
    return means, quats, scales, opacity, torch.cat((dc, rest), dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--volume', type=Path, required=True)
    parser.add_argument('--mean', type=Path, required=True)
    parser.add_argument('--std', type=Path, required=True)
    parser.add_argument('--bound', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--port', type=int, default=8080)
    args = parser.parse_args()
    if not math.isfinite(args.bound) or args.bound <= 0 or not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error('bound must be positive and temperature nonnegative; both must be finite')

    import viser
    from gsplat.rendering import rasterization
    from gsplat_viewer import GsplatViewer

    volume, mean, std = (load_volume(p) for p in (args.volume, args.mean, args.std))
    degree = validate(volume, mean, std)
    device = torch.device(args.device)
    volume, mean, std = (x.to(device) for x in (volume, mean, std))
    generator = torch.Generator(device=device).manual_seed(args.seed)
    noise = torch.randn(volume.shape, generator=generator, device=device) * args.temperature * std + mean
    listed_folder = args.volume.expanduser().resolve().parent
    files = sorted(p.name for p in listed_folder.glob('*.pt') if p.is_file())
    server = viser.ViserServer(port=args.port, verbose=False)
    with server.gui.add_folder('GaussianCube'):
        folder = server.gui.add_text('Volume folder', initial_value=str(listed_folder))
        refresh = server.gui.add_button('Refresh files')
        selection = server.gui.add_dropdown('Volume file', ('Select a file', *files), initial_value=args.volume.name)
        load_status = server.gui.add_text('Load status', initial_value='Ready', disabled=True)
        mode = server.gui.add_dropdown('Display', ('Point cloud', 'gsplat'), initial_value='gsplat')
        blend = server.gui.add_slider('Noise to cube', min=0.0, max=1.0, step=0.01, initial_value=1.0)
        resample = server.gui.add_button('Resample noise')

    @torch.no_grad()
    def render(camera, state):
        width, height = ((state.render_width, state.render_height) if state.preview_render else (state.viewer_width, state.viewer_height))
        means, quats, scales, opacities, sh = decode(torch.lerp(noise, volume, blend.value), args.bound, degree)
        if mode.value == 'Point cloud':
            colors = (0.5 + 0.28209479177387814 * sh[:, 0]).clamp(0, 1)
            scales = torch.full_like(scales, args.bound / volume.shape[0] * 0.08)
            opacities = torch.ones_like(opacities)
            sh_degree = None
        else:
            colors = sh
            sh_degree = min(degree, state.max_sh_degree)
        view = torch.from_numpy(camera.c2w).float().to(device).inverse()[None]
        intrinsics = torch.from_numpy(camera.get_K((width, height))).float().to(device)[None]
        image, _, info = rasterization(means, quats, scales, opacities, colors, view, intrinsics, width, height,
                                      sh_degree=sh_degree, near_plane=state.near_plane, far_plane=state.far_plane,
                                      backgrounds=torch.tensor([state.backgrounds], device=device) / 255.0,
                                      rasterize_mode=state.rasterize_mode, camera_model=state.camera_model, packed=False)
        state.total_gs_count = len(means)
        state.rendered_gs_count = (info['radii'] > 0).all(-1).sum().item()
        return image[0, ..., :3].clamp(0, 1).cpu().numpy()

    viewer = GsplatViewer(server=server, render_fn=render, output_dir=Path('.'), mode='rendering')

    @blend.on_update
    @mode.on_update
    def update(event):
        viewer.rerender(event)

    @refresh.on_click
    def refresh_files(event):
        nonlocal listed_folder
        try:
            directory = Path(folder.value).expanduser().resolve()
            if not directory.is_dir():
                raise ValueError('Folder does not exist')
            names = sorted(p.name for p in directory.glob('*.pt') if p.is_file())
        except (OSError, ValueError) as exc:
            load_status.value = f'Refresh failed: {exc}'
            return
        listed_folder = directory
        selection.options = ('Select a file', *names)
        selection.value = 'Select a file'
        load_status.value = f'{len(names)} .pt files found'

    @selection.on_update
    def load_scene(event):
        nonlocal volume, degree
        if selection.value == 'Select a file':
            return
        path = listed_folder / selection.value
        try:
            candidate = load_volume(path)
            candidate_degree = validate(candidate, mean, std)
            candidate = candidate.to(device)
        except (OSError, ValueError, RuntimeError, TypeError, AttributeError, EOFError, pickle.UnpicklingError) as exc:
            load_status.value = f'Load failed: {exc}'
            return
        volume, degree = candidate, candidate_degree
        load_status.value = f'Loaded: {path}'
        viewer.rerender(event)

    @resample.on_click
    def resample_noise(event):
        nonlocal noise
        noise = torch.randn(volume.shape, generator=generator, device=device) * args.temperature * std + mean
        viewer.rerender(event)

    print('Viewer running; press Ctrl+C to exit.')
    while True:
        time.sleep(1)


if __name__ == '__main__':
    main()
