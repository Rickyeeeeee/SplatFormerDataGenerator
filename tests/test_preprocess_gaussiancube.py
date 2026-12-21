import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

spec = importlib.util.spec_from_file_location('cube', str(Path(__file__).resolve().parent.parent / 'preprocess_gaussiancube.py'))
cube = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cube)


def checkpoint(path, positions, color=0):
    n = len(positions)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'splats': {'means': torch.tensor(positions, dtype=torch.float32), 'sh0': torch.full((n, 1, 3), float(color)),
                           'shN': torch.empty(n, 0, 3), 'scales': torch.zeros(n, 3),
                           'quats': torch.tensor([[1., 0., 0., 0.]]).repeat(n, 1), 'opacities': torch.zeros(n)}}, path)


class CubeTests(unittest.TestCase):
    def test_supported_grid_sizes(self):
        for k in (16, 32):
            args = cube.parse_args(['--output-root', '/tmp/cubes', '--grid-size', str(k)])
            self.assertEqual(args.grid_size, k)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'c.pt'
                checkpoint(path, [[0, 0, 0]])
                segment = k ** 3 // 4
                with mock.patch.object(cube.ot, 'dist', return_value=np.zeros((1, 1))), \
                     mock.patch.object(cube, 'lapjv', return_value=(np.arange(segment), np.arange(segment), 0)):
                    _, volume, active, _, _ = cube.structuralize(cube.load_splats(path), k, .45)
                self.assertEqual(tuple(volume.shape), (k, k, k, 14))
                self.assertEqual(tuple(active.shape), (k, k, k, 14))
        with self.assertRaises(SystemExit):
            cube.parse_args(['--output-root', '/tmp/cubes', '--grid-size', '15'])

    def test_conversion_padding_and_grid_reconstruction(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'checkpoint.pt'
            checkpoint(path, [[-.3, -.2, -.1], [.1, .2, .3]])
            raw, volume, active, xyz, colors = cube.structuralize(cube.load_splats(path), 2, .45)
            self.assertEqual(tuple(volume.shape), (2, 2, 2, 14))
            self.assertEqual(len(xyz), 8)
            self.assertEqual(int((active[..., 6] < 1e-5).sum()), 6)
            self.assertTrue(torch.allclose(active[..., 7:10].max(), torch.tensor(1., dtype=active.dtype)))
            axis = np.linspace(-.45, .45, 2)
            grid = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), axis=-1).reshape(-1, 3)
            recovered = raw['xyz'].numpy() + grid
            self.assertTrue(np.allclose(np.sort(recovered, axis=0), np.sort(xyz, axis=0)))
            self.assertTrue(np.all((colors >= 0) & (colors <= 1)))

    def test_oversized_and_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'c.pt'
            checkpoint(path, [[0, 0, 0]] * 9)
            with self.assertRaises(ValueError):
                cube.structuralize(cube.load_splats(path), 2, .45)
            (root / 'volume_act' / 'c').mkdir(parents=True)
            torch.save(torch.zeros(2, 2, 2, 14), root / 'volume_act/c/a.pt')
            torch.save(torch.full((2, 2, 2, 14), 2.), root / 'volume_act/c/b.pt')
            cube.save_statistics(root, ['c/a', 'c/b'])
            self.assertTrue(torch.equal(torch.load(root / 'mean_volume_act.pt'), torch.ones(2, 2, 2, 14, dtype=torch.float64)))
            self.assertTrue(torch.equal(torch.load(root / 'std_volume_act.pt'), torch.ones(2, 2, 2, 14, dtype=torch.float64)))

    def test_end_to_end_filter_and_train_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); images = root / 'images'; gs = root / 'gs'; out = root / 'out'
            for name, psnr, color in [('a', 30, 1), ('b', 30, 3), ('bad', 1, 9)]:
                scene = '03001627/' + name
                image_dir = images / 'shapenet/128/colmap' / scene / 'images'
                image_dir.mkdir(parents=True)
                for index in range(128):
                    (image_dir / f'{index}.png').touch()
                base = gs / 'shapenet/128/gsplat' / scene
                checkpoint(base / 'ckpts/ckpt_14999_rank0.pt', [[0, 0, 0]], color)
                (base / 'stats').mkdir(parents=True)
                (base / 'stats/val_step14999.json').write_text(json.dumps({'num_GS': 1, 'psnr': psnr, 'ssim': 1, 'lpips': 0, 'ellipse_time': 1}))
            args = ['--image-dataset-root', str(images), '--gs-dataset-root', str(gs), '--output-root', str(out),
                    '--grid-size', '2', '--split-ratios', '0.5', '0.5', '0']
            self.assertEqual(cube.main(args), 0)
            base = out / 'shapenet/128'
            train = (base / 'train.txt').read_text().strip()
            val = (base / 'val.txt').read_text().strip()
            self.assertNotEqual(train, val)
            self.assertTrue((base / 'raw' / (train + '.pt')).exists())
            self.assertTrue((base / 'volume' / (val + '.pt')).exists())
            self.assertTrue((base / 'point_cloud' / (val + '.ply')).exists())
            self.assertTrue(torch.equal(torch.load(base / 'mean_volume_act.pt'), torch.load(base / 'volume_act' / (train + '.pt')).double()))
            self.assertEqual(torch.count_nonzero(torch.load(base / 'std_volume_act.pt')).item(), 0)
            self.assertFalse((base / 'volume_act/03001627/bad.pt').exists())

    def test_failed_training_scene_does_not_publish_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(cube, 'discover_scenes', return_value={'category/bad'}), \
                 mock.patch.object(cube, 'process_scene', side_effect=ValueError('broken')):
                code = cube.main(['--output-root', str(root), '--grid-size', '2', '--split-ratios', '1', '0', '0'])
            self.assertEqual(code, 1)
            self.assertFalse((root / 'shapenet/128/mean_volume_act.pt').exists())
            self.assertFalse((root / 'shapenet/128/std_volume_act.pt').exists())


if __name__ == '__main__':
    unittest.main()
