import argparse
import csv
import importlib
import itertools
import json
import os
import time
import traceback
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from mmcv import Config, DictAction
from mmcv.parallel import DataContainer, MMDataParallel, scatter
from mmcv.runner import load_checkpoint, wrap_fp16_model

import mmdet
from mmdet.datasets import replace_ImageToTensor
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model

if mmdet.__version__ > '2.23.0':
    from mmdet.utils import setup_multi_processes
else:
    from mmdet3d.utils import setup_multi_processes

try:
    from mmdet.utils import compat_cfg
except ImportError:
    from mmdet3d.utils import compat_cfg


def parse_args():
    parser = argparse.ArgumentParser(
        description='Profile FUTR3D prompt configs with real checkpoints and test data')
    parser.add_argument(
        '--config',
        nargs='*',
        default=None,
        help='One or more config paths. If omitted, scan config-dir/pattern.')
    parser.add_argument(
        '--checkpoint',
        nargs='*',
        default=None,
        help='One or more checkpoint paths, paired with --config.')
    parser.add_argument(
        '--name',
        nargs='*',
        default=None,
        help='One or more custom run names, paired with --config.')
    parser.add_argument(
        '--config-dir',
        default='plugin/futr3d/configs/prompt_cam_lidar_radar',
        help='Directory containing config files to profile when --config is omitted')
    parser.add_argument(
        '--pattern',
        default='*.py',
        help='Glob pattern used under config-dir when --config is omitted')
    parser.add_argument(
        '--device',
        default='cuda:0' if torch.cuda.is_available() else 'cpu',
        help='Profiling device, e.g. cuda:0 or cpu')
    parser.add_argument(
        '--samples',
        type=int,
        default=50,
        help='Measured inference iterations on real test data')
    parser.add_argument(
        '--warmup',
        type=int,
        default=10,
        help='Warmup iterations on real test data')
    parser.add_argument(
        '--batch-size',
        type=int,
        default=1,
        help='Dummy batch size for parameter/FLOPs profiling')
    parser.add_argument(
        '--num-cams',
        type=int,
        default=1,
        help='Dummy camera count for FLOPs profiling')
    parser.add_argument(
        '--img-height', type=int, default=928, help='Dummy image height for FLOPs')
    parser.add_argument(
        '--img-width', type=int, default=1600, help='Dummy image width for FLOPs')
    parser.add_argument(
        '--num-points',
        type=int,
        default=40000,
        help='Dummy LiDAR points per sample for FLOPs')
    parser.add_argument(
        '--num-radar-points',
        type=int,
        default=800,
        help='Dummy radar points per sample for FLOPs')
    parser.add_argument(
        '--prompt-length',
        type=int,
        default=77,
        help='Dummy token length for FLOPs')
    parser.add_argument(
        '--clip-dir',
        default='',
        help='Optional override for cfg.model.text_backbone.hf_model_id')
    parser.add_argument(
        '--data-root',
        default='data/vod/lidar/',
        help='Default LiDAR/prompt dataset root')
    parser.add_argument(
        '--radar-data-root',
        default='data/vod/radar_5frames/',
        help='Default radar dataset root')
    parser.add_argument(
        '--train-ann-file',
        default='data/vod/lidar/kitti-prompt_infos_train.pkl',
        help='Default train annotation file')
    parser.add_argument(
        '--val-ann-file',
        default='data/vod/lidar/kitti-prompt_infos_val.pkl',
        help='Default val annotation file')
    parser.add_argument(
        '--test-ann-file',
        default='data/vod/lidar/kitti-prompt_infos_test.pkl',
        help='Default test annotation file used for profiling')
    parser.add_argument(
        '--train-split',
        default='training',
        help='Default train split directory name')
    parser.add_argument(
        '--val-split',
        default='training',
        help='Default val split directory name')
    parser.add_argument(
        '--test-split',
        default='testing',
        help='Default test split directory name used for profiling')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='Override config settings')
    parser.add_argument(
        '--out',
        default='',
        help='Optional output path (.json or .csv)')
    parser.add_argument(
        '--seed', type=int, default=0, help='Random seed')
    parser.add_argument(
        '--fuse-conv-bn',
        action='store_true',
        help='Fuse conv and bn before real-data benchmarking')
    return parser.parse_args()


def import_plugin(cfg: Config, config_path: str):
    if not getattr(cfg, 'plugin', False):
        return

    if hasattr(cfg, 'plugin_dir'):
        module_dir = os.path.dirname(cfg.plugin_dir)
    elif isinstance(cfg.plugin, str):
        module_dir = cfg.plugin
    else:
        module_dir = os.path.dirname(config_path)

    module_path = module_dir.replace('/', '.').strip('.')
    if module_path:
        importlib.import_module(module_path)


def collect_config_paths(config_dir: str, pattern: str) -> List[Path]:
    root = Path(config_dir)
    return sorted(
        p for p in root.glob(pattern)
        if p.is_file() and p.name != '__init__.py')


def resolve_jobs(args: argparse.Namespace) -> List[Tuple[Path, Optional[str], str]]:
    if args.config:
        configs = [Path(p) for p in args.config]
    else:
        configs = collect_config_paths(args.config_dir, args.pattern)

    if not configs:
        raise FileNotFoundError('No configs found to profile.')

    checkpoints = args.checkpoint or []
    if checkpoints and len(checkpoints) != len(configs):
        raise ValueError(
            'The number of --checkpoint entries must match --config entries.')
    names = args.name or []
    if names and len(names) != len(configs):
        raise ValueError('The number of --name entries must match --config entries.')

    jobs = []
    for idx, config_path in enumerate(configs):
        checkpoint = checkpoints[idx] if checkpoints else None
        name = names[idx] if names else config_path.stem
        jobs.append((config_path, checkpoint, name))
    return jobs


def maybe_override_clip_dir(cfg: Config, clip_dir: str):
    if not clip_dir:
        return
    text_backbone = cfg.get('model', {}).get('text_backbone', None)
    if text_backbone is not None:
        text_backbone['hf_model_id'] = clip_dir


def _ensure_trailing_sep(path: str) -> str:
    if not path:
        return path
    return path if path.endswith(os.sep) else path + os.sep


def _override_dataset_cfg(dataset_cfg: Any, data_root: str,
                          radar_data_root: str, ann_file: str,
                          split: str):
    if not isinstance(dataset_cfg, dict):
        return

    if dataset_cfg.get('type') == 'RepeatDataset' and 'dataset' in dataset_cfg:
        _override_dataset_cfg(dataset_cfg['dataset'], data_root,
                              radar_data_root, ann_file, split)
        return

    if 'data_root' in dataset_cfg:
        dataset_cfg['data_root'] = data_root
    if 'data_root_radar' in dataset_cfg:
        dataset_cfg['data_root_radar'] = radar_data_root
    if 'ann_file' in dataset_cfg:
        dataset_cfg['ann_file'] = ann_file
    if 'split' in dataset_cfg:
        dataset_cfg['split'] = split


def override_vod_dataset_defaults(cfg: Config, args: argparse.Namespace):
    data_root = _ensure_trailing_sep(args.data_root)
    radar_data_root = _ensure_trailing_sep(args.radar_data_root)

    if 'data_root' in cfg:
        cfg.data_root = data_root
    if 'data_root_radar' in cfg:
        cfg.data_root_radar = radar_data_root

    data_cfg = cfg.get('data', None)
    if data_cfg is None:
        return

    split_defaults = {
        'train': (args.train_ann_file, args.train_split),
        'val': (args.val_ann_file, args.val_split),
        'test': (args.test_ann_file, args.test_split),
    }
    for key, (ann_file, split) in split_defaults.items():
        if key in data_cfg:
            _override_dataset_cfg(data_cfg[key], data_root, radar_data_root,
                                  ann_file, split)


def count_parameters(model: torch.nn.Module) -> Dict[str, Any]:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters()
                           if p.requires_grad)
    param_size_mb = sum(p.numel() * p.element_size()
                        for p in model.parameters()) / (1024**2)
    return dict(
        params=total_params,
        params_m=total_params / 1e6,
        trainable_params=trainable_params,
        trainable_params_m=trainable_params / 1e6,
        param_size_mb=param_size_mb)


def _parse_flops_string(value: str) -> int:
    number, unit = value.strip().split()[:2]
    scale = {
        'flops': 1,
        'kflops': 1e3,
        'mflops': 1e6,
        'gflops': 1e9,
        'tflops': 1e12,
    }
    return int(float(number) * scale[unit.lower()])


def _get_flops_with_mmcv(model: torch.nn.Module,
                         batch: Dict[str, Any]) -> Dict[str, Any]:
    from mmcv.cnn import get_model_complexity_info

    class RealBatchForwardWrapper(torch.nn.Module):

        def __init__(self, wrapped_model: torch.nn.Module,
                     wrapped_batch: Dict[str, Any]):
            super().__init__()
            self.wrapped_model = wrapped_model
            self.wrapped_batch = wrapped_batch

        def forward(self, unused_input):
            return self.wrapped_model.dummy_forward(**self.wrapped_batch)

    wrapper = RealBatchForwardWrapper(model, batch)

    try:
        flops, _ = get_model_complexity_info(
            wrapper,
            (1, ),
            as_strings=False,
            print_per_layer_stat=False)
    except TypeError:
        flops, _ = get_model_complexity_info(
            wrapper,
            (1, ),
            print_per_layer_stat=False)
        if isinstance(flops, str):
            flops = _parse_flops_string(flops)

    total_flops = int(flops)
    return dict(
        flops=total_flops,
        flops_g=total_flops / 1e9,
        flop_method='mmcv_get_model_complexity_info',
        flop_error='')


def maybe_get_flops(model: torch.nn.Module, batch: Dict[str, Any],
                    device: torch.device) -> Dict[str, Any]:
    try:
        return _get_flops_with_mmcv(model, batch)
    except Exception as exc:
        return dict(
            flops=None,
            flops_g=None,
            flop_method='mmcv_get_model_complexity_info',
            flop_error=traceback.format_exc())


def prepare_test_cfg(cfg: Config) -> Config:
    cfg = compat_cfg(cfg)
    setup_multi_processes(cfg)

    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    test_cfg = cfg.data.test
    if isinstance(test_cfg, dict):
        test_cfg.test_mode = True
        if cfg.data.test_dataloader.get('samples_per_gpu', 1) > 1:
            test_cfg.pipeline = replace_ImageToTensor(test_cfg.pipeline)
    elif isinstance(test_cfg, list):
        for ds_cfg in test_cfg:
            ds_cfg.test_mode = True
        if cfg.data.test_dataloader.get('samples_per_gpu', 1) > 1:
            for ds_cfg in test_cfg:
                ds_cfg.pipeline = replace_ImageToTensor(ds_cfg.pipeline)

    return cfg


def build_model_and_checkpoint(cfg: Config, checkpoint: str,
                               device: torch.device,
                               fuse_conv_bn: bool) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    cfg.model.pretrained = None
    cfg.model.train_cfg = None

    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)

    checkpoint_meta: Dict[str, Any] = {}
    if checkpoint:
        checkpoint_meta = load_checkpoint(model, checkpoint, map_location='cpu')
    else:
        warnings.warn('No checkpoint provided and cfg.load_from is empty; speed is measured on random weights.')

    if fuse_conv_bn:
        from tools.misc.fuse_conv_bn import fuse_module
        model = fuse_module(model)

    model.to(device)
    model.eval()
    return model, checkpoint_meta


def build_real_dataloader(cfg: Config):
    test_loader_cfg = {
        'samples_per_gpu': 1,
        'workers_per_gpu': 2,
        'dist': False,
        'shuffle': False,
        **cfg.data.get('test_dataloader', {})
    }
    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(dataset, **test_loader_cfg)
    return dataset, data_loader


def _unwrap_data_container(value: Any) -> Any:
    if isinstance(value, DataContainer):
        return value.data[0]
    if isinstance(value, list):
        return [_unwrap_data_container(v) for v in value]
    if isinstance(value, tuple):
        return [_unwrap_data_container(v) for v in value]
    if isinstance(value, dict):
        return {k: _unwrap_data_container(v) for k, v in value.items()}
    return value


def scatter_real_batch(data: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    if device.type == 'cuda':
        dev_index = device.index if device.index is not None else 0
        return scatter(data, [dev_index])[0]
    return {k: _unwrap_data_container(v) for k, v in data.items()}


def build_real_flops_batch(data_loader: Iterable[Dict[str, Any]],
                           device: torch.device) -> Dict[str, Any]:
    data = next(iter(data_loader))
    data = scatter_real_batch(data, device)
    img_metas = data.get('img_metas')
    if (isinstance(img_metas, list) and len(img_metas) == 1
            and isinstance(img_metas[0], list)):
        img_metas = img_metas[0]
    return dict(
        img_metas=img_metas,
        img=data.get('img'),
        points=data.get('points'),
        radar=data.get('radar', data.get('radar_points')),
        prompt=data.get('prompt'))


def synchronize_if_needed(device: torch.device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def measure_real_latency(model: torch.nn.Module,
                         data_loader: Iterable[Dict[str, Any]],
                         samples: int,
                         warmup: int,
                         device: torch.device) -> Dict[str, Any]:
    if samples <= 0:
        return dict(latency_ms=None, latency_std_ms=None, fps=None)

    if device.type != 'cuda':
        raise RuntimeError('Real-data speed benchmark currently expects a CUDA device.')

    wrapped_model = MMDataParallel(model, device_ids=[device.index or 0])
    latencies_ms = []
    iterator = itertools.cycle(data_loader)

    with torch.inference_mode():
        for idx in range(warmup + samples):
            data = next(iterator)
            synchronize_if_needed(device)
            start = time.perf_counter()
            wrapped_model(return_loss=False, rescale=True, **data)
            synchronize_if_needed(device)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            if idx >= warmup:
                latencies_ms.append(elapsed_ms)

    mean_latency_ms = float(np.mean(latencies_ms))
    std_latency_ms = float(np.std(latencies_ms))
    fps = 1000.0 / mean_latency_ms if mean_latency_ms > 0 else 0.0
    return dict(
        latency_ms=mean_latency_ms,
        latency_std_ms=std_latency_ms,
        fps=fps)


def resolve_checkpoint(cfg: Config, checkpoint_arg: Optional[str]) -> str:
    if checkpoint_arg:
        return checkpoint_arg
    load_from = cfg.get('load_from', None)
    if load_from:
        return load_from
    return ''


def profile_single_config(config_path: Path, checkpoint_arg: Optional[str],
                          name: str,
                          args: argparse.Namespace,
                          device: torch.device) -> Dict[str, Any]:
    cfg = Config.fromfile(str(config_path))
    override_vod_dataset_defaults(cfg, args)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    maybe_override_clip_dir(cfg, args.clip_dir)
    import_plugin(cfg, str(config_path))
    cfg = prepare_test_cfg(cfg)

    checkpoint = resolve_checkpoint(cfg, checkpoint_arg)
    model, checkpoint_meta = build_model_and_checkpoint(
        cfg, checkpoint, device, args.fuse_conv_bn)

    result: Dict[str, Any] = {
        'name': name,
        'config': str(config_path),
        'checkpoint': checkpoint,
        'status': 'ok',
        'device': str(device),
        'modalities': {
            'camera': bool(cfg.model.get('use_camera', False)),
            'lidar': bool(cfg.model.get('use_lidar', False)),
            'radar': bool(cfg.model.get('use_radar', False)),
            'text': bool(cfg.model.get('use_text', False)),
        },
        'checkpoint_has_meta': bool(checkpoint_meta),
    }
    result.update(count_parameters(model))

    dataset, data_loader = build_real_dataloader(cfg)
    result['test_dataset_len'] = len(dataset)
    real_flops_batch = build_real_flops_batch(data_loader, device)
    result.update(maybe_get_flops(model, real_flops_batch, device))
    result['flop_input'] = 'real_test_batch'
    result.update(measure_real_latency(model, data_loader, args.samples,
                                       args.warmup, device))
    return result


def dump_results(results: List[Dict[str, Any]], out_path: str):
    if not out_path:
        return

    suffix = Path(out_path).suffix.lower()
    if suffix == '.json':
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        return

    if suffix == '.csv':
        fieldnames = [
            'name', 'config', 'checkpoint', 'status', 'device', 'params', 'params_m',
            'trainable_params', 'trainable_params_m', 'param_size_mb',
            'flops', 'flops_g', 'latency_ms', 'latency_std_ms', 'fps',
            'test_dataset_len', 'flop_method', 'flop_input', 'flop_error',
            'error'
        ]
        write_header = not Path(out_path).exists() or Path(out_path).stat().st_size == 0
        with open(out_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            for item in results:
                row = {k: item.get(k, '') for k in fieldnames}
                writer.writerow(row)
        return

    raise ValueError(f'Unsupported output suffix for {out_path}')


def print_results(results: List[Dict[str, Any]]):
    header = (
        f'{"config":52} '
        f'{"params(M)":>10} '
        f'{"FLOPs(G)":>10} '
        f'{"lat(ms)":>10} '
        f'{"FPS":>10} '
        f'{"status":>8}')
    print(header)
    print('-' * len(header))
    for item in results:
        print(
            f'{Path(item["config"]).name:52} '
            f'{item.get("params_m", float("nan")):10.3f} '
            f'{(item.get("flops_g") if item.get("flops_g") is not None else float("nan")):10.3f} '
            f'{(item.get("latency_ms") if item.get("latency_ms") is not None else float("nan")):10.3f} '
            f'{(item.get("fps") if item.get("fps") is not None else float("nan")):10.3f} '
            f'{item.get("status", "unknown"):>8}')
        if item.get('checkpoint'):
            print(f'  checkpoint: {item["checkpoint"]}')
        if item.get('status') != 'ok':
            print(f'  error: {item.get("error", "")}')
        elif item.get('flop_error'):
            print(f'  flop_error: {item["flop_error"]}')


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device)
    jobs = resolve_jobs(args)
    results = []

    for config_path, checkpoint, name in jobs:
        print(f'[Profiling] config={config_path} checkpoint={checkpoint or "<cfg.load_from>"}')
        try:
            result = profile_single_config(config_path, checkpoint, name, args, device)
        except Exception as exc:
            result = dict(
                name=name,
                config=str(config_path),
                checkpoint=checkpoint or '',
                status='error',
                device=str(device),
                error=str(exc))
        results.append(result)

    print_results(results)
    dump_results(results, args.out)


if __name__ == '__main__':
    main()
