#!/usr/bin/env python3
"""用官方 VOD 测评脚本确定 two_phase 最优 checkpoint（多 GPU 并行）。

流程（与 view-of-delft-dataset/4_evaluation.ipynb 一致）：
  1. tools/test.py <config> <ckpt> --format-only --eval-options submission_prefix=<prefix> --gpu-id N
     → 生成 <prefix>pts_bbox/*.txt
  2. vod.evaluation.Evaluation(test_annotation_file='data/vod/lidar/training/label_2')
       .evaluate(result_path='<prefix>pts_bbox', current_class=[0,1,2])
     → 得到 Car/Pedestrian/Cyclist 的 entire_area 与 roi 3D AP

用法：
    python eval_two_phase_ckpts.py \
        --epochs 5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80 \
        --gpus 0,1,2,3
"""

import argparse
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, 'view-of-delft-dataset')
from vod.evaluation import Evaluation  # noqa: E402

CONFIG = 'plugin/futr3d/configs/prompt_cam_lidar_radar/two_phase_clip_lidar_radar_cam.py'
CKPT_DIR = 'work_dirs/two_phase_clip_lidar_radar_cam_fixed'
GT_DIR = 'data/vod/lidar/training/label_2'

print_lock = threading.Lock()


def log(msg, logf):
    with print_lock:
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()


def run_epoch(ep, gpu, logf):
    """在指定 GPU 上跑一个 epoch 的 test.py + 官方测评，返回结果行。"""
    ckpt = f'{CKPT_DIR}/epoch_{ep}.pth'
    prefix = f'work_dirs/two_phase_eval/ep{ep}'
    if not os.path.exists(ckpt):
        log(f'[gpu{gpu}] [skip] epoch {ep}: 缺 {ckpt}', logf)
        return None

    t0 = time.time()
    cmd = [sys.executable, 'tools/test.py', CONFIG, ckpt, '--format-only',
           '--eval-options', f'submission_prefix={prefix}',
           '--gpu-id', str(gpu)]
    log(f'[gpu{gpu}] epoch {ep}: 开始 test.py', logf)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        log(f'[gpu{gpu}] [FAIL] epoch {ep}: test.py 返回 {r.returncode}', logf)
        log(r.stderr[-2000:], logf)
        return {'epoch': ep, 'gpu': gpu, 'status': 'FAIL'}

    pred_dir = f'{prefix}pts_bbox'
    n_txt = len([f for f in os.listdir(pred_dir) if f.endswith('.txt')]) \
        if os.path.isdir(pred_dir) else 0

    try:
        evaluation = Evaluation(test_annotation_file=GT_DIR)
        res = evaluation.evaluate(result_path=pred_dir, current_class=[0, 1, 2])
        entire = (res['entire_area']['Car_3d_all'] +
                  res['entire_area']['Pedestrian_3d_all'] +
                  res['entire_area']['Cyclist_3d_all']) / 3
        roi = (res['roi']['Car_3d_all'] +
               res['roi']['Pedestrian_3d_all'] +
               res['roi']['Cyclist_3d_all']) / 3
        log(f'[gpu{gpu}] epoch {ep}: txt={n_txt}  entire_mAP={entire:.3f}  roi_mAP={roi:.3f}'
            f'  (耗时 {time.time() - t0:.0f}s)', logf)
        return {'epoch': ep, 'gpu': gpu, 'status': 'OK',
                'entire': entire, 'roi': roi, 'n_txt': n_txt}
    except Exception as e:  # noqa: BLE001
        log(f'[gpu{gpu}] [ERR] epoch {ep}: 测评异常 {e}', logf)
        return {'epoch': ep, 'gpu': gpu, 'status': 'ERR'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', default='5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80')
    parser.add_argument('--gpus', default='0,1,2,3')
    parser.add_argument('--log', default='work_dirs/two_phase_official_eval.log')
    args = parser.parse_args()
    epochs = [int(x) for x in args.epochs.split(',') if x.strip()]
    gpus = [int(x) for x in args.gpus.split(',') if x.strip()]

    logf = open(args.log, 'a')
    log(f'===== two_phase_clip_lidar_radar_cam_fixed 官方测评(并行) '
        f'{time.strftime("%Y-%m-%d %H:%M:%S")} =====', logf)
    log(f'epochs({len(epochs)})={epochs}  gpus({len(gpus)})={gpus}', logf)

    # round-robin 分配 epoch 到各 GPU
    jobs = []  # (epoch, gpu)
    for idx, ep in enumerate(epochs):
        gpu = gpus[idx % len(gpus)]
        jobs.append((ep, gpu))

    results = []
    with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
        futures = {ex.submit(run_epoch, ep, gpu, logf): (ep, gpu) for ep, gpu in jobs}
        for fut in as_completed(futures):
            r = fut.result()
            if r is not None:
                results.append(r)

    # 汇总排序
    ok = sorted([r for r in results if r['status'] == 'OK'], key=lambda x: x['epoch'])
    log('\n===== 汇总（按 epoch 排序）=====', logf)
    best = None
    for r in ok:
        log(f"  epoch {r['epoch']:3d} (gpu{r['gpu']}): entire_mAP={r['entire']:.3f}"
            f"  roi_mAP={r['roi']:.3f}  txt={r['n_txt']}", logf)
        if best is None or r['entire'] > best['entire']:
            best = r
    fails = [r for r in results if r['status'] != 'OK']
    if fails:
        log(f'\n失败/异常: {[(r["epoch"], r["status"]) for r in fails]}', logf)
    if best:
        log(f'\n>>> 最优 checkpoint: epoch_{best["epoch"]} (entire_mAP={best["entire"]:.3f},'
            f' roi_mAP={best["roi"]:.3f})', logf)
    log('===== 结束 =====', logf)
    logf.close()


if __name__ == '__main__':
    main()
