#!/usr/bin/env python3
"""对 gate1(adaptive 融合)各模型的 checkpoint 跑官方 VOD 评估,用于与 two_phase 对比。

任务以 (名称, config, checkpoint) 三元组给出,多 GPU 并行。

用法:
    python eval_gate1_models.py --gpus 0,1,2,3
"""
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, 'view-of-delft-dataset')
from vod.evaluation import Evaluation  # noqa: E402

GT_DIR = 'data/vod/lidar/training/label_2'
OUT_ROOT = 'work_dirs/gate1_eval'
print_lock = threading.Lock()

# (名称, config, checkpoint)
TASKS = [
    ('gate1_lidar_cam_ep30',
     'plugin/futr3d/configs/prompt_cam_lidar_radar/clip-gate1-prompt_lidar_cam.py',
     'work_dirs/clip-gate1-prompt_lidar_cam/epoch_30.pth'),
    ('gate1_lidar_ep30',
     'plugin/futr3d/configs/prompt_cam_lidar_radar/clip-gate1-prompt_lidar.py',
     'work_dirs/clip-gate1-prompt_lidar/epoch_30.pth'),
    ('gate1_radar_cam_ep5',
     'plugin/futr3d/configs/prompt_cam_lidar_radar/clip-gate1-prompt_radar_cam.py',
     'work_dirs/clip-gate1-prompt_radar_cam/epoch_5.pth'),
]


def log(msg):
    with print_lock:
        print(msg, flush=True)


def run_task(task, gpu):
    name, cfg, ckpt = task
    if not os.path.exists(ckpt):
        log(f'[gpu{gpu}] [skip] {name}: 缺 {ckpt}')
        return None
    prefix = f'{OUT_ROOT}/{name}'
    t0 = time.time()
    cmd = [sys.executable, 'tools/test.py', cfg, ckpt, '--format-only',
           '--eval-options', f'submission_prefix={prefix}', '--gpu-id', str(gpu)]
    log(f'[gpu{gpu}] {name}: 开始 test.py')
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        log(f'[gpu{gpu}] [FAIL] {name}: test.py 返回 {r.returncode}')
        log(r.stderr[-1500:])
        return {'name': name, 'status': 'FAIL'}
    pred_dir = f'{prefix}pts_bbox'
    try:
        evaluation = Evaluation(test_annotation_file=GT_DIR)
        res = evaluation.evaluate(result_path=pred_dir, current_class=[0, 1, 2])
        entire = (res['entire_area']['Car_3d_all'] + res['entire_area']['Pedestrian_3d_all'] +
                  res['entire_area']['Cyclist_3d_all']) / 3
        roi = (res['roi']['Car_3d_all'] + res['roi']['Pedestrian_3d_all'] +
               res['roi']['Cyclist_3d_all']) / 3
        log(f'[gpu{gpu}] {name}: entire_mAP={entire:.3f}  roi_mAP={roi:.3f}  (耗时 {time.time()-t0:.0f}s)')
        return {'name': name, 'status': 'OK', 'entire': entire, 'roi': roi}
    except Exception as e:  # noqa: BLE001
        log(f'[gpu{gpu}] {name}: 评估异常 {e}')
        return {'name': name, 'status': 'ERR'}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,1,2,3')
    args = parser.parse_args()
    gpus = [int(x) for x in args.gpus.split(',')]

    log(f'===== gate1(adaptive) 官方评估 并行 {time.strftime("%Y-%m-%d %H:%M:%S")} =====')
    results = []
    with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
        futures = {ex.submit(run_task, t, gpus[i % len(gpus)]): t[0] for i, t in enumerate(TASKS)}
        for fut in as_completed(futures):
            r = fut.result()
            if r:
                results.append(r)
    log('\n===== 汇总 =====')
    for r in sorted(results, key=lambda x: x['name']):
        if r['status'] == 'OK':
            log(f"  {r['name']}: entire={r['entire']:.3f}  roi={r['roi']:.3f}")
        else:
            log(f"  {r['name']}: {r['status']}")
    log('===== 结束 =====')


if __name__ == '__main__':
    main()
