# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp
import warnings

from mmcv.runner import EvalHook, DistEvalHook
from mmcv.utils import has_method
from torch.nn.modules.batchnorm import _BatchNorm

from kitti_metric_v2 import KittiMetricv2


class CustomEvalHook(EvalHook):
    """Custom evaluation hook that uses KittiMetricv2 for evaluation.

    Args:
        dataloader (DataLoader): A PyTorch dataloader.
        start (int, optional): Evaluation starting epoch. It enables evaluation
            before the training starts if ``start`` <= the resuming epoch.
            If None, whether to evaluate is merely decided by ``interval``.
            Default: None.
        interval (int): Evaluation interval (by epochs). Default: 1.
        **eval_kwargs: Evaluation arguments passed to ``dataset.evaluate``.
    """

    def __init__(self, dataloader, start=None, interval=1, **eval_kwargs):
        super().__init__(dataloader, start=start, interval=interval)
        self.eval_kwargs = eval_kwargs
        self.save_best = eval_kwargs.get('save_best', None)
        self.rule = eval_kwargs.get('rule', None)
        self.metric_name = eval_kwargs.get('metric_name', 'bbox')
        self.ann_file = eval_kwargs.get('ann_file', None)
        self.dataset_name = eval_kwargs.get('dataset_name', 'VoD')
        self.pcd_limit_range = eval_kwargs.get('pcd_limit_range', [0, -40, -3, 70.4, 40, 0.0])

    def evaluate(self, runner, results):
        """Evaluate the model performance.

        Args:
            runner (:obj:`mmcv.Runner`): The runner.
            results (list): Output results.
        """
        # Create KittiMetricv2 evaluator
        evaluator = KittiMetricv2(
            ann_file=self.ann_file,
            dataset_name=self.dataset_name,
            metric=self.metric_name,
            pcd_limit_range=self.pcd_limit_range
        )
        
        # Set dataset meta info
        evaluator.dataset_meta = getattr(self.dataloader.dataset, 'dataset_meta', {})
        
        # Compute metrics
        eval_results = evaluator.compute_metrics(results)
        
        return eval_results


class CustomDistEvalHook(DistEvalHook):
    """Distributed custom evaluation hook."""

    def __init__(self, dataloader, start=None, interval=1, **eval_kwargs):
        super().__init__(dataloader, start=start, interval=interval)
        self.eval_kwargs = eval_kwargs
        self.save_best = eval_kwargs.get('save_best', None)
        self.rule = eval_kwargs.get('rule', None)
        self.metric_name = eval_kwargs.get('metric_name', 'bbox')
        self.ann_file = eval_kwargs.get('ann_file', None)
        self.dataset_name = eval_kwargs.get('dataset_name', 'VoD')
        self.pcd_limit_range = eval_kwargs.get('pcd_limit_range', [0, -40, -3, 70.4, 40, 0.0])

    def evaluate(self, runner, results):
        """Evaluate the model performance.

        Args:
            runner (:obj:`mmcv.Runner`): The runner.
            results (list): Output results.
        """
        # Create KittiMetricv2 evaluator
        evaluator = KittiMetricv2(
            ann_file=self.ann_file,
            dataset_name=self.dataset_name,
            metric=self.metric_name,
            pcd_limit_range=self.pcd_limit_range
        )
        
        # Set dataset meta info
        evaluator.dataset_meta = getattr(self.dataloader.dataset, 'dataset_meta', {})
        
        # Compute metrics
        eval_results = evaluator.compute_metrics(results)
        
        return eval_results