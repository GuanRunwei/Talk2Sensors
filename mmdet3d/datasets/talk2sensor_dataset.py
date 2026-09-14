from copy import deepcopy
from mmcv.parallel import DataContainer as DC
from .builder import DATASETS
from .kitti_dataset import KittiDataset


@DATASETS.register_module()
class Talk2SensorDataset(KittiDataset):

    # def prepare_data(self, index):
    #     """Prepare data and append prompt info if available."""
    #     example = super().prepare_data(index)
    #     if example is None:
    #         return None
    #
    #     info = self.data_infos[index]
    #     prompt_info = info.get('prompt', None)
    #     if prompt_info is None:
    #         prompt_info = dict(text_prompt='')
    #     example['prompt'] = DC(prompt_info, cpu_only=True)
    #     return example

    def prepare_data(self, index):
        """Prepare data and append prompt info ahead of the pipeline."""
        ori_input_dict = self.get_data_info(index)
        input_dict = deepcopy(ori_input_dict)
        input_dict['box_type_3d'] = self.box_type_3d
        input_dict['box_mode_3d'] = self.box_mode_3d

        prompt_info = ori_input_dict.get('prompt', None)
        if prompt_info is None:
            prompt_info = dict(text_prompt='')
        input_dict['prompt'] = prompt_info

        if not self.test_mode and self.filter_empty_gt:
            if len(input_dict['ann_info']['gt_labels_3d']) == 0:
                return None

        example = self.pipeline(input_dict)
        if example is None:
            return None

        if not self.test_mode and self.filter_empty_gt:
            if example is None or len(
                    example['data_samples'].gt_instances_3d.labels_3d) == 0:
                return None

        if self.show_ins_var:
            if 'ann_info' in ori_input_dict:
                self._show_ins_var(
                    ori_input_dict['ann_info']['gt_labels_3d'],
                    example['data_samples'].gt_instances_3d.labels_3d)

        example['prompt'] = DC(prompt_info, cpu_only=True)
        return example


@DATASETS.register_module()
class Mono3DVGDataset(Talk2SensorDataset):
    """Mono3DVG Dataset — 与 Talk2SensorDataset 相同，仅点云文件使用 KITTI 6位编号."""

    CLASSES = ('car', 'pedestrian', 'cyclist')

    def _get_pts_filename(self, idx):
        import os.path as osp
        pts_filename = osp.join(self.root_split, self.pts_prefix,
                                f'{int(idx):06d}.bin')
        return pts_filename