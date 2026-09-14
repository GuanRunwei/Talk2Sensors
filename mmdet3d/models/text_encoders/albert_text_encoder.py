"""ALBERT text encoder adapted from Talk2Radar for prompt features."""
import torch
import torch.nn as nn
from transformers import AlbertModel

from mmdet3d.models.builder import BACKBONES


@BACKBONES.register_module()
class AlbertTextEncoder(nn.Module):
    def __init__(self,
                 pretrained_path,
                 freeze=True):
        super().__init__()
        self.pretrained_path = pretrained_path
        self.text_encoder = AlbertModel.from_pretrained(pretrained_path)
        if freeze:
            for param in self.text_encoder.parameters():
                param.requires_grad_(False)
    
    def forward(self, prompt_tokens, **kwargs):
        device = prompt_tokens['input_ids'].device
        inputs = {
            'input_ids': prompt_tokens['input_ids'].to(device),
            'attention_mask': prompt_tokens['attention_mask'].to(device)
        }
        if 'token_type_ids' in prompt_tokens:
            inputs['token_type_ids'] = prompt_tokens['token_type_ids'].to(device)
        outputs = self.text_encoder(**inputs)
        #token 级特征
        text_features = outputs.last_hidden_state
        #句子级语义向量
        cls_feature = outputs.pooler_output
        #padding 位置掩码
        pad_mask = inputs['attention_mask'].eq(0)
        return text_features, cls_feature, pad_mask

