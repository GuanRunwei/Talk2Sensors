"""CLIP text encoder wrapper using Hugging Face Transformers backend.

Keeps the same return interface as AlbertTextEncoder:
    - token_features: (B, L, C_text)
    - cls_feature: (B, C_text)
    - pad_mask: (B, L) boolean mask where True indicates padding positions
"""

from typing import Tuple, Dict
import os

import torch
import torch.nn as nn
from transformers import CLIPTextModel, CLIPModel, CLIPConfig

from mmdet3d.models.builder import BACKBONES


@BACKBONES.register_module()
class CLIPTextEncoder(nn.Module):
    """Transformers-based CLIP text backbone with ALBERT-compatible outputs."""

    def __init__(self,
                 hf_model_id: str = 'openai/clip-vit-base-patch32',
                 freeze: bool = True,
                 **kwargs):
        super().__init__()
        self.hf_model_id = hf_model_id
        # 1) Try direct CLIPTextModel load (local path or hub id)
        try:
            self.text_model = CLIPTextModel.from_pretrained(hf_model_id, local_files_only=True)
        except Exception as e_text:
            # 2) If a local directory is provided, try manual load like Albert: read state dict and filter text weights
            if os.path.isdir(hf_model_id):
                cfg = CLIPConfig.from_pretrained(hf_model_id, local_files_only=True)
                text_cfg = getattr(cfg, 'text_config', None)
                if text_cfg is None:
                    raise ImportError(
                        f'No text_config found in CLIP config at {hf_model_id}.')
                self.text_model = CLIPTextModel(text_cfg)
                # Load weights from local files
                weights_path = os.path.join(hf_model_id, 'pytorch_model.bin')
                state = None
                if os.path.isfile(weights_path):
                    state = torch.load(weights_path, map_location='cpu')
                else:
                    st_path = os.path.join(hf_model_id, 'model.safetensors')
                    if os.path.isfile(st_path):
                        try:
                            from safetensors.torch import load_file as load_sf
                            state = load_sf(st_path)
                        except Exception as e_sf:
                            raise ImportError(
                                f'Found safetensors at {st_path} but failed to load: {e_sf}')
                if state is None:
                    raise ImportError(
                        f'No weights file found under {hf_model_id} (expected pytorch_model.bin or model.safetensors).')
                # Keep only text_model.* keys
                prefix = 'text_model.'
                filtered = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
                if not filtered:
                    raise ImportError(
                        'Weights found, but no keys with prefix "text_model.". Ensure this is a CLIP checkpoint.')
                missing, unexpected = self.text_model.load_state_dict(filtered, strict=False)
                # Proceed even if some projection heads are missing; we only need the encoder
            else:
                # 3) Fallback: load full CLIP model (hub id) and take text tower
                try:
                    full_model = CLIPModel.from_pretrained(hf_model_id, local_files_only=True)
                    self.text_model = full_model.text_model
                except Exception as e_full:
                    raise ImportError(
                        'Failed to load CLIP text encoder. Tried CLIPTextModel, manual local load, and CLIPModel.\n'
                        f'Path/ID: {hf_model_id}\n'
                        f'CLIPTextModel error: {e_text}\n'
                        f'CLIPModel error: {e_full}')
        if freeze:
            for p in self.text_model.parameters():
                p.requires_grad_(False)
        # Hidden size (embedding dim)
        self.text_width = int(getattr(self.text_model.config, 'hidden_size', 512))

    def forward(self, prompt_tokens: Dict[str, torch.Tensor], **kwargs
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward CLIP text encoding.

        Args:
            prompt_tokens: dict with keys
                - input_ids: (B, L) LongTensor of token IDs
                - attention_mask: (B, L) LongTensor/BoolTensor
        Returns:
            token_features: (B, L, C_text)
            cls_feature: (B, C_text)
            pad_mask: (B, L) boolean mask (True means padding)
        """
        assert 'input_ids' in prompt_tokens, 'CLIPTextEncoder requires input_ids in prompt_tokens'
        assert 'attention_mask' in prompt_tokens, 'CLIPTextEncoder requires attention_mask in prompt_tokens'
        input_ids = prompt_tokens['input_ids']
        attention_mask = prompt_tokens['attention_mask']
        device = next(self.text_model.parameters()).device if any(
            True for _ in self.text_model.parameters()) else input_ids.device
        inputs = {
            'input_ids': input_ids.to(device),
            'attention_mask': attention_mask.to(device)
        }
        outputs = self.text_model(**inputs)
        token_features = outputs.last_hidden_state  # (B, L, C)
        # Some CLIPTextModel configs expose pooled_output; else pool first token
        cls_feature = getattr(outputs, 'pooler_output', None)
        if cls_feature is None:
            cls_feature = token_features[:, 0]  # use first token as pooled
        pad_mask = inputs['attention_mask'].eq(0)
        return token_features, cls_feature, pad_mask
