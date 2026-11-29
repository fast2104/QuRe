"""Pool reference image patches using the relative caption before the PFM."""
import torch
from torch import nn
from torch.nn import functional as F


class CaptionPatchPool(nn.Module):
    def __init__(self, image_width, text_width, attention_dim, scale):
        super().__init__()
        self.patch_key = nn.Linear(image_width, attention_dim, bias=False)
        self.caption_query = nn.Linear(text_width, attention_dim, bias=False)
        self.scale = scale

    def forward(self, visual, caption_mean):
        # The frozen ViT supplies [CLS, patch_1, ..., patch_P]. Keep CLS's
        # original 1/(P+1) contribution and learn only the relative patch weights.
        cls, patches = visual[:, 0], visual[:, 1:]
        keys = F.normalize(self.patch_key(patches).float(), dim=-1)
        query = F.normalize(self.caption_query(caption_mean).float(), dim=-1)
        weights = ((keys * query[:, None]).sum(-1) * self.scale).softmax(-1)
        pooled = (weights.unsqueeze(-1) * patches).sum(dim=1)
        return (cls + patches.shape[1] * pooled) / visual.shape[1]
