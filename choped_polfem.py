import torch
import torch.nn as nn
import torch.nn.functional as F

from models.sfpuel_utils.model import ImageEncoder, PolarEncoder
import models.sdm_utils.model as sdm

# from lerobot.policies import PI05Config, PI05Policy
from lerobot.policies.pi05 import (  # noqa: E402
    PI05Config,
    PI05Policy,
    make_pi05_pre_post_processors,  # noqa: E402
)

class PolFEM(nn.Module):

    def __init__(self, img_ch=4, stokes_ch=6, canonical_resolution=256):
        super().__init__()
        self.polfe = ImageEncoder(img_ch)
        self.polar_encoder = PolarEncoder(stokes_ch, self.polfe.out_channels[0])
        self.polfe_fusion = sdm.ImageFeatureFusion(self.polfe.out_channels)
        self.canonical_resolution = canonical_resolution

    def train(self, mode=True):
        return super().train(False)   # always frozen, ignore requests to switch to train mode

    @torch.no_grad()
    def forward(self, image_batch, stokes6, n_img_array):
        # image_batch: (B*4, 4, H, W); stokes6: (B, 6, H, W); n_img_array: (B,)
        res = self.canonical_resolution
        image_batch = F.interpolate(image_batch, size=(res, res), mode='bilinear', align_corners=True)
        stokes6 = F.interpolate(stokes6, size=(res, res), mode='bilinear', align_corners=True)

        control = self.polar_encoder(stokes6)          # (B, 96, res/4, res/4) roughly
        polfe_feats = self.polfe([image_batch, control])   # tuple of 4 stage tensors
        return self.polfe_fusion(polfe_feats, n_img_array)  # (B, 256, res/4, res/4)


class PolarizationTokenizer(nn.Module):
    def __init__(self, in_channels=256, embed_dim=1152, patch=4, grid=16):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch, stride=patch)
        self.norm = nn.LayerNorm(embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, grid * grid, embed_dim))
        self.modality_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.modality_embed, std=0.02)

    def forward(self, polfem_features):          # (B, 256, 64, 64)
        x = self.proj(polfem_features)            # (B, 1152, 16, 16)
        x = x.flatten(2).transpose(1, 2)           # (B, 256, 1152)
        x = self.norm(x)
        return x + self.pos_embed + self.modality_embed


def build_polfem_inputs(pol000, pol045, pol090, pol135, mask, eps=1e-8):
    """
    pol000..pol135: (B, 3, H, W) tensors, RGB, values in [0,1]
                     (i.e. after: img.float()/255.0, and after normalize_augment-style
                     per-scene max-normalization within the mask -- see note below)
    mask: (B, 1, H, W), values in {0,1}
    Returns:
        image_batch: (B*4, 4, H, W)   # 4 angle images, each with mask appended -> img_ch=4
        stokes6:     (B, 6, H, W)     # [S0, S1, S2, sin(2ψ), cos(2ψ), DoLP]
        n_img_array: (B,) int tensor, all values = 4
    """
    B = pol000.shape[0]
    polar = torch.stack([pol000, pol045, pol090, pol135], dim=1)   # (B,4,3,H,W)

    s0 = polar.mean(dim=1)                       # (B,3,H,W)
    s1 = (polar[:, 0] - polar[:, 2]) / 2.        # (B,3,H,W)  -- I0 - I90
    s2 = (polar[:, 1] - polar[:, 3]) / 2.        # (B,3,H,W)  -- I45 - I135

    stokes = torch.stack([s0, s1, s2], dim=1).mean(dim=2)   # (B,3,H,W), color-averaged
    aolp = 0.5 * torch.atan2(stokes[:, 2:3], stokes[:, 1:2] + eps)
    aolp_embed = torch.cat([torch.sin(aolp * 2), torch.cos(aolp * 2)], dim=1)   # (B,2,H,W)
    dolp = torch.sqrt(stokes[:, 1:2] ** 2 + stokes[:, 2:3] ** 2) / (stokes[:, :1] + eps)
    stokes6 = torch.cat([stokes, aolp_embed, dolp], dim=1)   # (B,6,H,W)

    mask_per_angle = mask.unsqueeze(1).expand(-1, 4, -1, -1, -1).reshape(-1, 1, *mask.shape[-2:])
    image_batch = (polar * mask.unsqueeze(1)).reshape(-1, 3, *polar.shape[-2:])
    image_batch = torch.cat([image_batch, mask_per_angle], dim=1)   # (B*4, 4, H, W)

    n_img_array = torch.full((B,), 4, dtype=torch.long)
    return image_batch, stokes6, n_img_array

class PI05WithPolarization(PI05Policy):
    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self.polfem = PolFEM(img_ch=4, stokes_ch=6, canonical_resolution=256)
        self._load_and_freeze_polfem("data/checkpoints/ckpt.pth")
        self.polar_tokenizer = PolarizationTokenizer(in_channels=256, embed_dim=1152)

    def _build_prefix_embeddings(self, batch):
        prefix = super()._build_prefix_embeddings(batch)
        image_batch, stokes6, n_img = build_polfem_inputs(
            batch["observation.polar000"], batch["observation.polar045"],
            batch["observation.polar090"], batch["observation.polar135"],
            batch["observation.polar_mask"],
        )
        polfem_feat = self.polfem(image_batch, stokes6, n_img)
        polar_tokens = self.polar_tokenizer(polfem_feat)
        return torch.cat([prefix, polar_tokens], dim=1)

ckpt = torch.load("data/checkpoints/ckpt.pth", map_location="cpu")
full_state_dict = ckpt["state_dict"]     # confirmed key name, per model_utils.load_checkpoint

polfem = PolFEM(img_ch=4, stokes_ch=6, canonical_resolution=256)

wanted_prefixes = ("feature_extractor.polfe.", "feature_extractor.polar_encoder.", "feature_extractor.polfe_fusion.")
filtered = {k: v for k, v in full_state_dict.items() if k.startswith(wanted_prefixes)}

#remove feature_extractor prefix
filtered = {k.replace("feature_extractor.", ""):v for k, v in filtered.items()}
 

# for k, v in filtered.items():
#     print(k)

missing, unexpected = polfem.load_state_dict(filtered, strict=False)
print("missing:", missing)       # expect empty
print("unexpected:", unexpected) # expect empty -- if not, print full_state_dict.keys() and re-check prefixes