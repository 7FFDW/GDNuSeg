import torch
from torch import nn

from .PromptEncoder import PromptEncoder, PointGenerator
from .UncertFuse import DUU
from .transformer import TwoWayTransformer
import torch.nn.functional as F

class conv_block(nn.Module):

    def __init__(self, ch_in, ch_out):
        super(conv_block, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_out, ch_out, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.conv(x)
        return x

class up_conv(nn.Module):

    def __init__(self, ch_in, ch_out):
        super(up_conv, self).__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.up(x)
        return x
class ResCNN_block(nn.Module):

    def __init__(self, ch_in, ch_out):
        super(ResCNN_block, self).__init__()
        self.Conv = conv_block(ch_in, ch_out)
        self.Conv_1x1 = nn.Conv2d(ch_in, ch_out, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x1 = self.Conv_1x1(x)
        x = self.Conv(x)
        return x + x1
class GDNuSeg(nn.Module):

    def __init__(self, img_ch=3, output_ch=1, prompt_drop_prob=0.5):
        super(GDNuSeg, self).__init__()
        self.output_ch = output_ch
        self.prompt_drop_prob = float(prompt_drop_prob)

        self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Upsample = nn.Upsample(scale_factor=2)

        self.ResCNN1 = ResCNN_block(ch_in=img_ch, ch_out=64)

        self.ResCNN2 = ResCNN_block(ch_in=64, ch_out=128)

        self.ResCNN3 = ResCNN_block(ch_in=128, ch_out=256)

        self.ResCNN4 = ResCNN_block(ch_in=256, ch_out=512)

        self.ResCNN5 = ResCNN_block(ch_in=512, ch_out=1024)

        self.Up5 = up_conv(ch_in=1024, ch_out=512)
        self.Up_ResCNN5 = ResCNN_block(ch_in=1024, ch_out=512)

        self.Up4 = up_conv(ch_in=512, ch_out=256)
        self.Up_ResCNN4 = ResCNN_block(ch_in=512, ch_out=256)

        self.Up3 = up_conv(ch_in=256, ch_out=128)
        self.Up_ResCNN3 = ResCNN_block(ch_in=256, ch_out=128)

        self.Up2 = up_conv(ch_in=128, ch_out=64)
        self.Up_ResCNN2 = ResCNN_block(ch_in=128, ch_out=64)

        self.Conv_1x1 = nn.Conv2d(64, output_ch, kernel_size=1, stride=1, padding=0)

        # Full-coverage 4-stage stride-2 convolutional GLCM encoder (256x256 -> 16x16)
        # No trailing ReLU so logits span (-inf, +inf) for Dirichlet evidence softplus(f)+1
        self.textureconv = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 1024, kernel_size=1, stride=1, padding=0, bias=True),
        )
        self.fm = DUU(1024)

        self.prompt_encoder = PromptEncoder(
            embed_dim=1024,
            image_embedding_size=(256 // 16, 256 // 16),
            input_image_size=(256, 256),
            mask_in_chans=32,
        )
        self.num_multimask_outputs = 3
        self.transformer = TwoWayTransformer(
            depth=2,
            embedding_dim=1024,
            mlp_dim=2048,
            num_heads=32,
        )

        self.iou_token = nn.Embedding(1, 1024)
        self.num_mask_tokens = self.num_multimask_outputs + 1
        self.mask_tokens = nn.Embedding(self.num_mask_tokens, 1024)

        self.mlp_head = MLP(1024, 1024 // 8, 1024, 3)
        self.prompt_gamma = nn.Parameter(torch.tensor(0.1))

    def _forward_prompt_block(self, feat, density_i=None):
        """
        Unified PH-Encoder + TwoWayTransformer + MLP residual block.
        - With density_i (training): uses GT density map & centroid point prompts.
        - Without density_i (inference or prompt-dropped training): uses learned
          no_mask_embed and learnable query tokens through the exact same
          TwoWayTransformer and MLP so train/test feature distributions align.
        """
        device = feat.device
        b_i, c, h, w = feat.shape

        if density_i is not None:
            density_map = density_i.float()
            if density_map.numel() > 0 and density_map.max() > 1.0:
                density_map = density_map / 255.0
            point_coord, point_class, _, _ = PointGenerator(density_map.detach().cpu().numpy())
            while density_map.dim() < 4:
                density_map = density_map.unsqueeze(0)  # -> [1, 1, H_in, W_in]

            if len(point_coord) > 0:
                point_coord_t = torch.tensor(point_coord, device=device, dtype=torch.float32).unsqueeze(0)
                point_class_t = torch.tensor(point_class, device=device, dtype=torch.long).unsqueeze(0)
                points_arg = (point_coord_t, point_class_t)
            else:
                points_arg = None

            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=points_arg,
                boxes=None,
                masks=density_map,
            )
        else:
            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=None,
                masks=None,
            )
            sparse_embeddings = sparse_embeddings.expand(b_i, -1, -1)
            dense_embeddings = dense_embeddings.expand(b_i, -1, -1, -1)

        output_tokens = torch.cat([self.iou_token.weight, self.mask_tokens.weight], dim=0)
        output_tokens = output_tokens.unsqueeze(0).expand(b_i, -1, -1)
        tokens = torch.cat((output_tokens, sparse_embeddings), dim=1)

        if dense_embeddings.shape[-2:] != (h, w):
            dense_embeddings = F.interpolate(
                dense_embeddings, size=(h, w), mode='bilinear', align_corners=False
            )

        pos_src = self.prompt_encoder.get_dense_pe()
        if pos_src.shape[-2:] != (h, w):
            pos_src = F.interpolate(
                pos_src, size=(h, w), mode='bilinear', align_corners=False
            )
        pos_src = pos_src.expand(b_i, -1, -1, -1)

        e5_in = feat + dense_embeddings
        delta = self.transformer(e5_in, pos_src, tokens)
        delta = self.mlp_head(delta).transpose(1, 2).view(b_i, c, h, w)

        return feat + self.prompt_gamma * delta

    def forward(self, x, glcm=None, densitymap=None):

        x1 = self.ResCNN1(x)

        x2 = self.Maxpool(x1)
        x2 = self.ResCNN2(x2)

        x3 = self.Maxpool(x2)
        x3 = self.ResCNN3(x3)

        x4 = self.Maxpool(x3)
        x4 = self.ResCNN4(x4)

        x5 = self.Maxpool(x4)
        x5 = self.ResCNN5(x5)

        b = x.shape[0]
        if densitymap is None or not self.training:
            # Inference / prompt-free path: run batched learnable queries + no_mask_embed
            x5 = self._forward_prompt_block(x5, density_i=None)
        else:
            e5_out = []
            for idx in range(b):
                use_prompt = (
                    self.prompt_drop_prob <= 0.0
                    or torch.rand(1, device=x.device).item() >= self.prompt_drop_prob
                )
                dm_i = densitymap[idx] if use_prompt else None
                e5_i = self._forward_prompt_block(x5[idx:idx + 1], density_i=dm_i)
                e5_out.append(e5_i.squeeze(0))
            x5 = torch.stack(e5_out, dim=0)

        # Eq. (3): detach the descriptor and normalize per channel before the learnable encoder.
        glcm_f32 = glcm.detach().float()
        glcm_in = (glcm_f32 / (glcm_f32.mean(dim=(-2, -1), keepdim=True) + 1e-8)).to(glcm.dtype)
        glcm_feat = self.textureconv(glcm_in)
        if glcm_feat.shape[-2:] != x5.shape[-2:]:
            glcm_feat = F.interpolate(glcm_feat, size=x5.shape[-2:], mode='bilinear', align_corners=False)
        x5 = self.fm(x5, glcm_feat)

        d5 = self.Up5(x5)
        d5 = torch.cat((x4, d5), dim=1)
        d5 = self.Up_ResCNN5(d5)

        d4 = self.Up4(d5)
        d4 = torch.cat((x3, d4), dim=1)
        d4 = self.Up_ResCNN4(d4)

        d3 = self.Up3(d4)
        d3 = torch.cat((x2, d3), dim=1)
        d3 = self.Up_ResCNN3(d3)

        d2 = self.Up2(d3)
        d2 = torch.cat((x1, d2), dim=1)
        d2 = self.Up_ResCNN2(d2)

        d1 = self.Conv_1x1(d2)

        return d1

class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        sigmoid_output: bool = False,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )
        self.sigmoid_output = sigmoid_output

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        if self.sigmoid_output:
            x = F.sigmoid(x)
        return x
