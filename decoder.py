import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Union, List, Dict

class ConvGNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, groups=32, act=True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.gn = nn.GroupNorm(num_groups=min(groups, out_ch), num_channels=out_ch)
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()
        nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')
        nn.init.constant_(self.gn.weight, 1.)
        nn.init.constant_(self.gn.bias, 0.)

    def forward(self, x):
        return self.act(self.gn(self.conv(x)))


class SeparableConvGNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, groups=32):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, k, s, p, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False)
        self.gn = nn.GroupNorm(num_groups=min(groups, out_ch), num_channels=out_ch)
        self.act = nn.ReLU(inplace=True)
        nn.init.kaiming_normal_(self.dw.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.pw.weight, mode='fan_out', nonlinearity='relu')
        nn.init.constant_(self.gn.weight, 1.)
        nn.init.constant_(self.gn.bias, 0.)

    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        x = self.gn(x)
        return self.act(x)


class ASPP(nn.Module):
    def __init__(self, in_ch, out_ch=256, rates=(1, 6, 12, 18)):
        super().__init__()
        self.br_1x1 = ConvGNAct(in_ch, out_ch, k=1, s=1, p=0)
        self.br_3x3_6 = SeparableConvGNAct(in_ch, out_ch, k=3, s=1, p=rates[1])
        self.br_3x3_6.dw.dilation = (rates[1], rates[1])
        self.br_3x3_12 = SeparableConvGNAct(in_ch, out_ch, k=3, s=1, p=rates[2])
        self.br_3x3_12.dw.dilation = (rates[2], rates[2])
        self.br_3x3_18 = SeparableConvGNAct(in_ch, out_ch, k=3, s=1, p=rates[3])
        self.br_3x3_18.dw.dilation = (rates[3], rates[3])
        self.image_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.GroupNorm(num_groups=min(32, out_ch), num_channels=out_ch),
            nn.ReLU(inplace=True),
        )
        self.fuse = ConvGNAct(out_ch * 5, out_ch, k=1, s=1, p=0)

    def forward(self, x):
        h, w = x.shape[-2:]
        out1 = self.br_1x1(x)
        out2 = self.br_3x3_6(x)
        out3 = self.br_3x3_12(x)
        out4 = self.br_3x3_18(x)
        gp = self.image_pool(x)
        gp = F.interpolate(gp, size=(h, w), mode='bilinear', align_corners=False)
        x = torch.cat([out1, out2, out3, out4, gp], dim=1)
        return self.fuse(x)


class DeepLabV3PlusHead(nn.Module):
    """
    DeepLabV3+ 解码头，带边界分支与边界注意力，兼容多种编码器输出：
      - 输入可以是 Tensor（B,C,H,W），或多尺度 List/Tuple，或 Dict
      - 若无“低层特征”，自动回退为单尺度：用高层特征生成“伪低层”以维持结构
    输出：
      - 返回 dict: {'seg': BxCxHxW, 'edge': Bx1xHxW}
    """
    def __init__(self, num_classes: int, edge_attention_gain: float = 0.3):
        super().__init__()
        # 自适配通道
        self.high_proj = nn.LazyConv2d(256, kernel_size=1, bias=False)
        self.high_gn = nn.GroupNorm(32, 256)
        self.high_act = nn.ReLU(inplace=True)

        self.aspp = ASPP(256, out_ch=256, rates=(1, 6, 12, 18))

        # 低层投影（DeepLabV3+ 标准为48通道）
        self.low_proj = nn.LazyConv2d(48, kernel_size=1, bias=False)
        self.low_gn = nn.GroupNorm(16, 48)
        self.low_act = nn.ReLU(inplace=True)

        # 融合与分类头
        self.fuse = nn.Sequential(
            ConvGNAct(256 + 48, 256, k=3, s=1, p=1),
            SeparableConvGNAct(256, 128, k=3, s=1, p=1),
        )
        self.cls = nn.Conv2d(128, num_classes, kernel_size=1)

        # 边界分支（使用低层特征）
        self.edge_branch = nn.Sequential(
            ConvGNAct(48, 64, k=3, s=1, p=1),
            ConvGNAct(64, 32, k=3, s=1, p=1),
            nn.Conv2d(32, 1, kernel_size=1)  # edge logits
        )
        self.edge_attention_gain = edge_attention_gain

        nn.init.kaiming_normal_(self.cls.weight, mode='fan_out', nonlinearity='relu')
        if self.cls.bias is not None:
            nn.init.zeros_(self.cls.bias)

    def _parse_features(self, x: Union[torch.Tensor, List[torch.Tensor], Tuple, Dict]):
        # 返回 (low, high)
        if isinstance(x, torch.Tensor):
            return None, x
        if isinstance(x, (list, tuple)):
            # 选空间分辨率最大的为low，最小的为high
            sizes = [feat.shape[-2] * feat.shape[-1] for feat in x]
            low = x[int(torch.tensor(sizes).argmax())]
            high = x[int(torch.tensor(sizes).argmin())]
            return low, high
        if isinstance(x, dict):
            # 常见键处理
            if 'low' in x and 'high' in x:
                return x['low'], x['high']
            if 'vision_features' in x:
                vf = x['vision_features']
                return self._parse_features(vf)
            # 退化到单尺度
            if 'image_embed' in x:
                return None, x['image_embed']
        # 默认退化
        raise TypeError(f"Unsupported feature type: {type(x)}")

    def forward(self, x, target_size: Tuple[int, int]):
        # 解析多尺度
        try:
            low, high = self._parse_features(x)
        except TypeError:
            # LoRAImageEncoder 当前直接返回单个 Tensor
            low, high = None, x

        # 高层
        high = self.high_act(self.high_gn(self.high_proj(high)))  # B,256,hH,hW
        high = self.aspp(high)  # B,256,hH,hW

        # 低层（若缺失则回退为用 high 生成伪低层）
        if low is None:
            low = self.low_act(self.low_gn(self.low_proj(high)))
            low_size = low.shape[-2:]
        else:
            low = self.low_act(self.low_gn(self.low_proj(low)))
            low_size = low.shape[-2:]

        # 对齐并融合
        high_up = F.interpolate(high, size=low_size, mode='bilinear', align_corners=False)

        # 边界注意力来自低层
        edge_lowres = self.edge_branch(low)             # B,1,lowH,lowW
        edge_att = torch.sigmoid(edge_lowres)           # 注意力
        high_up = high_up * (1.0 + self.edge_attention_gain * edge_att)

        fused = torch.cat([high_up, low], dim=1)        # B,256+48,lowH,lowW
        fused = self.fuse(fused)                        # B,128,lowH,lowW
        seg_logits_low = self.cls(fused)                # B,C,lowH,lowW

        # 上采样到目标尺寸
        H, W = target_size
        seg_logits = F.interpolate(seg_logits_low, size=(H, W), mode='bilinear', align_corners=False)
        edge_logits = F.interpolate(edge_lowres, size=(H, W), mode='bilinear', align_corners=False)

        return {'seg': seg_logits, 'edge': edge_logits}


class Mask2FormerHead(nn.Module):
    """
    简化版 Mask2Former 解码头：
      - 输入: 单尺度特征 feats [B, C_in, H_feat, W_feat]
      - 输出:
          pred_logits: [B, num_queries, num_classes]  (含背景类0)
          pred_masks:  [B, num_queries, H_out, W_out]
    """
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        num_queries: int = 100,
        hidden_dim: int = 256,
        nheads: int = 8,
        num_layers: int = 3,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim

        # 特征投影到 transformer 维度
        self.input_proj = nn.Conv2d(in_channels, hidden_dim, kernel_size=1)

        # 查询向量
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        # Transformer Decoder（简化版，只做 cross-attn）
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=nheads,
            dim_feedforward=1024,
            batch_first=True,
            activation="relu",
            norm_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        # 分类 & mask 投影
        self.class_embed = nn.Linear(hidden_dim, num_classes)   # 类别 logits
        self.mask_embed = nn.Linear(hidden_dim, hidden_dim)     # 用于与特征做点积生成 mask

        # 可选：位置编码（这里用最简单的 learnable 2D pos）
        self.pos_conv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in [self.input_proj, self.class_embed, self.mask_embed, self.pos_conv]:
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if getattr(m, "bias", None) is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, feats: torch.Tensor, target_size: Tuple[int, int]) -> Dict[str, torch.Tensor]:
        """
        feats: 编码器输出特征, [B, C_in, H_feat, W_feat]
        target_size: (H_out, W_out)，最终 mask 的尺寸 (通常是 GT 的 H,W)
        """
        B, C_in, Hf, Wf = feats.shape

        # 1) 特征投影
        src = self.input_proj(feats)           # [B, hidden, Hf, Wf]
        mask_features = src                    # 后面算 mask 用
        src = src.flatten(2).permute(0, 2, 1)  # [B, Hf*Wf, hidden]

        # 简单的位置编码（1x1 conv）
        pos = self.pos_conv(mask_features).flatten(2).permute(0, 2, 1)  # [B, Hf*Wf, hidden]
        memory = src + pos                                             # [B, HW, hidden]

        # 2) 查询初始化
        query_embed = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)  # [B, Q, hidden]
        tgt = torch.zeros_like(query_embed)                                   # [B, Q, hidden]

        # 3) Transformer Decoder: (tgt + query_embed) attend to memory
        hs = self.transformer_decoder(tgt + query_embed, memory)  # [B, Q, hidden]

        # 4) 分类 & mask 预测
        pred_logits = self.class_embed(hs)  # [B, Q, num_classes]
        mask_embed = self.mask_embed(hs)    # [B, Q, hidden]

        # mask_features: [B, hidden, Hf, Wf] -> 与 [B, Q, hidden] 做点积出 [B,Q,Hf,Wf]
        masks_low = torch.einsum("bqc,bchw->bqhw", mask_embed, mask_features)  # [B,Q,Hf,Wf]
        out = {"pred_logits": pred_logits, "pred_masks": masks_low}


        if target_size is not None:
            H_out, W_out = target_size
            out["pred_masks"] = F.interpolate(masks_low, size=(H_out, W_out),
                                              mode="bilinear", align_corners=False)
        return out
