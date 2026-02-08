

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # 在 log 空间中一次性计算位置编码
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() 
                    * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x 形状为 (B, L, D)，根据输入序列长度 L 取对应的位置编码
        return self.pe[:, :x.size(1), :].to(x.device)


class DropPath(nn.Module):
    """Stochastic Depth (支持任意维度，按样本丢弃整条残差分支)"""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or (not self.training):
            return x
        
        keep_prob = 1.0 - self.drop_prob
        # 关键：mask 形状要能广播到 x 的所有尾部维度
        # 对于 (B, L, D) -> (B, 1, 1); 对于 (B, D) -> (B, 1)
        shape = (x.size(0),) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob)
        
        if keep_prob > 0.0:
            mask.div_(keep_prob)
        
        return x * mask


class ResidualBlock(nn.Module):
    def __init__(self, d, p, drop_path=0.1, layerscale_init=1e-2):
        super().__init__()
        self.bn = nn.BatchNorm1d(d)
        self.do = nn.Dropout(p)
        
        # LayerScale (可学习缩放参数)
        # 这样相当于每个通道都有独立的 gamma
        self.gamma = nn.Parameter(torch.ones(d) * layerscale_init)
        
        # DropPath
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):
        h = self.bn(x)
        h = self.do(F.gelu(h))
        h = self.drop_path(h * self.gamma)
        return x + h


import torch
import torch.nn as nn
import torch.nn.functional as F

# --------- A) GRU-Encoder (方案 A 的编码器) ---------
class GRUEncoder(nn.Module):
    def __init__(self, d, num_layers=1, bidirectional=False, dropout=0.0):
        super().__init__()
        self.gru = nn.GRU(d, d, num_layers=num_layers, batch_first=True,
                          bidirectional=bidirectional, 
                          dropout=dropout if num_layers > 1 else 0.0)
        self.out_proj = None
        if bidirectional:
            # 若是双向，投回 d 维度便于后续残差连接
            self.out_proj = nn.Linear(2 * d, d)

    def forward(self, x): # x: (B, L, D)
        self.gru.flatten_parameters() # 避免报错内存不连续
        h, _ = self.gru(x)            # (B, L, D) or (B, L, 2D)
        if self.out_proj is not None:
            h = self.out_proj(h)
        return h


# --------- B) HybridBlockGRU (块内并行：MHA 支路 + GRU 支路) ---------
class HybridBlockGRU(nn.Module):
    """
    结构：Pre-LayerNorm -> (MHA 分支, GRU 分支) 并行 -> 层缩放 + 标量门控 -> Dropout/DropPath -> 残差
    - layerscale_init 默认 1e-2 (稳定)
    """
    def __init__(self, d, num_heads=4, p=0.1, layerscale_init=1e-2, drop_path=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.mha = nn.MultiheadAttention(d, num_heads=num_heads, dropout=p, 
                                         batch_first=True, bias=True)
        self.gru = nn.GRU(d, d, batch_first=True)
        
        self.drop = nn.Dropout(p)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

        # layer scale + 门控 (标量，亦可改成向量或 MLP)
        self.gamma_attn = nn.Parameter(torch.ones(d) * layerscale_init)
        self.gamma_gru = nn.Parameter(torch.ones(d) * layerscale_init)
        self.gate = nn.Parameter(torch.tensor(0.5)) # 标量门

    def forward(self, x): # (B, L, D)
        self.gru.flatten_parameters()
        h = self.norm(x)
        a, _ = self.mha(h, h, h, need_weights=False) # (B, L, D)
        g, _ = self.gru(h)                           # (B, L, D)

        alpha = torch.sigmoid(self.gate)             # 标量在 (0, 1)
        mix = alpha * (self.gamma_attn * a) + (1 - alpha) * (self.gamma_gru * g)
        return x + self.drop_path(self.drop(mix))


# --------- C) MLP 头里会用到的 SwiGLU (保留) ---------
class SwiGLU(nn.Module):
    def __init__(self, d_in, d_hidden):
        super().__init__()
        self.w = nn.Linear(d_in, d_hidden, bias=False)
        self.v = nn.Linear(d_in, d_hidden, bias=False)
        self.proj = nn.Linear(d_hidden, d_in)

    def forward(self, x):
        return self.proj(self.w(x) * F.silu(self.v(x)))


# --------- D) 注意力池化组件 ---------
class AttnPool1d(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)

        self.tau = nn.Parameter(torch.tensor(d ** 0.5)) # 可学习温度
        self.gate = nn.Parameter(torch.tensor(0.5))      # 残差门控

    def forward(self, x, q_token):
        q = self.q(q_token).unsqueeze(1) # (B, 1, D)
        k = self.k(x)                    # (B, L, D)
        v = self.v(x)                    # (B, L, D)
        
        attn = (q @ k.transpose(1, 2)) / self.tau # (B, 1, L)
        attn = attn.softmax(dim=-1)
        
        pooled = attn @ v                 # (B, 1, D)
        return (self.gate * pooled + (1 - self.gate) * q).squeeze(1)


# --------- E) 主模型: GRU-Encoder -> NxHybridBlockGRU -> AttnPool -> MLP ---------
class Model(nn.Module):
    def __init__(self, cfg, num_hybrid_blocks: int = 1, bidir_enc: bool = False):
        super().__init__()
        d1, fin, p = cfg.d_ff, cfg.enc_in, cfg.dropout
        d2, d3 = d1 // 2, d1 // 4

        self.input_proj = nn.Linear(fin, d1)
        self.pos_emb = PositionalEmbedding(d1, max_len=cfg.seq_len)
        self.emb_drop = nn.Dropout(p)

        # 1) 先使用 GRU-Encoder (方案 A)
        self.gru_enc = GRUEncoder(d1, num_layers=1, bidirectional=bidir_enc, dropout=p)

        # 2) 再接若干个 HybridBlock (块内并行 MHA+GRU)
        blocks = []
        for i in range(num_hybrid_blocks):
            dp_i = p * (i + 1) / max(1, num_hybrid_blocks) # 递增式 drop_path
            blocks.append(HybridBlockGRU(d1, num_heads=4, p=p, 
                                         layerscale_init=1e-2, drop_path=dp_i))
        self.hybrid = nn.Sequential(*blocks)

        # 3) AttnPool + MLP 头
        self.dropout = nn.Dropout(p)
        self.attnpool = AttnPool1d(d1)
        self.net = nn.Sequential(
            nn.Linear(d1, 2 * d2), nn.GLU(),
            ResidualBlock(d2, p, drop_path=p, layerscale_init=1e-2),
            nn.Linear(d2, 2 * d3), nn.GLU(),
            ResidualBlock(d3, p, drop_path=p, layerscale_init=1e-2),
            nn.Linear(d3, 1),
        )

    def forward(self, x):
        x = self.input_proj(x)
        x = self.emb_drop(x + self.pos_emb(x))
        
        # 先用 GRU 编码局部顺序
        x = self.gru_enc(x)
        
        # 再用 HybridBlock 做全局重排/细化
        x = self.hybrid(x)
        
        base = x[:, -1, :] # 取最后一个时间步作为 baseline
        h = self.attnpool(x, base)
        
        return self.net(h).squeeze(-1)


import torch
import torch.nn as nn
import torch.nn.functional as F

class DropPath(nn.Module):
    """随机丢弃整个残差分支 (Stochastic Depth)"""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        
        keep_prob = 1.0 - self.drop_prob
        # 生成一个形状为 (B, 1) 的 mask，使得期望不变
        mask = x.new_empty((x.size(0), 1)).bernoulli_(keep_prob).div_(keep_prob)
        return x * mask


# === 使用 BatchNorm 的 FFN 残差块 ===
class FFNBlockBN(nn.Module):
    """
    结构：Pre-BN + Linear(扩张) + SwiGLU/GEGLU + Dropout + Linear + LayerScale + DropPath + 残差
    """
    def __init__(self, d, expand=4, p_drop=0.1, drop_path=0.0, layerscale_init=1e-2, act="swiglu"):
        super().__init__()
        self.bn = nn.BatchNorm1d(d)
        hidden = int(d * expand)
        
        # 若使用 GLU 系列激活函数，线性层输出维度需翻倍
        self.fc1 = nn.Linear(d, hidden * 2 if act in ["swiglu", "geglu"] else hidden)
        self.fc2 = nn.Linear(hidden, d)
        self.do = nn.Dropout(p_drop)
        self.gamma = nn.Parameter(torch.ones(d) * layerscale_init)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.act = act

    def forward(self, x): # x: (B, D)
        h = self.bn(x)
        h = self.fc1(h)
        
        # 激活函数逻辑处理
        if self.act == "swiglu":
            a, b = h.chunk(2, dim=-1)
            h = F.silu(a) * b
        elif self.act == "geglu":
            a, b = h.chunk(2, dim=-1)
            h = F.gelu(a) * b
        else:
            h = F.gelu(h)
            
        h = self.do(h)
        h = self.fc2(h)
        h = self.drop_path(self.gamma * h)
        return x + h


class TinyMoE(nn.Module):
    def __init__(self, d, n_expert=2, expand=2, p_drop=0.1, tau_init=1.5):
        super().__init__()
        self.experts = nn.ModuleList([
            FFNBlockBN(d, expand=expand, p_drop=p_drop, drop_path=0.0, act="swiglu")
            for _ in range(n_expert)
        ])
        
        self.gate = nn.Linear(d, n_expert)
        # tau 作为可学习参数，初始化为 tau_init
        self.tau = nn.Parameter(torch.tensor(float(tau_init)))

    def forward(self, x): # x: (B, D)
        # 使用 softplus 保证 tau 始终为正数，避免出现负温度
        tau = F.softplus(self.tau)
        g = F.softmax(self.gate(x) / tau, dim=-1) # (B, E)
        
        # 运行所有专家并进行加权求和
        outs = torch.stack([e(x) for e in self.experts], dim=-1) # (B, D, E)
        return (outs * g.unsqueeze(1)).sum(-1) # (B, D)


# === 主模型：在 d2 位置插入 MoE，其余保持风格一致 ===
class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d1, fin, p = cfg.d_ff, cfg.enc_in, cfg.dropout
        d2, d3 = d1 // 2, d1 // 4
        
        self.factor_in = fin
        self.input_proj = nn.Linear(fin, d1)
        
        self.net = nn.Sequential(
            nn.Linear(d1, 2 * d2), nn.GLU(),
            # 在 d2 位置插入 MoE 层
            TinyMoE(d2, n_expert=4, expand=2, p_drop=p),
            nn.Linear(d2, 2 * d3), nn.GLU(),
            FFNBlockBN(d3, expand=2, p_drop=p, drop_path=p, act="swiglu"),
            nn.Linear(d3, 1),
        )

    def forward(self, x):
        x = self.input_proj(x)
        return self.net(x).squeeze(-1)



