import torch
import torch.nn as nn
import torch.nn.functional as F

import time

def get_energy_scores(x):
    """x: [B, T, D]"""
    # 计算每个时间步特征向量的L2范数
    scores = torch.norm(x, p=2, dim=2)  # -> [B, T]
    return scores


def top_k_sampling(x, scores, k):
    B, T, D = x.shape
    if T <= k:
        if T == k: return x
        return F.interpolate(x.transpose(1, 2), size=k, mode='linear', align_corners=False).transpose(1, 2)

    _, top_indices = torch.topk(scores, k=k, dim=1, sorted=True)

    # top_indices: [B, k] -> [B, k, 1] -> [B, k, D]
    top_indices = top_indices.unsqueeze(-1).expand(-1, -1, D)
    
    sampled_x = x.gather(dim=1, index=top_indices)
    
    return sampled_x


def adaptive_temporal_compress_by_ratio(x, ratio, method="pooling"):
    """
    Compress each sequence in the batch to `int(T * ratio)` tokens.
    Assumes all sequences in batch have same T (i.g., padded to max length).
    
    Args:
        x: [B, T, D]
        ratio: float in (0, 1], e.g., 0.25
        method: "pooling" only for now
    
    Returns:
        x_compressed: [B, T_new, D], where T_new = max(1, int(T * ratio))
    """
    B, T, D = x.shape
    if ratio >= 1.0:
        return x
    
    target_len = max(1, int(T * ratio))
    
    if T <= target_len:
        return x  # 或 pad if needed

    if method == "pooling":
        x = x.permute(0, 2, 1)  # [B, D, T]
        x = F.adaptive_avg_pool1d(x, target_len)
        x = x.permute(0, 2, 1)  # [B, target_len, D]
        return x
    else:
        raise ValueError(f"Unsupported method: {method}")


def adaptive_temporal_compress(x, target_len, method="pooling"):
    """
    Compress temporal dimension from T to target_len.
    
    Args:
        x: [B, T, D]
        target_len: int
        method: str, currently only "pooling" supported
    
    Returns:
        x_compressed: [B, target_len, D]
    """
    B, T, D = x.shape
    if T <= target_len:
        # No compression needed; pad or return as-is
        if T < target_len:
            # Optional: pad with zeros (or repeat last frame)
            pad_len = target_len - T
            padding = torch.zeros(B, pad_len, D, device=x.device, dtype=x.dtype)
            x = torch.cat([x, padding], dim=1)
        return x

    if method == "pooling":
        # Use adaptive average pooling over time
        # Input: [B, D, T] for AdaptiveAvgPool1d
        x = x.permute(0, 2, 1)  # [B, D, T]
        x = F.adaptive_avg_pool1d(x, target_len)  # [B, D, target_len]
        x = x.permute(0, 2, 1)  # [B, target_len, D]
        return x
    else:
        raise ValueError(f"Unsupported compression method: {method}")
    

def stable_adaptive_compress(x, target_len, method="pooling"):
    """
    Safe compression for long sequences.
    Input: [B, T, D]
    Output: [B, target_len, D]
    """
    B, T, D = x.shape
    if method == "pooling":
        if T <= target_len:
            return x if T == target_len else F.interpolate(x.transpose(1,2), size=target_len, mode='linear').transpose(1,2)

        # adaptive pool on very long seq
        x_ = x.transpose(1, 2)  # [B, D, T]
        x_resized = F.interpolate(x_, size=target_len, mode='linear', align_corners=False)
        return x_resized.transpose(1, 2)  # [B, target_len, D]
    else:
        raise ValueError(f"Unsupported compression method: {method}")



def intelligent_compress(x, target_len, compress_method="energy", sampling_strategy="top_k"):
    """

    Args:
        x (Tensor): [B, T, D]
        target_len (int): length of tokens
        compress_method (str): "energy",
        sampling_strategy (str): "top_k"
    """
    B, T, D = x.shape
    if T <= target_len:
        if T == target_len: return x
        return F.interpolate(x.transpose(1, 2), size=target_len, mode='linear', align_corners=False).transpose(1, 2)

    if compress_method == "energy":
        scores = get_energy_scores(x)
    else:
        raise ValueError(f"Unsupported score method: {compress_method}")

    if sampling_strategy == "top_k":
        return top_k_sampling(x, scores, target_len)
    else:
        raise ValueError(f"Unsupported sampling strategy: {sampling_strategy}")


class PatchMerger(nn.Module):
    def __init__(self, dim, context_dim, num_heads=8, hidden_dim=None, num_queries=32, dropout=0.3):
        super().__init__()
        self.num_queries = num_queries
        self.dropout = dropout
        self.query = nn.Parameter(torch.randn(1, num_queries, dim))

        self.kv_proj = nn.Linear(context_dim, dim * 2)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True, dropout=self.dropout)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim or dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim or dim * 2, dim)
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.query, std=0.02)
        nn.init.xavier_uniform_(self.kv_proj.weight)
        if self.kv_proj.bias is not None:
            nn.init.zeros_(self.kv_proj.bias)
        for layer in [self.mlp[0], self.mlp[2]]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        B = x.shape[0]
        query = self.query.expand(B, -1, -1)  # [B, M, dim]
        kv = self.kv_proj(x)  # [B, N, 2*dim]
        k, v = kv.chunk(2, dim=-1)
        attn_out, _ = self.attn(query, k, v)
        x = self.norm1(query + attn_out)
        x = self.norm2(x + self.mlp(x))
        return x  # [B, M, dim]


class AcousticSemanticFusion(nn.Module):
    def __init__(
        self,
        acoustic_dim,
        semantic_dim,
        num_classes=7,
        num_queries=8,
        hidden_dim=512,
        dropout=0.4,
        target_len_acoustic=4,
        target_len_semantic=2,
        compress_method="energy", # energy, change_rate, uniqueness
        sampling_strategy="top_k", # top_k, weighted_random
    ):
        super().__init__()
        self.target_len_acoustic = target_len_acoustic
        self.target_len_semantic = target_len_semantic
        self.compress_method = compress_method
        self.sampling_strategy = sampling_strategy

        self.proj_acoustic = nn.Linear(acoustic_dim, hidden_dim)
        self.proj_semantic = nn.Linear(semantic_dim, hidden_dim)

        self.patch_merger = PatchMerger(
            dim=hidden_dim,
            context_dim=hidden_dim,
            num_queries=num_queries,
            num_heads=8,
            hidden_dim=hidden_dim * 2,
            dropout=dropout
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )


    def forward(self, emb1, emb2, return_features=False):
        """
        Args:
            emb1: [B, T1, D1] or [B, D1] — acoustic features
            emb2: [B, T2, D2] or [B, D2] — semantic features
        """
        # === Normalize input dimensions ===

        if emb1.dim() == 1:
            emb1 = emb1.unsqueeze(0)
        if emb2.dim() == 1:
            emb2 = emb2.unsqueeze(0)

        B = emb1.shape[0]

        # === Handle acoustic input ===

        if emb1.dim() == 3:
            x1 = self.proj_acoustic(emb1)
            # x1 = intelligent_compress(x1, self.target_len_acoustic,
            #                         compress_method=self.compress_method,
            #                         sampling_strategy=self.sampling_strategy)
        elif emb1.dim() == 2:
            x1 = self.proj_acoustic(emb1).unsqueeze(1)
        else:
            raise ValueError(f"Invalid emb1 shape: {emb1.shape}")


        # === Handle semantic input ===

        if emb2.dim() == 3:
            x2 = self.proj_semantic(emb2)
            # x2 = intelligent_compress(x2, self.target_len_semantic,
            #                         compress_method=self.compress_method,
            #                         sampling_strategy=self.sampling_strategy)
        elif emb2.dim() == 2:
            x2 = self.proj_semantic(emb2).unsqueeze(1)
        else:
            raise ValueError(f"Invalid emb2 shape: {emb2.shape}")


        # === Concatenate ===
        context = torch.cat([x1, x2], dim=1)

        # === Fusion (currently identity) ===

        # fused_tokens = context  # no FAS now
        fused_tokens = self.patch_merger(context)

        fused = fused_tokens.mean(dim=1)

        # === Classifier ===

        logits = self.classifier(fused)

        if return_features:
            return fused, logits
        else:
            return logits


if __name__ == "__main__":
    import inspect

    acoustic_dim = 64      # e.g., MingTok / acoustic encoder output dim
    semantic_dim = 1280    # e.g., Whisper / semantic encoder output dim
    num_classes = 7
    hidden_dim = 512
    dropout = 0.4

    models = {
        "AcousticSemanticFusion": AcousticSemanticFusion(
            acoustic_dim=acoustic_dim, semantic_dim=semantic_dim,
            num_classes=num_classes, num_queries=2, hidden_dim=512
        )
    }

    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("=" * 60)
    print(f"{'Model Name':<35} {'#Param (M)':>12}")
    print("-" * 60)
    for name, model in models.items():
        total_params = count_parameters(model)
        total_params_m = total_params / 1e6
        print(f"{name:<35} {total_params_m:>10.2f}M")
    print("=" * 60)