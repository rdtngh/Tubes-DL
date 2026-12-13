# kita pakai model PatchTST sesuai peaper varian supervised PatchTST/42
from __future__ import annotations
from typing import Optional, Tuple
import torch
import torch.nn.functional as F
from torch import Tensor, nn

# Kontrak config
REQUIRED_KEYS = (
    "seq_len",                   # L, panjang look-back
    "pred_len",                  # T, panjang prediksi
    "enc_in",                    # M, jumlah kanal input
    "patch_len",                 # P
    "stride",                    # S
    "padding_patch",             # "end" (tambah 1 patch di ujung) atau None
    "e_layers",                  # jumlah layer encoder
    "n_heads",                   # H
    "d_model",                   # D
    "d_ff",                      # dimensi tersembunyi feed-forward
    "norm",                      # "BatchNorm" (paper) atau "LayerNorm"
    "residual_attention",        # True: skor attention layer sebelumnya ditambahkan
    "pos_embedding_init_range",  # W_pos diinisialisasi uniform(-r, r)
    "dropout",                   # dropout setelah embedding dan di tiap sub-layer
    "attn_dropout",              # dropout pada bobot attention
    "head_dropout",              # dropout setelah linear head
    "revin",                     # True: pakai instance normalization
    "revin_eps",                 # epsilon RevIN
    "revin_affine",              # True: RevIN punya bobot gamma/beta yang dilatih
    "use_time_features",         # eksperimen A, False untuk baseline
)


def check_config(cfg: dict) -> None:
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise KeyError(f"Kunci config belum ada: {missing}")
    if cfg["d_model"] % cfg["n_heads"] != 0:
        raise ValueError("d_model harus habis dibagi n_heads")
    if cfg["padding_patch"] not in ("end", None):
        raise ValueError("padding_patch hanya boleh 'end' atau None")
    if cfg["norm"] not in ("BatchNorm", "LayerNorm"):
        raise ValueError("norm hanya boleh 'BatchNorm' atau 'LayerNorm'")
    if cfg["use_time_features"]:
        # Format fitur waktu (x_time/y_time atau kanal tambahan) belum diputuskan
        # tim. Lihat catatan kecocokan dengan data.py.
        raise NotImplementedError(
            "Opsi fitur waktu (eksperimen A) belum diimplementasikan di model.py"
        )

# 1. Instance normalization (Bagian 3.1, "Instance Normalization")
class RevIN(nn.Module):
    def __init__(self, n_channels: int, eps: float, affine: bool) -> None:
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.gamma = nn.Parameter(torch.ones(n_channels))   # skala, (M,)
            self.beta = nn.Parameter(torch.zeros(n_channels))   # geser, (M,)
        self.mean: Optional[Tensor] = None
        self.std: Optional[Tensor] = None

    def normalize(self, x: Tensor) -> Tensor:
        self.mean = x.mean(dim=1, keepdim=True).detach()                       # (B, 1, M)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        self.std = torch.sqrt(var + self.eps).detach()                          # (B, 1, M)
        x = (x - self.mean) / self.std                                          # (B, L, M)
        if self.affine:
            x = x * self.gamma + self.beta
        return x

    def denormalize(self, y: Tensor) -> Tensor:
        if self.affine:
            y = (y - self.beta) / (self.gamma + self.eps * self.eps)
        return y * self.std + self.mean                                         # (B, T, M)

# 2. Patching (Bagian 3.1, "Patching")
def count_patches(seq_len: int, patch_len: int, stride: int, padding_patch) -> int:
    n = (seq_len - patch_len) // stride + 1
    return n + 1 if padding_patch == "end" else n


class Patching(nn.Module):
    def __init__(self, patch_len: int, stride: int, padding_patch) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch = padding_patch

    def forward(self, x: Tensor) -> Tensor:
        # Input x (B, M, L) -> output (B, M, N, P)
        if self.padding_patch == "end":
            # Nilai terakhir diulang S kali di ujung kanan: (B, M, L) -> (B, M, L+S)
            x = F.pad(x, (0, self.stride), mode="replicate")
        return x.unfold(dimension=-1, size=self.patch_len, step=self.stride)   # (B, M, N, P)

# 3. Embedding patch (Bagian 3.1, "Transformer Encoder", x_d = W_p x_p + W_pos)
class PatchEmbedding(nn.Module):
    def __init__(
        self, patch_len: int, n_patches: int, d_model: int, init_range: float, dropout: float
    ) -> None:
        super().__init__()
        self.W_p = nn.Linear(patch_len, d_model)                               # P -> D
        self.W_pos = nn.Parameter(torch.empty(n_patches, d_model))             # (N, D)
        nn.init.uniform_(self.W_pos, -init_range, init_range)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_p: Tensor) -> Tensor:
        # Input x_p (B*M, N, P) -> output x_d (B*M, N, D).
        x_d = self.W_p(x_p) + self.W_pos                                       # (B*M, N, D)
        return self.dropout(x_d)

# 4. Multi-head attention (Bagian 3.1, "Transformer Encoder")
class MultiHeadAttention(nn.Module):
    def __init__(
        self, d_model: int, n_heads: int, attn_dropout: float, proj_dropout: float
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.scale = self.d_k ** -0.5                                          # 1 / sqrt(d_k), konstanta
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.proj_dropout = nn.Dropout(proj_dropout)

    def _split_heads(self, x: Tensor) -> Tensor:
        bm, n, _ = x.shape
        return x.view(bm, n, self.n_heads, self.d_k).transpose(1, 2)

    def forward(self, x: Tensor, prev_scores: Optional[Tensor]) -> Tuple[Tensor, Tensor]:
        bm, n, d = x.shape
        q = self._split_heads(self.W_Q(x))   # (B*M, H, N, d_k)
        k = self._split_heads(self.W_K(x))   # (B*M, H, N, d_k)
        v = self._split_heads(self.W_V(x))    # (B*M, H, N, d_k)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale # (B*M, H, N, N)
        if prev_scores is not None:
            scores = scores + prev_scores
        weights = self.attn_dropout(F.softmax(scores, dim=-1)) # (B*M, H, N, N)

        out = torch.matmul(weights, v) # (B*M, H, N, d_k)
        out = out.transpose(1, 2).contiguous().view(bm, n, d)  # (B*M, N, D)
        out = self.proj_dropout(self.W_O(out))    # (B*M, N, D)
        return out, scores

# 5. Normalisasi di dalam encoder (paper memakai BatchNorm, bukan LayerNorm)
class TokenBatchNorm(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(d_model)

    def forward(self, x: Tensor) -> Tensor:
        return self.bn(x.transpose(1, 2)).transpose(1, 2)


def make_norm(norm: str, d_model: int) -> nn.Module:
    return TokenBatchNorm(d_model) if norm == "BatchNorm" else nn.LayerNorm(d_model)

# 6. Satu layer encoder dan tumpukannya (Transformer vanilla, post-norm)
class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        d_model, dropout = cfg["d_model"], cfg["dropout"]
        self.attention = MultiHeadAttention(
            d_model, cfg["n_heads"], cfg["attn_dropout"], proj_dropout=dropout
        )
        self.dropout_attn = nn.Dropout(dropout)
        self.norm_attn = make_norm(cfg["norm"], d_model)
        self.feed_forward = FeedForward(d_model, cfg["d_ff"], dropout)
        self.dropout_ffn = nn.Dropout(dropout)
        self.norm_ffn = make_norm(cfg["norm"], d_model)

    def forward(self, x: Tensor, prev_scores: Optional[Tensor]) -> Tuple[Tensor, Tensor]:
        attn_out, scores = self.attention(x, prev_scores)
        x = self.norm_attn(x + self.dropout_attn(attn_out))                   # (B*M, N, D)
        x = self.norm_ffn(x + self.dropout_ffn(self.feed_forward(x)))         # (B*M, N, D)
        return x, scores


class Encoder(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.layers = nn.ModuleList(EncoderLayer(cfg) for _ in range(cfg["e_layers"]))
        self.residual_attention = cfg["residual_attention"]

    def forward(self, x: Tensor) -> Tensor:
        scores = None
        for layer in self.layers:
            prev = scores if self.residual_attention else None
            x, scores = layer(x, prev)
        return x

# 7. Head (Bagian 3.1: "flatten layer with linear head")
class FlattenHead(nn.Module):
    def __init__(self, d_model: int, n_patches: int, pred_len: int, dropout: float) -> None:
        super().__init__()
        self.linear = nn.Linear(d_model * n_patches, pred_len)
        self.dropout = nn.Dropout(dropout)

    def forward(self, z: Tensor) -> Tensor:
        # Paper menulis z sebagai matriks D x N, jadi sumbu ditukar ke (B, M, D, N)
        # sebelum flatten. Urutan ini juga yang dipakai kode resmi.
        z = z.transpose(-2, -1).flatten(start_dim=-2)                          # (B, M, D*N)
        return self.dropout(self.linear(z))                                    # (B, M, T)

# 8. Model lengkapnta
class PatchTST(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        check_config(cfg)
        self.seq_len = cfg["seq_len"]
        self.pred_len = cfg["pred_len"]
        self.n_channels = cfg["enc_in"]
        self.n_patches = count_patches(
            cfg["seq_len"], cfg["patch_len"], cfg["stride"], cfg["padding_patch"]
        )

        # Urutan pembuatan modul sengaja sama dengan kode resmi, sehingga dengan
        # seed yang sama bobot awalnya juga sama.
        self.revin = (
            RevIN(cfg["enc_in"], cfg["revin_eps"], cfg["revin_affine"]) if cfg["revin"] else None
        )
        self.patching = Patching(cfg["patch_len"], cfg["stride"], cfg["padding_patch"])
        self.embedding = PatchEmbedding(
            cfg["patch_len"], self.n_patches, cfg["d_model"],
            cfg["pos_embedding_init_range"], cfg["dropout"],
        )
        self.encoder = Encoder(cfg)
        self.head = FlattenHead(cfg["d_model"], self.n_patches, cfg["pred_len"], cfg["head_dropout"])

    def forward(self, x: Tensor) -> Tensor:
        B, L, M = x.shape
        assert (L, M) == (self.seq_len, self.n_channels), (
            f"Input harus (B, {self.seq_len}, {self.n_channels}), dapat {tuple(x.shape)}"
        )

        if self.revin is not None:
            x = self.revin.normalize(x)                                        # (B, L, M)

        # Channel-independence: tiap kanal diproses sebagai deret univariat terpisah
        x = x.permute(0, 2, 1)                                                 # (B, M, L)
        x_p = self.patching(x)                                                 # (B, M, N, P)
        assert x_p.shape[2] == self.n_patches
        x_p = x_p.reshape(B * M, self.n_patches, -1)                           # (B*M, N, P)

        x_d = self.embedding(x_p)                                              # (B*M, N, D)
        z = self.encoder(x_d)                                                  # (B*M, N, D)
        z = z.reshape(B, M, self.n_patches, -1)                                # (B, M, N, D)

        y = self.head(z)                                                       # (B, M, T)
        y = y.permute(0, 2, 1)                                                 # (B, T, M)

        if self.revin is not None:
            y = self.revin.denormalize(y)                                      # (B, T, M)

        assert y.shape == (B, self.pred_len, M)
        return y