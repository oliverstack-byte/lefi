import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import nn


def modulate(x, shift, scale):
    """AdaLN-zero modulation"""
    return x * (1 + scale) + shift


def sinkhorn(logits, num_iters=20, tau=1.0):
    logits = logits / tau
    for _ in range(num_iters):
        logits = logits - torch.logsumexp(logits, dim=-2, keepdim=True)
        logits = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    return logits.exp()


class mHC(nn.Module):
    def __init__(self, dim, num_streams=4, num_iters=20, tau=1.0):
        super().__init__()

        self.num_iters = num_iters
        self.tau = tau

        self.ln = nn.LayerNorm(dim * num_streams)

        self.H_pre_static = nn.Parameter(torch.zeros(1, num_streams))
        self.H_res_static = nn.Parameter(torch.eye(num_streams))
        self.H_post_static = nn.Parameter(torch.zeros(1, num_streams))

        self.H_pre_dynamic = nn.Linear(dim * num_streams, num_streams)
        self.H_res_dynamic = nn.Linear(dim * num_streams, num_streams * num_streams)
        self.H_post_dynamic = nn.Linear(dim * num_streams, num_streams)

        self.gate = nn.Parameter(torch.ones([]) * 0.01)

    def get_weight(self, h):
        B, L, S, D = h.shape

        h = h.reshape(B, L, S * D)
        h = self.ln(h)

        H_pre = self.H_pre_dynamic(h).reshape(B, L, 1, S)
        H_res = self.H_res_dynamic(h).reshape(B, L, S, S)
        H_post = self.H_post_dynamic(h).reshape(B, L, 1, S)

        H_pre = self.H_pre_static + self.gate * H_pre
        H_res = self.H_res_static + self.gate * H_res
        H_post = self.H_post_static + self.gate * H_post

        H_pre = H_pre.softmax(-1)
        H_res = sinkhorn(H_res, num_iters=self.num_iters, tau=self.tau)
        H_post = H_post.softmax(-1)

        return H_pre, H_res, H_post

    def width_forward(self, h):
        H_pre, H_res, H_post = self.get_weight(h)

        layer_input = torch.einsum("blvs,blsd->blvd", H_pre, h)[..., 0, :]  # [B, L, D]
        res = torch.einsum("blvs,blsd->blvd", H_res, h)  # [B, L, S, D]

        return layer_input, res, H_post

    def depth_forward(self, layer_output, res, H_post):
        mix_layer_output = torch.einsum("blvs,bld->blsd", H_post, layer_output)  # [B, L, S, D]
        return res + mix_layer_output


class PosteriorHead(nn.Module):
    def __init__(self, embed_dim, hidden_dim, num_classes, num_categories, h_dim=0):
        super().__init__()
        self.num_classes = num_classes
        self.h_dim = h_dim
        self.net = nn.Sequential(
            nn.Linear(embed_dim + h_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_classes * num_categories),
        )

    def forward(self, e, h=None):
        """
        e: [B, T, D]
        h: optional [B, T, H]
        out: [B, T, num_categories, num_classes]
        """
        if self.h_dim:
            if h is None:
                raise ValueError("PosteriorHead was configured with h_dim but received no h")
            e = torch.cat([e, h], dim=-1)
        out = self.net(e)
        out = rearrange(out, "b t (num_cate num_clas) -> b t num_cate num_clas", num_clas=self.num_classes)
        return out


class PriorHead(nn.Module):
    def __init__(self, h_dim, hidden_dim, num_classes, num_categories):
        super().__init__()
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Linear(h_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_classes * num_categories),
        )

    def forward(self, h):
        """
        h: [B, T, D]
        out: [B, T, num_categories, num_classes]
        """
        out = self.net(h)
        out = rearrange(out, "b t (num_cate num_clas) -> b t num_cate num_clas", num_clas=self.num_classes)
        return out


class EmbeddingPredictor(nn.Module):
    def __init__(self, h_dim, num_categories, num_classes, embed_dim, hidden_dim):
        super().__init__()
        self.h_dim = h_dim
        self.num_categories = num_categories
        self.num_classes = num_classes
        self.embed_dim = embed_dim

        self.net = nn.Sequential(
            nn.Linear(h_dim + num_categories * num_classes, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.z_only_net = nn.Sequential(
            nn.Linear(num_categories * num_classes, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, h, logits_z):
        """
        h: [B, T, D]
        logits_z: [B, T, Cate, Clas]
        out: [B, T, D_e]
        """

        dist = torch.distributions.Categorical(logits=logits_z)
        probs = dist.probs  # [B, T, Cate, Clas]

        if self.training:
            z_idx = dist.sample()  # [B, T, Cate]
        else:
            z_idx = dist.mode  # [B, T, Cate]

        z_onehot = F.one_hot(z_idx, num_classes=logits_z.shape[-1]).to(probs.dtype)
        z_st = z_onehot + probs - probs.detach()  # straight-through

        z_flat = z_st.flatten(start_dim=-2)  # [B, T, Cate * Clas]

        s = torch.cat([h, z_flat], dim=-1)
        out = self.net(s)
        z_only_out = self.z_only_net(z_flat)
        return out, z_only_out


class FeedForward(nn.Module):
    """FeedForward network used in Transformers"""

    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    """Scaled dot-product attention with causal masking"""

    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head**-0.5
        self.dropout = dropout
        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout)) if project_out else nn.Identity()

    def forward(self, x, causal=True):
        """
        x : (B, T, D)
        """
        x = self.norm(x)
        drop = self.dropout if self.training else 0.0
        qkv = self.to_qkv(x).chunk(3, dim=-1)  # q, k, v: (B, heads, T, dim_head)
        q, k, v = (rearrange(t, "b t (h d) -> b h t d", h=self.heads) for t in qkv)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop, is_causal=causal)
        out = rearrange(out, "b h t d -> b t (h d)")
        return self.to_out(out)


class ConditionalBlock(nn.Module):
    """Transformer block with AdaLN-zero conditioning"""

    def __init__(self, dim, heads, dim_head, mlp_dim, num_streams=4, num_iters=20, tau=1.0, dropout=0.0):
        super().__init__()
        self.attn_mhc = mHC(dim, num_streams=num_streams, num_iters=num_iters, tau=tau)
        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp_mhc = mHC(dim, num_streams=num_streams, num_iters=num_iters, tau=tau)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))

        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)

        layer_input, res, H_post = self.attn_mhc.width_forward(x)
        layer_output = gate_msa * self.attn(modulate(self.norm1(layer_input), shift_msa, scale_msa))
        x = self.attn_mhc.depth_forward(layer_output, res, H_post)

        layer_input, res, H_post = self.mlp_mhc.width_forward(x)
        layer_output = gate_mlp * self.mlp(modulate(self.norm2(layer_input), shift_mlp, scale_mlp))
        x = self.mlp_mhc.depth_forward(layer_output, res, H_post)

        return x


class Block(nn.Module):
    """Standard Transformer block"""

    def __init__(self, dim, heads, dim_head, mlp_dim, num_streams=4, num_iters=20, tau=1.0, dropout=0.0):
        super().__init__()

        self.attn_mhc = mHC(dim, num_streams=num_streams, num_iters=num_iters, tau=tau)
        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp_mhc = mHC(dim, num_streams=num_streams, num_iters=num_iters, tau=tau)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x):
        layer_input, res, H_post = self.attn_mhc.width_forward(x)
        layer_output = self.attn(self.norm1(layer_input))
        x = self.attn_mhc.depth_forward(layer_output, res, H_post)

        layer_input, res, H_post = self.mlp_mhc.width_forward(x)
        layer_output = self.mlp(self.norm2(layer_input))
        x = self.mlp_mhc.depth_forward(layer_output, res, H_post)
        return x


class Transformer(nn.Module):
    """Standard Transformer with support for AdaLN-zero blocks"""

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        depth,
        heads,
        dim_head,
        mlp_dim,
        dropout=0.0,
        block_class=Block,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList([])

        self.input_proj = nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()

        self.cond_proj = nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()

        self.output_proj = nn.Linear(hidden_dim, output_dim) if hidden_dim != output_dim else nn.Identity()

        for _ in range(depth):
            self.layers.append(
                block_class(
                    dim=hidden_dim,
                    heads=heads,
                    dim_head=dim_head,
                    mlp_dim=mlp_dim,
                    dropout=dropout,
                )
            )

    def forward(self, x, c=None):

        if hasattr(self, "input_proj"):
            x = self.input_proj(x)

        if c is not None and hasattr(self, "cond_proj"):
            c = self.cond_proj(c)

        x = repeat(x, "b t d -> b t s d", s=4)
        for block in self.layers:
            x = block(x) if isinstance(block, Block) else block(x, c)
        x = x.mean(-2)
        x = self.norm(x)

        if hasattr(self, "output_proj"):
            x = self.output_proj(x)
        return x


class Embedder(nn.Module):
    def __init__(
        self,
        input_dim=10,
        smoothed_dim=10,
        emb_dim=10,
        mlp_scale=4,
    ):
        super().__init__()
        self.patch_embed = nn.Conv1d(input_dim, smoothed_dim, kernel_size=1, stride=1)
        self.embed = nn.Sequential(
            nn.Linear(smoothed_dim, mlp_scale * emb_dim),
            nn.SiLU(),
            nn.Linear(mlp_scale * emb_dim, emb_dim),
        )

    def forward(self, x):
        """
        x: (B, T, D)
        """
        x = x.float()
        x = x.permute(0, 2, 1)
        x = self.patch_embed(x)
        x = x.permute(0, 2, 1)
        x = self.embed(x)
        return x


class MLP(nn.Module):
    """Simple MLP with optional normalization and activation"""

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim=None,
        norm_fn=nn.LayerNorm,
        act_fn=nn.GELU,
    ):
        super().__init__()
        norm_fn = norm_fn(hidden_dim) if norm_fn is not None else nn.Identity()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            norm_fn,
            act_fn(),
            nn.Linear(hidden_dim, output_dim or input_dim),
        )

    def forward(self, x):
        """
        x: (B*T, D)
        """
        return self.net(x)


class Context(nn.Module):
    """Autoregressive predictor for next-step embedding prediction."""

    def __init__(
        self,
        *,
        num_frames,
        depth,
        heads,
        mlp_dim,
        input_dim,
        hidden_dim,
        output_dim=None,
        dim_head=64,
        dropout=0.0,
        emb_dropout=0.0,
    ):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, input_dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(
            input_dim,
            hidden_dim,
            output_dim or input_dim,
            depth,
            heads,
            dim_head,
            mlp_dim,
            dropout,
            block_class=ConditionalBlock,
        )

    def forward(self, x, c):
        """
        x: (B, T, d)
        c: (B, T, act_dim)
        """
        T = x.size(1)
        x = x + self.pos_embedding[:, :T]
        x = self.dropout(x)
        x = self.transformer(x, c)
        return x
