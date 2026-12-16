from typing import Callable

import torch
from einops import rearrange
from torch import Tensor, nn

from lefi.utils.config import categorical_kl, free_bits_kl


class JEPA(nn.Module):
    def __init__(
        self,
        encoder,
        context,
        post_head,
        prior_head,
        embedding_predictor,
        action_encoder,
        projector,
        pred_proj,
    ):
        super().__init__()
        self.encoder = encoder
        self.context = context
        self.post_head = post_head
        self.prior_head = prior_head
        self.embedding_predictor = embedding_predictor
        self.action_encoder = action_encoder
        self.projector = projector
        self.pred_proj = pred_proj

    def encode(self, info):
        """Encode observations and actions into embeddings.
        info: dict with pixels and action keys
        """

        pixels = info["pixels"].float()
        b = pixels.size(0)
        pixels = rearrange(pixels, "b t ... -> (b t) ...")  # flatten for encoding
        output = self.encoder.forward_features(pixels)
        pixels_emb = output[:, 0]  # cls token
        emb = self.projector(pixels_emb)
        info["emb"] = rearrange(emb, "(b t) d -> b t d", b=b)

        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])

        return info

    def unimix(self, logits, unimix_ratio=0.01):
        n = logits.shape[-1]
        p = torch.softmax(logits, dim=-1)
        uniform = 1 / n
        p = uniform * unimix_ratio + p * (1 - unimix_ratio)
        return torch.log(p)

    def open_loop_loss(
        self,
        emb,
        act_emb,
    ) -> dict[str, torch.Tensor]:
        T = act_emb.shape[-2]
        emb_list = []
        act_list = []

        pred_emb = emb[..., 0:1, :]

        loss = emb.new_tensor(0.0)
        z_only_loss = emb.new_tensor(0.0)

        for i in range(T - 1):
            emb_list.append(pred_emb)
            act_list.append(act_emb[..., i : i + 1, :])
            e = torch.concat(emb_list, -2)
            a = torch.concat(act_list, -2)
            h = self.context(e, a)

            B, Hnp = h.shape[:-1]
            prior = self.prior_head(h)
            pred_emb, z_only_emb = self.embedding_predictor(h, prior)
            pred_emb = rearrange(pred_emb, "b t ... -> (b t) ...")
            pred_emb = self.pred_proj(pred_emb)
            pred_emb = rearrange(pred_emb, "(b t) ... -> b t ...", t=Hnp)

            pred_emb = pred_emb[..., -1:, :]
            z_only_emb = z_only_emb[..., -1:, :]

            loss = loss + (pred_emb - emb[..., i + 1 : i + 2, :]).pow(2).mean() / 2**i
            z_only_loss = z_only_loss + (z_only_emb - emb[..., i + 1 : i + 2, :]).pow(2).mean() / 2**i
        return dict(open_loop_recon_loss=loss, open_loop_z_only_loss=z_only_loss)

    def wm_forward(
        self,
        emb,
        act_emb,
        ctx_len,
        n_preds,
        mse_fn: Callable[[Tensor, Tensor], tuple[Tensor, dict]] | None = None,
    ) -> dict[str, torch.Tensor]:

        ctx_emb = emb[:, :ctx_len]
        ctx_act = act_emb[:, :ctx_len]
        tgt_emb = emb[:, n_preds:]  # [np:H+np]

        h = self.context(ctx_emb, ctx_act)  # [np:H+np]

        post = self.post_head(tgt_emb, h)  # [np:H+np]
        prior = self.prior_head(h)  # [np:H+np]

        B, Hnp = h.shape[:-1]
        pred_emb, z_only_emb = self.embedding_predictor(h, post)  # [np:H+np]
        pred_emb = rearrange(pred_emb, "b t ... -> (b t) ...")
        pred_emb = self.pred_proj(pred_emb)
        pred_emb = rearrange(pred_emb, "(b t) ... -> b t ...", t=Hnp)

        prior_log_prob = self.unimix(prior)  # [np:H+np]
        post_log_prob = self.unimix(post)  # [np:H+np]
        dyn_loss = free_bits_kl(categorical_kl(post_log_prob.detach(), prior_log_prob).sum(-1)).mean()
        rep_loss = free_bits_kl(categorical_kl(post_log_prob, prior_log_prob.detach()).sum(-1)).mean()
        if mse_fn is None:

            def mse_fn(x, y):
                return (x - y).pow(2).mean(), {}

        recon_loss, recon_mse_info = mse_fn(tgt_emb, pred_emb)
        z_only_loss = (tgt_emb - z_only_emb).pow(2).mean()

        open_loop_loss_info = self.open_loop_loss(emb, act_emb)

        recon_mse_info = {f"recon_{k}": v for k, v in recon_mse_info.items()}

        post_dist = torch.distributions.Independent(
            torch.distributions.Categorical(logits=post_log_prob),
            reinterpreted_batch_ndims=1,
        )
        prior_dist = torch.distributions.Independent(
            torch.distributions.Categorical(logits=prior_log_prob),
            reinterpreted_batch_ndims=1,
        )

        post_entropy = post_dist.entropy()
        prior_entropy = prior_dist.entropy()

        result = dict(
            post=post,
            h=h,
            prior=prior,
            pred_emb=pred_emb,
            z_only_emb=z_only_emb,
            dyn_loss=dyn_loss,
            rep_loss=rep_loss,
            recon_loss=recon_loss,
            z_only_loss=z_only_loss,
            post_entropy=post_entropy,
            prior_entropy=prior_entropy,
        )
        result.update(recon_mse_info)
        result.update(open_loop_loss_info)
        return result
