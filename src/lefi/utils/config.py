import numpy as np
import torch
import torch.distributed as dist
from muon import MuonWithAuxAdam, SingleDeviceMuonWithAuxAdam
from stable_pretraining import data as dt
from torch import Tensor


def create_muon_with_aux_adam(
    params,
    lr: float,
    muon_lr_scale: float = 1.0,
    weight_decay: float = 0.0,
    momentum: float = 0.95,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-10,
    named_params=None,
):
    params = [param for param in params if param.requires_grad]
    names = {id(param): name for name, param in (named_params or [])}
    aux_patterns = (
        "input_embed",
        "pos_embed",
        "patch_embed",
        "token_embedding",
        "word_embedding",
        "norm",
        "action_encoder",
        "input_proj",
        "output_proj",
        "output_head",
        "lm_head",
        "encoder.head",
        "post_head.net.5",
        "prior_head.net.5",
        "embedding_predictor.net.5",
        "embedding_predictor.z_only_net.5",
        "projector.net.3",
        "pred_proj.net.3",
    )
    muon_params = [
        param
        for param in params
        if param.ndim == 2 and not any(pattern in names.get(id(param), "").lower() for pattern in aux_patterns)
    ]
    muon_ids = {id(param) for param in muon_params}
    adam_params = [param for param in params if id(param) not in muon_ids]
    param_groups = [
        {
            "params": adam_params,
            "lr": lr,
            "betas": tuple(betas),
            "eps": eps,
            "weight_decay": weight_decay,
            "use_muon": False,
        },
        {
            "params": muon_params,
            "lr": lr * muon_lr_scale,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "use_muon": True,
        },
    ]
    optimizer = MuonWithAuxAdam if dist.is_initialized() and dist.get_world_size() > 1 else SingleDeviceMuonWithAuxAdam
    return optimizer([group for group in param_groups if group["params"]])


def normalize_weights(weights, n, device, dtype) -> Tensor:
    if weights is None:
        weights = [1.0] * n
    weights = torch.as_tensor(weights, device=device, dtype=dtype)
    return weights / weights.sum().clamp_min(1e-12)


def matryoshka_mse(pred: Tensor, target: Tensor, dims: list[int], weights: list[float] | None = None):
    """
    pred: (B, T, D)
    target: (B, T, D)
    """
    dims = [int(d) for d in dims]
    ws = normalize_weights(weights, len(dims), pred.device, pred.dtype)

    loss = pred.new_tensor(0.0)
    loss_dict = {}

    for d, w in zip(dims, ws):
        l = (pred[..., :d] - target[..., :d]).pow(2).mean()
        loss = loss + w * l
        loss_dict[f"pred_loss_mrl_{d}"] = l

    return loss, loss_dict


def categorical_kl(log_p, log_q):
    return (log_p.exp() * (log_p - log_q)).sum(-1)


def free_bits_kl(kl_per_sample: torch.Tensor, free_nats=1.0):
    """
    kl_per_sample: [B, T] or [N]
    """
    return torch.clamp(kl_per_sample, min=free_nats).mean()


def get_img_preprocessor(source: str, target: str, img_size: int = 224):
    imagenet_stats = dt.dataset_stats.ImageNet
    to_image = dt.transforms.ToImage(**imagenet_stats, source=source, target=target)
    resize = dt.transforms.Resize(img_size, source=source, target=target)
    return dt.transforms.Compose(to_image, resize)


class ZScoreNormalizer:
    """Picklable z-score normalizer — uses a class instead of a closure so it
    survives pickle when DataLoader workers are spawned (required by LanceDataset)."""

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, x):
        return ((x - self.mean) / self.std).float()


def get_column_normalizer(dataset, source: str, target: str):
    """Get normalizer for a specific column in the dataset."""
    col_data = dataset.get_col_data(source)
    data = torch.from_numpy(np.array(col_data))
    data = data[~torch.isnan(data).any(dim=1)]
    mean = data.mean(0, keepdim=True).clone()
    std = data.std(0, keepdim=True).clone()
    return dt.transforms.WrapTorchTransform(ZScoreNormalizer(mean, std), source=source, target=target)
