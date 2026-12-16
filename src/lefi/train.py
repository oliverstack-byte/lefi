import os
from functools import partial
from operator import add
from pathlib import Path
from typing import cast

import hydra
import lejepa
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf, open_dict
from torch import Tensor

from lefi.models.jepa import JEPA
from lefi.utils.config import (
    create_muon_with_aux_adam,
    get_column_normalizer,
    get_img_preprocessor,
    matryoshka_mse,
)

_CONFIG_DIR = str(Path(__file__).resolve().parent / "configs")


def build_dataloader_kwargs(loader_cfg):
    kwargs = dict(loader_cfg)
    if kwargs.get("num_workers", 0) > 0:
        kwargs["multiprocessing_context"] = "spawn"
    else:
        kwargs.pop("prefetch_factor", None)
        kwargs["persistent_workers"] = False
    return kwargs


def mse(pred: Tensor, target: Tensor):
    result = (pred - target).pow(2).mean()
    return result, {"pred_loss": result}


def lejepa_forward(self, batch, stage, cfg):
    """encode observations, predict next states, compute losses."""
    model: JEPA = cast(JEPA, self.model)

    ctx_len = cfg.history_size
    n_preds = cfg.num_preds
    lambd = cfg.loss.sigreg.weight
    beta_dyn = cfg.loss.wm.beta_dyn
    beta_rep = cfg.loss.wm.beta_rep
    beta_z_only = cfg.loss.wm.get("beta_z_only", 0.0)

    mrl_dims = list(cfg.mrl.dims)
    mrl_weights = list(cfg.mrl.weights)
    mrl_enable = cfg.mrl.enable
    enable_z_only = cfg.loss.wm.enable_z_only

    # Replace NaN values with 0 (occurs at sequence boundaries)
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    output = model.encode(batch)

    emb = output["emb"]  # (B, T, D)
    act_emb = output["act_emb"]

    forward_output = model.wm_forward(
        emb,
        act_emb,
        ctx_len,
        n_preds,
        mse_fn=partial(matryoshka_mse, dims=mrl_dims, weights=mrl_weights) if mrl_enable else mse,
    )
    post_entropy = forward_output["post_entropy"]
    prior_entropy = forward_output["prior_entropy"]

    for k, v in forward_output.items():
        if "loss" in k:
            output[k] = v
    output["sigreg_loss"] = self.sigreg(emb.transpose(0, 1))
    output["loss"] = (
        output["recon_loss"]
        + output["open_loop_recon_loss"]
        + (beta_z_only * output["open_loop_z_only_loss"] if enable_z_only else 0)
        + (beta_z_only * output["z_only_loss"] if enable_z_only else 0)
        + beta_dyn * output["dyn_loss"]
        + beta_rep * output["rep_loss"]
        + lambd * output["sigreg_loss"]
    )

    log_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    log_dict[f"{stage}/post_entropy"] = post_entropy.mean().detach()
    log_dict[f"{stage}/prior_entropy"] = prior_entropy.mean().detach()
    log_dict[f"{stage}/beta_rep"] = torch.as_tensor(beta_rep, device=emb.device)

    self.log_dict(log_dict, on_step=True, sync_dist=True)
    return output


@hydra.main(version_base=None, config_path=_CONFIG_DIR, config_name="train")
def run(cfg):
    # Seed model initialization as well as the split and dataloader generator.
    pl.seed_everything(int(cfg.seed), workers=True)

    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset_name = dataset_cfg.pop("name")
    cache_dir = os.environ.get("LOCAL_DATASET_DIR", None)
    dataset = swm.data.load_dataset(dataset_name, transform=None, cache_dir=cache_dir, **dataset_cfg)
    transforms = [get_img_preprocessor(source="pixels", target="pixels", img_size=cfg.img_size)]

    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith("pixels"):
                continue
            normalizer = get_column_normalizer(dataset, col, col)
            transforms.append(normalizer)

        cfg.model.action_encoder.input_dim = cfg.data.dataset.frameskip * dataset.get_dim("action")

    transform = spt.data.transforms.Compose(*transforms)
    dataset.transform = transform

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = spt.data.random_split(
        dataset, lengths=[cfg.train_split, 1 - cfg.train_split], generator=rnd_gen
    )

    loader_kwargs = build_dataloader_kwargs(cfg.loader)
    train = torch.utils.data.DataLoader(train_set, **loader_kwargs, shuffle=True, drop_last=True, generator=rnd_gen)
    val = torch.utils.data.DataLoader(val_set, **loader_kwargs, shuffle=False, drop_last=False)

    world_model = hydra.utils.instantiate(cfg.model)
    sigreg = lejepa.multivariate.slicing.SlicingUnivariateTest(
        lejepa.univariate.EppsPulley(
            n_points=cfg.loss.sigreg.kwargs.knots,
        ),
        cfg.loss.sigreg.kwargs.num_proj,
    )

    optimizers = {
        "model_opt": {
            "modules": "model",
            "optimizer": partial(
                create_muon_with_aux_adam,
                named_params=list(world_model.named_parameters()),
                **dict(cfg.optimizer),
            ),
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
            "interval": "epoch",
        },
    }

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = spt.Module(
        model=world_model,
        sigreg=sigreg,
        forward=partial(lejepa_forward, cfg=cfg),
        optim=optimizers,
    )

    run_dir = Path(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)
    trainer = pl.Trainer(
        **cfg.trainer,
        default_root_dir=run_dir,
        logger=pl.pytorch.loggers.CSVLogger(str(run_dir), name="metrics"),
        callbacks=[pl.pytorch.callbacks.ModelCheckpoint(
            dirpath=run_dir / "checkpoints", filename="epoch-{epoch:02d}",
            auto_insert_metric_name=False, save_last=True, save_top_k=-1,
        )],
        num_sanity_val_steps=1,
    )
    if trainer.is_global_zero:
        OmegaConf.save(cfg, run_dir / "config.yaml", resolve=True)
    trainer.fit(world_model, datamodule=data_module, ckpt_path=cfg.resume_from)


def main():
    OmegaConf.register_new_resolver("add", add, replace=True)
    run()


if __name__ == "__main__":
    main()
