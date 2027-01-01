import torch
from lightning.pytorch.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
    WeightAveraging,
)
from lightning.pytorch.cli import LightningArgumentParser, LightningCLI
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger
from torch.optim.swa_utils import get_ema_multi_avg_fn

from flowvecfont.common.checkpoint import EMAWeightsOnlyModelCheckpoint
from flowvecfont.common.evaluation import Evaluation
from flowvecfont.common.visualization import Visualization
from flowvecfont.flow.cls.data import TEST_SPLITS, GoogleFontsDataModule
from flowvecfont.flow.cls.lit_module import LitFlow

_FIT_RESUME_OVERRIDE_KEYS = (
    "align_loss_weight",
    "align_min_t",
    "align_huber_beta",
    "align_sigma_floor",
    "dropout",
    "lr",
    "weight_decay",
    "lr_schedule",
    "lr_warmup_steps",
    "lr_min_ratio",
)


class FlowCLI(LightningCLI):
    def add_arguments_to_parser(self, parser: LightningArgumentParser) -> None:
        parser.link_arguments(
            "data.num_condition_ids",
            "model.num_fonts",
            apply_on="instantiate",
        )
        parser.link_arguments(
            "data.num_characters",
            "model.num_characters",
            apply_on="instantiate",
        )
        parser.link_arguments(
            "data.num_metrics",
            "model.num_metrics",
            apply_on="instantiate",
        )
        parser.link_arguments(
            "data.metric_names",
            "model.metric_names",
            apply_on="instantiate",
        )
        parser.link_arguments(
            "data.metric_means",
            "model.metric_means",
            apply_on="instantiate",
        )
        parser.link_arguments(
            "data.metric_stds",
            "model.metric_stds",
            apply_on="instantiate",
        )

    def _parse_ckpt_path(self) -> None:
        """Preserve configured loss/LR knobs when resuming ``fit`` from a checkpoint."""
        subcommand = self.config.get("subcommand")
        preserved: dict[str, object] = {}
        if subcommand == "fit":
            model_cfg = self.config[subcommand].get("model")
            if model_cfg is not None:
                preserved = {
                    key: getattr(model_cfg, key)
                    for key in _FIT_RESUME_OVERRIDE_KEYS
                    if hasattr(model_cfg, key)
                }
        super()._parse_ckpt_path()
        if preserved and subcommand == "fit":
            model_cfg = self.config[subcommand].model
            for key, value in preserved.items():
                setattr(model_cfg, key, value)

    def after_instantiate_classes(self) -> None:
        for logger in self.trainer.loggers:
            if isinstance(logger, (CSVLogger, TensorBoardLogger)):
                _ = logger.version


def main() -> None:
    torch.set_float32_matmul_precision("high")
    FlowCLI(
        LitFlow,
        GoogleFontsDataModule,
        seed_everything_default=37414078,
        trainer_defaults={
            "max_steps": 1_000_000,
            "precision": "bf16-mixed",
            "val_check_interval": 2_000,
            "check_val_every_n_epoch": None,
            "logger": [
                {
                    "class_path": "lightning.pytorch.loggers.CSVLogger",
                    "init_args": {
                        "save_dir": "lightning_logs/flow",
                        "name": "cls",
                    },
                },
                {
                    "class_path": "lightning.pytorch.loggers.TensorBoardLogger",
                    "init_args": {
                        "save_dir": "lightning_logs/flow",
                        "name": "cls",
                    },
                },
            ],
            "callbacks": [
                Evaluation(TEST_SPLITS),
                Visualization(TEST_SPLITS),
                WeightAveraging(
                    multi_avg_fn=get_ema_multi_avg_fn(0.9999),
                    use_buffers=False,
                ),
                LearningRateMonitor(logging_interval="step"),
                ModelCheckpoint(
                    every_n_train_steps=10_000,
                    save_top_k=0,
                    save_last=True,
                ),
                EMAWeightsOnlyModelCheckpoint(
                    every_n_train_steps=50_000,
                    save_top_k=-1,
                    save_weights_only=True,
                ),
            ],
        },
        auto_configure_optimizers=False,
    )


if __name__ == "__main__":
    main()
