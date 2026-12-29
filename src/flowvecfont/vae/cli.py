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
from flowvecfont.vae.data import TEST_SPLITS, GoogleFontsDataModule
from flowvecfont.vae.lit_module import LitVAE


class VAECLI(LightningCLI):
    def add_arguments_to_parser(self, parser: LightningArgumentParser) -> None:
        parser.link_arguments("data.max_len", "model.max_len")
        parser.link_arguments("data.representation", "model.representation")

    def after_instantiate_classes(self) -> None:
        for logger in self.trainer.loggers:
            if isinstance(logger, (CSVLogger, TensorBoardLogger)):
                _ = logger.version


def main() -> None:
    torch.set_float32_matmul_precision("high")
    VAECLI(
        LitVAE,
        GoogleFontsDataModule,
        seed_everything_default=37414078,
        trainer_defaults={
            "max_steps": 400_000,
            "precision": "bf16-mixed",
            "val_check_interval": 10_000,
            "check_val_every_n_epoch": None,
            "logger": [
                {
                    "class_path": "lightning.pytorch.loggers.CSVLogger",
                    "init_args": {"save_dir": "lightning_logs", "name": "vae"},
                },
                {
                    "class_path": "lightning.pytorch.loggers.TensorBoardLogger",
                    "init_args": {"save_dir": "lightning_logs", "name": "vae"},
                },
            ],
            "callbacks": [
                Evaluation(TEST_SPLITS),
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
                Visualization(TEST_SPLITS),
            ],
        },
        auto_configure_optimizers=False,
    )


if __name__ == "__main__":
    main()
