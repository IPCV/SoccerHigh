import os
import sys
import hydra
import logging
import torch
import warnings
from omegaconf import DictConfig

from lightning.pytorch import Trainer
from lightning.pytorch.core.datamodule import LightningDataModule
from lightning.pytorch import LightningModule

logger = logging.getLogger(__name__)

@hydra.main(
    config_path="configs",
    config_name="test",
    version_base="1.3"
)
def main(config: DictConfig):
    torch.set_float32_matmul_precision('high')

    # Fix seed, if seed everything: fix seed for python, numpy and pytorch
    if config.get("seed"):
        hydra.utils.instantiate(config.seed)
    else:
        warnings.warn("No seed fixed, the results are not reproducible.")
        
    # Assure checkpoint exists
    if not os.path.exists(config.checkpoint):
        print(f"Error: The path '{config.checkpoint}' does not exist. The released checkpoints are on Hugging Face: "
              "huggingface-cli download imva-upf/SoccerHigh --include '*.ckpt' --local-dir weights")
        sys.exit(1)
    else:
        checkpoint_path = config.checkpoint

    # Create trainer
    trainer: Trainer = hydra.utils.instantiate(config.trainer)

    # Create datamodule
    datamodule: LightningDataModule = hydra.utils.instantiate(config.datamodule)

    # Create model
    model: LightningModule = hydra.utils.instantiate(config.model)

    # Log model definition
    logger.info(model)
    
    # Fit the trainer
    trainer.test(model=model, ckpt_path=checkpoint_path, datamodule=datamodule)


if __name__ == "__main__":
    main()