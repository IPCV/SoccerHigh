"""
Extract the VideoMAEv2 features of SoccerHigh, the input of the baseline model.

For each half of each game:
  1. Decode `{half}_HQ.mkv` at 2 fps, resized to 224 px high, into `{half}_HQ_224p/00001.jpg, 00002.jpg, ...`
  2. For every frame i, feed VideoMAEv2 the clip of the 16 frames i-8 ... i+7 (8 s at 2 fps; indices outside the
     half are clamped to its first or last frame), center-cropped to 224x224, and keep its pooled feature
     (`fc_norm` of the mean of the tokens, the classification head removed). The frames are decoded with OpenCV
     for Giant and with PIL for Small, as for the released features: the JPEG decoders give slightly different
     pixels, and Giant's features change noticeably with them. The released Small features were decoded by a PIL
     built with IJG libjpeg 9; current PIL builds use libjpeg-turbo, like OpenCV, so re-extracted Small features
     differ slightly from the released ones (cosine similarity >= 0.999).
  3. Save `{half}_HQ_224p_VideoMAEv2_Giant_K710_1408.npy` (or `..._SmallFromGiant_K710_384.npy`): an array of shape
     (n_frames, ndim) in float32.

Row i of the features is time i / 2 seconds of the video, which for the SoccerNet HQ videos is the timeline of the
SoccerHigh annotations.

Usage, from the code/ folder:
    python3 scripts/extract_videomae_features.py backbone=giant game_list=data/test.txt
    python3 scripts/extract_videomae_features.py backbone=small games='[my_league/my_season/my_game]'
"""
import logging
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import hydra
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from omegaconf import DictConfig
from PIL import Image
from torchvision.transforms import functional as TF
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.videomaev2 import vit_giant_patch14_224, vit_small_patch16_224

logger = logging.getLogger(__name__)

MODELS = {
    'vit_giant_patch14_224': vit_giant_patch14_224,
    'vit_small_patch16_224': vit_small_patch16_224,
}

# Normalization statistics used for the released features (computed on soccer frames, they are not ImageNet's)
MEAN = [0.3802042803125, 0.454685003515625, 0.27615027078125]
STD = [0.17077260234375, 0.18839668390625, 0.1872561677734375]


def extract_frames(video: Path, frames_dir: Path, frame_rate: int, height: int):
    # Decode into a temporary folder first, so an interrupted run never leaves a partial frames folder behind
    tmp_dir = frames_dir.with_name(frames_dir.name + '.tmp')
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True)
    command = [
        'ffmpeg', '-nostdin', '-loglevel', 'error',
        '-i', str(video),
        '-vf', f'fps={frame_rate},scale=-1:{height}',
        str(tmp_dir.joinpath('%05d.jpg'))
    ]
    subprocess.run(command, check=True)
    shutil.rmtree(frames_dir, ignore_errors=True)
    tmp_dir.rename(frames_dir)


def load_frames(frames_dir: Path, crop_size: int, num_workers: int, decoder: str = 'pil') -> torch.Tensor:
    # Sort numerically: frame k (1-based file name) is time (k-1) / frame_rate
    files = sorted(frames_dir.glob('*.jpg'), key=lambda f: int(f.stem))
    if not files:
        raise FileNotFoundError(f'No .jpg frames in {frames_dir}')

    def load(fpath):
        if decoder == 'cv2':
            img = cv2.cvtColor(cv2.imread(str(fpath)), cv2.COLOR_BGR2RGB)
            return TF.center_crop(torch.from_numpy(img).permute(2, 0, 1), crop_size)
        with Image.open(fpath) as img:
            return TF.pil_to_tensor(TF.center_crop(img.convert('RGB'), crop_size))

    # Keep the frames as uint8 (n_frames, 3, crop_size, crop_size): a 52 min half at 2 fps takes about 1 GB
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        return torch.stack(list(executor.map(load, files)))


def clip_indices(n_frames: int, clip_length: int) -> torch.Tensor:
    # Clip of frame i: frames i - clip_length//2 ... i + clip_length//2 - 1, clamped to the frames of the half
    offsets = torch.arange(clip_length) - clip_length // 2
    return (torch.arange(n_frames).unsqueeze(1) + offsets).clamp(0, n_frames - 1)


def build_model(config: DictConfig, device: torch.device) -> torch.nn.Module:
    spec = config.backbones[config.backbone]
    checkpoint = config.checkpoint or hf_hub_download(repo_id='OpenGVLab/VideoMAE2', filename=spec.repo_file)
    logger.info(f'Loading {spec.model} from {checkpoint}')
    model = MODELS[spec.model](pretrained=False, num_classes=710)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['module'])
    # Remove the Kinetics-710 classifier: the output is the pooled feature
    model.head = torch.nn.Identity()
    return model.to(device).eval()


@torch.no_grad()
def extract_features(model, frames: torch.Tensor, config: DictConfig, device: torch.device) -> np.ndarray:
    indices = clip_indices(frames.shape[0], config.clip_length)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1, 1)

    features = []
    for start in tqdm(range(0, indices.shape[0], config.batch_size), desc='Clips', leave=False):
        # (batch, clip_length, 3, H, W) uint8 -> (batch, 3, clip_length, H, W), normalized as ToTensor + Normalize
        clips = frames[indices[start:start + config.batch_size]].to(device)
        clips = clips.permute(0, 2, 1, 3, 4).float().div(255)
        clips = (clips - mean) / std
        features.append(model(clips).float().cpu())

    return torch.cat(features).numpy()


def read_games(config: DictConfig) -> list:
    if config.games:
        return list(config.games)
    with open(config.game_list, 'r') as file:
        return [line.strip() for line in file if line.strip()]


@hydra.main(
    config_path="../configs/scripts",
    config_name="extract_videomae_features",
    version_base="1.3"
)
def main(config: DictConfig):
    if config.backbone not in config.backbones:
        raise ValueError(f'Unknown backbone {config.backbone}, use one of {list(config.backbones.keys())}')
    spec = config.backbones[config.backbone]
    if spec.decoder not in ('cv2', 'pil'):
        raise ValueError(f'Unknown decoder {spec.decoder}, use cv2 or pil')
    device = torch.device(config.device)
    data_dir = Path(config.data_dir)
    games = read_games(config)

    model = None
    failed = []
    for game in tqdm(games, desc='Games'):
        game_dir = data_dir.joinpath(game)
        output_dir = Path(config.output_dir).joinpath(game) if config.output_dir else game_dir

        for half in config.halves:
            output_path = output_dir.joinpath(f'{half}_{spec.filename}')
            if output_path.exists() and not config.overwrite_features:
                logger.info(f'Skipping {output_path}: it already exists')
                continue

            frames_dir = game_dir.joinpath(config.frames_dir.format(half=half))
            created_frames = False
            try:
                # 1. Frames at 2 fps
                has_frames = frames_dir.exists() and any(frames_dir.glob('*.jpg'))
                if config.extract_frames and (config.overwrite_frames or not has_frames):
                    video = game_dir.joinpath(config.video.format(half=half))
                    if not video.exists():
                        raise FileNotFoundError(f'{video} not found')
                    logger.info(f'Extracting frames of {video}')
                    extract_frames(video, frames_dir, config.frame_rate, config.frame_height)
                    created_frames = True
                frames = load_frames(frames_dir, config.crop_size, config.num_workers, spec.decoder)

                # 2. One feature per frame
                if model is None:
                    model = build_model(config, device)
                features = extract_features(model, frames, config, device)
                assert features.shape == (frames.shape[0], spec.ndim), f'Unexpected features shape {features.shape}'

                # 3. Save (through a temporary file, so an interrupted run never leaves a truncated .npy)
                output_dir.mkdir(parents=True, exist_ok=True)
                tmp_path = output_path.with_name(output_path.stem + '.tmp.npy')
                np.save(tmp_path, features)
                tmp_path.replace(output_path)
                logger.info(f'Saved {output_path} {features.shape}')

                if created_frames and not config.keep_frames:
                    shutil.rmtree(frames_dir)

            except (FileNotFoundError, subprocess.CalledProcessError) as error:
                logger.error(f'{game} half {half}: {error}')
                failed.append((game, half))

    if failed:
        logger.error(f'{len(failed)} halves failed: {failed}')


if __name__ == "__main__":
    main()
