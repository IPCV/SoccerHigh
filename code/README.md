# SoccerHigh Baseline Model 💻

This code provides the implementation of the Baseline Model presented in the [paper](https://arxiv.org/pdf/2509.01439).

---

## 📂 Code Structure

The code for the baseline model is organized as follows:

```text
code/
├── augmentations/           
│   ├── mixup.py                          # Mixup augmentation implementation
├── configs/                              # Hydra configuration files
|   ├── datamodules/
│   |   ├── default.yaml
|   ├── datasets/
│   |   ├── default.yaml
|   ├── models/
│   |   ├── default.yaml
|   ├── scripts/
│   |   ├── extract_videomae_features.yaml
|   ├── trainer/
│   |   ├── default.yaml
|   ├── predict.yaml                      # VideoMAEv2-Giant (predict_small.yaml: VideoMAEv2-Small)
|   ├── test.yaml                         # VideoMAEv2-Giant (test_small.yaml: VideoMAEv2-Small)
│   ├── train.yaml                        # VideoMAEv2-Giant (train_small.yaml: VideoMAEv2-Small)
├── datamodules/             
│   ├── datamodule.py                     # Data module handling datasets and dataloaders
├── datasets/                
│   ├── soccernet_games.py                # Handles SoccerNet game-level data
│   ├── soccernet_summarization.py        # Handles video summarization data
│   ├── utils.py                          # Utility functions for dataset processing
├── evaluation/              
│   ├── evaluate.py                       # Compute metrics and summarize model performance
├── inference/               
│   ├── inference.py                      # Key shot selection for inference
│   ├── utils.py                          # Helper functions for inference
├── models/                  
│   ├── classifier.py                     # Baseline model implementation
│   ├── heads.py                          # Model heads definitions
│   ├── videomaev2.py                     # VideoMAEv2 implementation (feature extraction)
├── scripts/                 
│   ├── extract_videomae_features.py      # Script to extract the VideoMAEv2 frames and features from the videos
│   ├── create_trimmed_annotations.py     # Script to create the annotations of the trimmed 224p/720p videos
├── weights/                              # Downloaded from Hugging Face (see Preparation)
│   ├── Baseline_VideoMAEv2-Giant.ckpt    # Baseline checkpoint using the VideoMAEv2 giant backbone 
│   ├── Baseline_VideoMAEv2-Small.ckpt    # Baseline checkpoint using the VideoMAEv2 small backbone       
├── predict.py                            # Inference script
├── test.py                               # Testing script
├── train.py                              # Training script
```

---

## ⚙️ Preparation

Before running the code, set up the environment and the dataset path.

**1. Create the Conda environment**:

We provide an `environment.yml` file (Python 3.12, the packages of `requirements.txt` and ffmpeg) to install all dependencies:

```bash
conda env create -f environment.yml
conda activate soccerhigh
```

Without conda, install the same packages with `pip install -r requirements.txt` (Python 3.12; ffmpeg is only needed for the feature extraction). The [results](../README.md#-results) were measured with older versions (Python 3.10, PyTorch 2.4.1); with these, on CPU, the predicted segments are the same and some metrics differ by 0.0001.

**2. Download the dataset**:

The code requires a folder named `data` inside `code/` (either the dataset itself or a symbolic link to it), with the annotations and the features. Both are on [Hugging Face](https://huggingface.co/datasets/imva-upf/SoccerHigh) (about 22 GB with the two backbones):

```bash
huggingface-cli download imva-upf/SoccerHigh --repo-type dataset --local-dir data
```

To download only the features of one backbone, select them with `--include`, e.g. for VideoMAEv2-Giant:

```bash
huggingface-cli download imva-upf/SoccerHigh --repo-type dataset --local-dir data \
    --include "*.txt" "*.srt" "*.json" "*_HQ_224p_VideoMAEv2_Giant_K710_1408.npy"
```

Use `"*_HQ_224p_VideoMAEv2_SmallFromGiant_K710_384.npy"` for VideoMAEv2-Small. If the dataset is already somewhere else, link it instead:

```bash
ln -s /path/to/your/dataset data
```

**3. Download the checkpoints**:

The released checkpoints are on [Hugging Face](https://huggingface.co/imva-upf/SoccerHigh). Download them into `weights/`, where `test.py` and `predict.py` look for them:

```bash
huggingface-cli download imva-upf/SoccerHigh --include "*.ckpt" --local-dir weights
```

---

## 🚀 Usage

The code is designed using [PyTorch Lightning](https://lightning.ai/) for cleaner training loops and easier scaling.
All configurations are managed using a [Hydra](https://hydra.cc/), making it easy to modify parameters.

### 1. Training

Train the model with the configuration of the released checkpoints:

```bash
python3 train.py                           # VideoMAEv2-Giant (weights/Baseline_VideoMAEv2-Giant.ckpt)
python3 train.py --config-name train_small # VideoMAEv2-Small (weights/Baseline_VideoMAEv2-Small.ckpt)
```

Both use AdamW (lr 5e-5, weight decay 0.05), MixUp (α = β = 0.3), encoder dropout 0.5, batches of 64 windows of 60 s, and early stopping on the validation loss (patience 50, at most 150 epochs). The released Giant checkpoint is the **last** epoch of its run (65, stopped by early stopping); the released Small checkpoint is its best epoch (48). Checkpoints and TensorBoard logs are saved in `lightning_logs/`.

Training is deterministic (`trainer.deterministic: True`): two runs on the same hardware and software give the same weights. The released checkpoints were trained with `benchmark: True` and `deterministic: null`, so a new run will not match them bit by bit.

### 2. Testing/Evaluation

Evaluate the released checkpoints on the test split:

```bash
python3 test.py                          # VideoMAEv2-Giant: weights/Baseline_VideoMAEv2-Giant.ckpt
python3 test.py --config-name test_small # VideoMAEv2-Small: weights/Baseline_VideoMAEv2-Small.ckpt
```

To evaluate another checkpoint, add `checkpoint='path/to/checkpoint.ckpt'` (use the config of its backbone). The results differ from the paper because of a bug fixed in the evaluation: see [Results](../README.md#-results).

### 3. Inference

Run inference on new games:

```bash
python3 predict.py output_path='output.json' datamodule.predict.dataset.game_list='data/games.txt'
python3 predict.py --config-name predict_small output_path='output.json' datamodule.predict.dataset.game_list='data/games.txt'
```

`games.txt` lists one game folder (`<league>/<season>/<game>`) per line, relative to `data/`. Default: `data/test.txt`. To use another checkpoint, add `checkpoint='path/to/checkpoint.ckpt'`.

### 4. Feature extraction

The released features can be recomputed, or extracted for new videos, from the SoccerNet [HQ](https://huggingface.co/datasets/SoccerNet/SoccerNet_raw_HQ) videos (`1_HQ.mkv`, `2_HQ.mkv`) placed in each game folder:

```bash
python3 scripts/extract_videomae_features.py backbone=giant game_list='data/test.txt'
```

For each half, the script:

1. Decodes the video at **2 fps**, resized to 224 px high (`ffmpeg -vf fps=2,scale=-1:224`), into `{half}_HQ_224p/00001.jpg, ...`
2. For every frame `i`, takes the clip of the 16 frames `i-8 ... i+7` (8 s, clamped at the borders), center-crops it to 224×224, normalizes it with the dataset statistics, and keeps the VideoMAEv2 pooled feature. The frames are read with OpenCV for Giant and with PIL for Small, as for the released features (`decoder` in the config). The released Small features were decoded by a PIL built with IJG libjpeg 9; current PIL and OpenCV builds use libjpeg-turbo, which decodes about 0.7% of the pixels differently, so re-extracted Small features differ slightly from the released ones (cosine similarity ≥ 0.999). Giant's features match the released ones.
3. Saves `{half}_HQ_224p_VideoMAEv2_Giant_K710_1408.npy` (`backbone=giant`) or `{half}_HQ_224p_VideoMAEv2_SmallFromGiant_K710_384.npy` (`backbone=small`), with shape `(n_frames, ndim)`.

**Row `i` of the features is second `i / 2` of the HQ video**, the same timeline as the annotations. The trimmed SoccerNet videos (224p, 720p) start `trimmedVideos.{half}.startSecond` seconds later (in `Labels-summary.json`); their annotations are in `{half}_intervals_trimmed.srt` (see the [dataset README](../dataset/README.md#%EF%B8%8F-trimmed-videos-224p-and-720p)).

The VideoMAEv2 weights are downloaded from [OpenGVLab/VideoMAE2](https://huggingface.co/OpenGVLab/VideoMAE2), or given with `checkpoint=/path/to/weights.pth`. Other options, such as `games`, `output_dir`, `device`, `batch_size` and `keep_frames`, are in [`configs/scripts/extract_videomae_features.yaml`](configs/scripts/extract_videomae_features.yaml).

---

## 🔗 Notes

- Make sure the symbolic link `data` points correctly to your dataset.

- All configuration files are in `configs/` for easy experiment management.

- Logs and checkpoints will be saved in the default generated directory `lightning_logs/`.

---

## 📖 Citation

If you use this code for a scientific publication, please reference the original paper:

```bibtex
@inproceedings{10.1145/3728423.3759410,
  author = {D\'{\i}az-Juan, Artur and Ballester, Coloma and Haro, Gloria},
  title = {SoccerHigh: A Benchmark Dataset for Automatic Soccer Video Summarization},
  year = {2025},
  isbn = {9798400711985},
  publisher = {Association for Computing Machinery},
  address = {New York, NY, USA},
  url = {https://doi.org/10.1145/3728423.3759410},
  doi = {10.1145/3728423.3759410},
  booktitle = {Proceedings of the 8th International ACM Workshop on Multimedia Content Analysis in Sports},
  pages = {121–130},
  numpages = {10},
  location = {Dublin, Ireland},
  series = {MMSports '25}
}
```
---

## 🛡️ License

This code is licensed under the MIT license: see [LICENSE](../LICENSE). The model checkpoints, downloaded into `weights/`, are licensed under CC BY-NC-SA 4.0: see [LICENSE-CC-BY-NC-SA-4.0](../LICENSE-CC-BY-NC-SA-4.0).