# SoccerHigh Dataset ⚽️

SoccerHigh is a benchmark dataset designed for automatic soccer video summarization. It follows the [SoccerNet](https://www.soccer-net.org/) directories structure of `league -> season -> game`. 
For each game, a `Labels-summary.json` file is provided, which extends SoccerNet’s `Labels-v2.json` with new fields tailored to highlight detection and summary generation.

At the dataset root, three split files — `train.txt`, `validation.txt`, and `test.txt` — define the games included in each subset used in the paper.

⚠️ Note: This repository contains only the annotation files. The features have been moved to the Hugging Face page and can be accessed [here](https://huggingface.co/datasets/imva-upf/SoccerHigh).
The annotated timestamps refer to the untrimmed [HQ](https://huggingface.co/datasets/SoccerNet/SoccerNet_raw_HQ) videos from SoccerNet. For the trimmed SoccerNet videos (224p and 720p), use the `{half}_intervals_trimmed.srt` files instead (see [Trimmed videos](#%EF%B8%8F-trimmed-videos-224p-and-720p)).

---

## 📂 Dataset Structure

The dataset is organized hierarchically:

```text
dataset/
├── train.txt
├── validation.txt
├── test.txt
├── <league>/
│   ├── <season>/
│   │   ├── <game>/
│   │   │   ├── 1_HQ_224p_VideoMAEv2_Giant_K710_1408.npy
│   │   │   ├── 1_HQ_224p_VideoMAEv2_SmallFromGiant_K710_384.npy
│   │   │   ├── 1_intervals.srt
│   │   │   ├── 2_HQ_224p_VideoMAEv2_Giant_K710_1408.npy
│   │   │   ├── 2_HQ_224p_VideoMAEv2_SmallFromGiant_K710_384.npy
│   │   │   ├── 2_intervals.srt
│   │   │   ├── Labels-summary.json
```

### 📝 Files per game

- **`1_HQ_224p_VideoMAEv2_Giant_K710_1408.npy`**  
  Frame features from the game's first half, extracted with the [VideoMAEv2-Giant](https://huggingface.co/OpenGVLab/VideoMAE2/tree/main/mae-g) backbone.

- **`1_HQ_224p_VideoMAEv2_SmallFromGiant_K710_384.npy`**  
  Frame features from the game's first half, extracted with the [VideoMAEv2-SmallFromGiant](https://huggingface.co/OpenGVLab/VideoMAE2/tree/main/distill) backbone.

- **`1_intervals.srt`**  
  Annotated temporal segments for the first half in `.srt` format.  

- **`1_intervals_trimmed.srt`**  
  The same segments on the timeline of the trimmed first-half video (`1_224p.mkv`, `1_720p.mkv`).

- **`2_HQ_224p_VideoMAEv2_Giant_K710_1408.npy`**  
  Frame features from the game's second half, extracted with the [VideoMAEv2-Giant](https://huggingface.co/OpenGVLab/VideoMAE2/tree/main/mae-g) backbone.

- **`2_HQ_224p_VideoMAEv2_SmallFromGiant_K710_384.npy`**  
  Frame features from the game's second half, extracted with the [VideoMAEv2-SmallFromGiant](https://huggingface.co/OpenGVLab/VideoMAE2/tree/main/distill) backbone.

- **`2_intervals.srt`**  
  Annotated temporal segments for the second half in `.srt` format.

- **`2_intervals_trimmed.srt`**  
  The same segments on the timeline of the trimmed second-half video (`2_224p.mkv`, `2_720p.mkv`).

- **`Labels-summary.json`**  
  Metadata describing the game (teams, date, score, video URLs, and annotations).

Two first halves have an empty `1_intervals.srt` on purpose, because the summary of these games only shows highlights of the second half: `spain_laliga/2016-2017/2016-11-27 - 22-45 Real Sociedad 1 - 1 Barcelona` and `spain_laliga/2016-2017/2016-12-10 - 22-45 Real Madrid 3 - 2 Dep. La Coruna` (both in the training split).

---

## 🏷️ Labels Metadata

| Key | Description |
|-----|-------------|
| `UrlLocal` | Path of the game directory. |
| `UrlYoutube` | URL to the **official YouTube video** of the game summary. |
| `annotations` | List of annotated segments, each with start and end times (`half - hh:mm:ss.ms`) extracted from SoccerNet `*_HQ.mkv` and a segment ID (see below). |
| `gameHomeTeam` | Name of the home team. |
| `gameAwayTeam` | Name of the away team. |
| `gameDate` | Date and time of the game (`DD/MM/YYYY - HH:MM`). |
| `gameScore` | Final score of the game (`home_score - away_score`). |
| `summaryLength` | Duration of the summary annotations in `mm:ss`. |
| `trimmedVideos` | For each half (`"1"`, `"2"`), where the trimmed SoccerNet video starts in the HQ video (`startSecond`) and its length (`durationSecond`), in seconds, from SoccerNet's `video.ini`. HQ time = trimmed time + `startSecond`. |

---

## ✂️ Trimmed videos (224p and 720p)

The trimmed SoccerNet videos leave out the pre-match and post-match parts of the HQ videos. `{half}_intervals_trimmed.srt` has the segments of `{half}_intervals.srt` shifted by `-startSecond` and clipped to `[0, durationSecond]`; segments entirely outside the trimmed video are dropped. Each segment keeps its `Segment N` label from the HQ annotations. The files are generated with [`code/scripts/create_trimmed_annotations.py`](../code/scripts/create_trimmed_annotations.py).

The trimmed videos don't contain all the highlights: of the 6076 annotated segments, 4562 are kept (211 of them clipped) and 1514 fall entirely outside the trimmed videos. **Results on the trimmed annotations are not comparable to the benchmark results**, which use the HQ annotations. The released features also follow the HQ timeline, so the trimmed annotations need features extracted from the trimmed videos. With the [extraction script](../code/README.md#4-feature-extraction), from the `code/` folder, give the frames and features their own names so they don't clash with the HQ ones:

```bash
python3 scripts/extract_videomae_features.py backbone=giant "video='{half}_224p.mkv'" "frames_dir='{half}_224p_frames'" \
    backbones.giant.filename=224p_VideoMAEv2_Giant_K710_1408.npy
```

Then test with the trimmed annotations and these features:

```bash
python3 test.py datamodule.test.dataset.filename=intervals_trimmed.srt \
    datamodule.test.dataset.preload_features.filename=224p_VideoMAEv2_Giant_K710_1408.npy
```

---

## ⏱️ Annotation Format

The `.srt` files define summary segments:

- **First line**: ignored (temporal index).  
- **Second line**: `start_time --> end_time` with millisecond precision.  
- **Third line**: `Segment <id>` (annotation label).

The segment ID is the position of the segment in the game's summary video (`UrlYoutube`), counted over both halves: segment 1 is the first clip shown in the summary. Summaries mostly follow the match, so IDs usually increase with time, but a summary can show a clip out of order, and in those games the IDs do not follow match time. The same ID is used in the `.srt` files and in `Labels-summary.json`. In each game the IDs run from 1 to the number of segments, except in `france_ligue-1/2016-2017/2016-08-12 - 21-00 Bastia 0 - 1 Paris SG`, which has no segment 12.

### 🧾 Example
Supposing a first half segment:

```text
2
00:09:50,500 --> 00:10:01,000
Segment 3
```

In `JSON`, this becomes:

```json
{
    "id": 3,
    "start": "1 - 00:09:50.500",
    "end": "1 - 00:10:01.000"
}
```
---

## 📖 Citation

If you use this dataset in your research, please cite:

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

This dataset is licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0) license: see [LICENSE-CC-BY-NC-SA-4.0](../LICENSE-CC-BY-NC-SA-4.0).