"""
Create the SoccerHigh annotations on the timeline of the trimmed SoccerNet videos (224p and 720p).

The annotations in `{half}_intervals.srt` and `Labels-summary.json` refer to the untrimmed HQ videos. The trimmed
videos start `startSecond` seconds into the HQ half and last `durationSecond` seconds, as given for each half by the
`trimmedVideos` field of `Labels-summary.json` (the values of SoccerNet's `video.ini`).

For each half of each game, this script writes `{half}_intervals_trimmed.srt`: every segment of `{half}_intervals.srt`
shifted by -startSecond and clipped to [0, durationSecond]; segments entirely outside the trimmed video are dropped.
Each segment keeps its "Segment N" text, so it can be traced back to the HQ annotations, and the file keeps the BOM
and line endings of its source.

With --soccernet_dir, it first (re)writes `trimmedVideos` in every `Labels-summary.json` from the `video.ini` files
of a SoccerNet copy, leaving the rest of the file unchanged.

Usage, from the code/ folder:
    python3 scripts/create_trimmed_annotations.py --dataset_dir ../dataset
    python3 scripts/create_trimmed_annotations.py --dataset_dir ../dataset --soccernet_dir /datasets/soccernet
"""
import argparse
import configparser
import json
import re
from pathlib import Path

TIME = re.compile(r'(\d+):(\d\d):(\d\d),(\d{3})')
SPLITS = ('train.txt', 'validation.txt', 'test.txt')


def to_ms(timestamp):
    h, m, s, ms = map(int, TIME.fullmatch(timestamp).groups())
    return ((h * 60 + m) * 60 + s) * 1000 + ms


def to_timestamp(ms):
    s, ms = divmod(ms, 1000)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f'{h:02d}:{m:02d}:{s:02d},{ms:03d}'


def read_games(dataset_dir):
    games = []
    for split in SPLITS:
        games += [line.strip() for line in (dataset_dir / split).read_text().splitlines() if line.strip()]
    return games


def write_trimmed_videos(game_dir, video_ini):
    """Add or replace the trimmedVideos field of Labels-summary.json with the values of video.ini."""
    config = configparser.ConfigParser()
    config.read(video_ini)
    labels_path = game_dir / 'Labels-summary.json'
    labels = json.loads(labels_path.read_text(encoding='utf-8'))
    labels['trimmedVideos'] = {
        half: {
            'startSecond': float(config[f'{half}_HQ.mkv']['start_time_second']),
            'durationSecond': float(config[f'{half}_HQ.mkv']['duration_second']),
        }
        for half in ('1', '2')
    }
    # Same formatting as the released files
    labels_path.write_text(json.dumps(labels, indent=2, ensure_ascii=True), encoding='utf-8')


def trim_srt(source, target, start_second, duration_second):
    """Write the segments of `source` shifted and clipped to the trimmed video. Returns (kept, clipped, dropped)."""
    raw = source.read_bytes()
    bom = raw.startswith(b'\xef\xbb\xbf')
    text = raw.decode('utf-8-sig')
    newline = '\r\n' if '\r\n' in text else '\n'
    offset, duration = round(start_second * 1000), round(duration_second * 1000)

    blocks, clipped, dropped = [], 0, 0
    for block in text.replace('\r\n', '\n').strip().split('\n\n'):
        if not block:
            continue
        _, times, label = block.split('\n')
        start, end = (to_ms(t.strip()) - offset for t in times.split('-->'))
        new_start, new_end = max(start, 0), min(end, duration)
        if new_end <= new_start:
            dropped += 1
            continue
        clipped += (new_start, new_end) != (start, end)
        blocks.append(f'{len(blocks) + 1}\n{to_timestamp(new_start)} --> {to_timestamp(new_end)}\n{label}\n')

    out = '\n'.join(blocks).replace('\n', newline)
    target.write_bytes(('\ufeff' if bom else '').encode('utf-8') + out.encode('utf-8'))
    return len(blocks), clipped, dropped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset_dir', type=Path, required=True, help='SoccerHigh dataset folder (with train.txt)')
    parser.add_argument('--soccernet_dir', type=Path, help='SoccerNet folder with the video.ini files (optional)')
    args = parser.parse_args()

    totals = [0, 0, 0]
    for game in read_games(args.dataset_dir):
        game_dir = args.dataset_dir / game
        if args.soccernet_dir:
            write_trimmed_videos(game_dir, args.soccernet_dir / game / 'video.ini')
        trimmed = json.loads((game_dir / 'Labels-summary.json').read_text(encoding='utf-8'))['trimmedVideos']
        for half in ('1', '2'):
            counts = trim_srt(game_dir / f'{half}_intervals.srt', game_dir / f'{half}_intervals_trimmed.srt',
                              trimmed[half]['startSecond'], trimmed[half]['durationSecond'])
            totals = [t + c for t, c in zip(totals, counts)]
    print(f'Segments kept: {totals[0]} (clipped: {totals[1]}), dropped: {totals[2]}')


if __name__ == '__main__':
    main()
