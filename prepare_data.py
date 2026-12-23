"""Turn the downloaded recordings into spectrograms for the network.

Steps for every recording:
1. load the sound (mono, 22 050 Hz),
2. cut it into 3 s segments (a new segment every 1.5 s),
3. keep the SEGMENTS_PER_RECORDING loudest segments (the bird calls,
   not the silence between them),
4. make a mel spectrogram (a picture of the sound) from each segment.

Then the RECORDINGS are split into train / validation / test sets.
All segments from one recording go to the same set, so the test set
contains only recordings the network has never heard.

Output: data/processed/dataset.npz and example pictures in data/figures/.
"""

import csv
import random
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
FIG_DIR = Path("data/figures")

SAMPLE_RATE = 22050
SEGMENT_S = 3.0
STEP_S = 1.5
SEGMENTS_PER_RECORDING = 10

N_MELS = 64          # height of the picture (frequency bands)
N_FFT = 1024
HOP_LENGTH = 512     # 3 s -> 130 columns (time steps)
FMIN = 300           # ignore wind and traffic below 300 Hz
FMAX = 10000

TRAIN_PART = 0.7     # 70 % of recordings for training
VAL_PART = 0.15      # 15 % for validation, the rest (15 %) for testing
SEED = 42            # fixed seed = the same split every time


def load_recordings():
    """Read metadata.csv and return a list of (file, species, id, recordist)."""
    with open(RAW_DIR / "metadata.csv", encoding="utf-8") as f:
        return [(row["file"], row["species"], row["id"], row["recordist"])
                for row in csv.DictReader(f)]


def loudest_segments(signal):
    """Cut the signal into segments and return the loudest ones."""
    seg_len = int(SEGMENT_S * SAMPLE_RATE)
    step = int(STEP_S * SAMPLE_RATE)

    if len(signal) < seg_len:
        signal = np.pad(signal, (0, seg_len - len(signal)))

    segments = [signal[start:start + seg_len]
                for start in range(0, len(signal) - seg_len + 1, step)]

    # RMS = average loudness of the segment
    loudness = [np.sqrt(np.mean(seg ** 2)) for seg in segments]
    order = np.argsort(loudness)[::-1]
    return [segments[i] for i in order[:SEGMENTS_PER_RECORDING]]


def to_spectrogram(segment):
    """Make a normalised mel spectrogram (N_MELS x time) in decibels."""
    mel = librosa.feature.melspectrogram(
        y=segment, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    # scale to mean 0 and standard deviation 1
    return (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)


def split_recordings(recordings, species_names):
    """Split recordings into train / val / test, separately for each species.

    All recordings of one recordist (author) go to the same set,
    because they are often from the same place, the same day
    and even the same bird.
    """
    rng = random.Random(SEED)
    split = {}
    for species in species_names:
        # recordist -> list of recording ids
        by_author = {}
        for _, sp, rec_id, author in recordings:
            if sp == species:
                by_author.setdefault(author, []).append(rec_id)

        # Targets: e.g. 40 recordings -> 28 train, 6 val, 6 test.
        total = sum(len(ids) for ids in by_author.values())
        n_val = round(total * VAL_PART)
        n_test = round(total * (1 - TRAIN_PART - VAL_PART))
        target = {"train": total - n_val - n_test, "val": n_val, "test": n_test}
        filled = {"train": 0, "val": 0, "test": 0}

        # Biggest authors first (random order among the same size).
        # Each author goes to the set that still misses the most recordings.
        authors = sorted(by_author)
        rng.shuffle(authors)
        authors.sort(key=lambda a: len(by_author[a]), reverse=True)

        for author in authors:
            part = max(filled, key=lambda p: target[p] - filled[p])
            for rec_id in by_author[author]:
                split[rec_id] = part
            filled[part] += len(by_author[author])

        counts = [sum(split[i] == part for ids in by_author.values() for i in ids)
                  for part in ("train", "val", "test")]
        print(f"{species}: {len(authors)} recordists, "
              f"train/val/test = {counts[0]}/{counts[1]}/{counts[2]} recordings")
    return split


def save_examples(examples, species_names):
    """Save one example spectrogram per species (for the presentation)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(species_names), figsize=(4 * len(species_names), 3.5))
    for ax, species in zip(axes, species_names):
        if species not in examples:
            ax.axis("off")
            continue
        librosa.display.specshow(examples[species], sr=SAMPLE_RATE, hop_length=HOP_LENGTH,
                                 x_axis="time", y_axis="mel", fmin=FMIN, fmax=FMAX, ax=ax)
        ax.set_title(species)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "example_spectrograms.png", dpi=120)
    plt.close(fig)


def main():
    recordings = load_recordings()
    species_names = sorted({rec[1] for rec in recordings})
    split = split_recordings(recordings, species_names)

    data = {"train": ([], [], []), "val": ([], [], []), "test": ([], [], [])}
    examples = {}

    for n, (file, species, rec_id, _) in enumerate(recordings, start=1):
        try:
            signal, _ = librosa.load(RAW_DIR / file, sr=SAMPLE_RATE, mono=True)
        except Exception as error:
            print(f"  {file} skipped: {error}")
            continue

        X, y, groups = data[split[rec_id]]
        spectrograms = [to_spectrogram(seg) for seg in loudest_segments(signal)]
        for spec in spectrograms:
            X.append(spec)
            y.append(species_names.index(species))
            groups.append(int(rec_id))

        # the loudest segment of a recording longer than 3 s as an example
        if species not in examples and len(signal) > SEGMENT_S * SAMPLE_RATE:
            examples[species] = spectrograms[0]
        print(f"{n}/{len(recordings)} {file} -> {split[rec_id]}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    arrays = {"classes": np.array(species_names)}
    for part, (X, y, groups) in data.items():
        arrays[f"X_{part}"] = np.array(X, dtype=np.float32)
        arrays[f"y_{part}"] = np.array(y, dtype=np.int64)
        arrays[f"groups_{part}"] = np.array(groups, dtype=np.int64)
        print(f"{part}: {len(X)} spectrograms from "
              f"{len(set(groups))} recordings")
    np.savez_compressed(OUT_DIR / "dataset.npz", **arrays)
    print(f"Saved {OUT_DIR / 'dataset.npz'}, picture size {arrays['X_train'].shape[1:]}")

    save_examples(examples, species_names)
    print(f"Saved {FIG_DIR / 'example_spectrograms.png'}")


if __name__ == "__main__":
    main()