import argparse
import datetime
import json
import os
import subprocess
import warnings
import soundfile as sf
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import yt_dlp as youtube_dl
from tqdm import tqdm

warnings.filterwarnings("ignore")

def get_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    # Input
    parser.add_argument("--audioset-df-path", type=Path, required=True)
    # Output
    parser.add_argument("--audio-dir", type=Path, required=True)
    # L
    parser.add_argument("--load-label", type=str, required=False, default="/m/09x0r")

    args = parser.parse_args()

    return args


def init_args(args: argparse.Namespace) -> Tuple[Tuple[Path, Path], Tuple[Path]]:
    assert args.audioset_df_path.exists()
    assert args.audioset_df_path.is_file()
    input_ = (args.audioset_df_path,)
    label = args.load_label

    args.audio_dir = args.audio_dir / "wav"
    args.audio_dir.mkdir(parents=True, exist_ok=True)
    output = (args.audio_dir,)
    
    return input_, output, label


if __name__ == "__main__":
    args = get_arguments()
    input_, output, label = init_args(args)
    audioset_df_path, *_ = input_
    audio_dir, *_ = output

    eval_segments = pd.read_csv(audioset_df_path, skiprows=[0, 1, 2], delimiter=", ")
    codec = "wav"
    sample_rate = 48000

    for x in tqdm(eval_segments.values):
        ytid, start_sec, end_sec, label_info = x
        
        if label not in label_info.split(","):
            continue

        try:
            # audiofile_dir = audio_dir / ytid[0:2] / ytid[2:4]
            # audiofile_dir.mkdir(parents=True, exist_ok=True)
            # audiofile_save_path = str(audiofile_dir / f"{ytid}")
            # audiofile_path = Path(f"{audiofile_save_path}.{codec}")

            audiofile_dir = audio_dir / f"{ytid}"
            audiofile_dir.mkdir(parents=True, exist_ok=True)
            audiofile_save_path = str(audiofile_dir / f"{ytid}")
            audiofile_path = Path(f"{audiofile_save_path}.{codec}")

            if audiofile_path.exists():
                continue

            ydl_opts = {
                "format": "bestaudio",  # /best",
                # "audio-quality": 0,
                "quiet": True,
                "no-progress": True,
                # "extract-audio": True,
                # "extractaudio": True,
                "noplaylist": True,
                "nocheckcertificate": True,
                "postprocessors": [
                    {
                        "key": "FFmpegExtractAudio",
                        "preferredcodec": codec,  # "wav",
                        "preferredquality": "192",
                    }
                ],
                "outtmpl": audiofile_save_path,
            }
            with youtube_dl.YoutubeDL(ydl_opts) as ydl:
                url = f"https://www.youtube.com/embed/{ytid}?rel=0&autoplay=1"
                result = ydl.extract_info(url, download=True)

            audio, sr = sf.read(
                audiofile_path,
                start=int(start_sec * sample_rate),
                stop=int(end_sec * sample_rate),
            )
            assert sample_rate == sr, f"wrong sample_rate {sample_rate}!={sr}"
            sf.write(audiofile_path, audio, samplerate=sr, format="WAV")
        except Exception as e:
            print(e)