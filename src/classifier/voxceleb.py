from torchaudio.datasets import VoxCeleb1Identification
from torchaudio.transforms import Resample
from typing import Union
from pathlib import Path
import torch
import torch.nn.functional as F


class VoxCelebDataset(VoxCeleb1Identification):
    def __init__(
        self,
        data_path: Union[str, Path],
        subset: str = "train",
        meta_url: str = "https://www.robots.ox.ac.uk/~vgg/data/voxceleb/meta/iden_split.txt",
        download: bool = False,
        audio_len: int = 132000,
        sample_rate: int = 16000,
    ):
        super().__init__(
            root=data_path, subset=subset, meta_url=meta_url, download=download
        )
        self.audio_len = audio_len
        self.sample_rate = sample_rate

    def _get_avg_len(self):
        total = 0
        count = 0
        for i in range(len(self)):
            sig, sr, speaker, _ = super().__getitem__(i)
            # resampling if needed
            if sr != self.sample_rate:
                t = Resample(sr, self.sample_rate)
                sig = t(sig)

            total += sig.shape[-1]
            count += 1
        return total / count

    def __getitem__(self, item: int) -> tuple[torch.tensor, int, int, str]:
        sig, sr, speaker, _ = super().__getitem__(item)
        # resampling if needed
        if sr != self.sample_rate:
            t = Resample(sr, self.sample_rate)
            sig = t(sig)
        # cropping or padding
        sig = sig.reshape(-1, sig.shape[-1])[:, : self.audio_len]
        if sig.shape[-1] < self.audio_len:
            sig = F.pad(sig, (0, self.audio_len - sig.shape[-1]))

        return sig, torch.tensor(speaker - 1, dtype=torch.long)


if __name__ == "__main__":
    dataset = VoxCelebDataset(
        "/workspaces/diploma_repo/data/voxceleb1ident/", "train", download=False
    )
    print(dataset._get_avg_len())
