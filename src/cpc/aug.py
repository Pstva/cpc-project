"""
Transformartions for audio augmentation
"""
import numpy as np
import torch
import torchaudio
import os
import glob
from torch.nn import functional as F
import math
import scipy.io


class ComposeTransform:
    """
    Compose transformations to one transform
    """

    def __init__(self, transforms: list[callable]):
        """
        :param transforms: list of transformations - callable objects that take audio and return transformed one
        """
        self.transforms = transforms

    def __call__(self, audio_data: torch.tensor) -> torch.tensor:
        """
        :param audio_data: signal of shape [B, N]
            where
                B - batch size
                N - length of the signal

        :return : transformed audio
        """
        for t in self.transforms:
            audio_data = t(audio_data)
        return audio_data


class MusanDataset:
    def __init__(self, root_path, subset="noise"):
        """
        :param root_path: path to the MUSAN dataset root folder
        :param subset: name of the subset, available: {"noise"}
        """
        self.root = os.path.join(root_path, subset)
        self.audio_paths = glob.glob(f"{self.root}/*/*.wav")

    def __len__(self) -> int:
        return len(self.audio_paths)

    def __getitem__(self, item: int) -> torch.tensor:
        _, sig = scipy.io.wavfile.read(self.audio_paths[item])
        sig = torch.from_numpy(sig).view(1, -1)
        return sig


## Adding noise
class RandomMusanNoise:
    """
    Class for creating transform that adds random moise from MUSAN dataset
    """

    def __init__(
        self,
        noise_dir: str,
        noise_subset: str = "noise",
        min_snr_db: int = 0,
        max_snr_db: int = 30,
        sample_rate: int = 16000,
    ):
        """
        :param noise_dir: path to the MUSAN dataset root folder
        :param noise_subset:  name of the MUSAN subset, available: {"noise"}
        :param min_snr_db: minimum value of SNR (signal-noise-ratio in db)
        :param max_snr_db: maximum value of SNR (signal-noise-ratio in db)
        :param sample_rate: sample rate of the audio for transformation
        """
        self.sample_rate = sample_rate
        self.min_snr_db = min_snr_db
        self.max_snr_db = max_snr_db
        self.dataset = MusanDataset(noise_dir, noise_subset)

    def __get_random_noise(self, length: int, sample_rate: int) -> torch.tensor:
        """
        :param length: desired length of noise audio
        :param sample_rate: desired sample rate of noise audio

        Returns random noise of specified length and sample rate
        """
        noise_ind = np.random.randint(0, len(self.dataset))
        sig_path = self.dataset.audio_paths[noise_ind]

        effects = [
            ["remix", "1"],  # convert to mono
            ["rate", str(sample_rate)],  # resample
        ]
        sig, _ = torchaudio.sox_effects.apply_effects_file(
            sig_path, effects, normalize=True
        )
        sig = sig.view(-1, sig.shape[-1])

        if sig.size(1) > length:
            sig = sig[:, :length]
        if sig.size(1) < length:
            sig = F.pad(sig, (0, length - sig.size(1)))
        return sig

    def __call__(self, audio: torch.tensor) -> torch.tensor:
        """
        :param audio: audio for transformation of the shape [B, N]
            where
                B - batch size
                N - length of the signal

        Returns audio of the same shape with added random noise
        """
        snr_db = np.random.randint(self.min_snr_db, self.max_snr_db)
        length = audio.shape[-1]
        noise = self.__get_random_noise(length, self.sample_rate)

        snr = math.exp(snr_db / 10)
        audio_power = audio.norm(p=2)
        noise_power = noise.norm(p=2)
        scale = snr * noise_power / audio_power

        return (scale * audio + noise) / 2


class RandomPitchShift:
    """
    Class for creating transform that adds random pitch shift
    """

    def __init__(
        self, min_shift: int = -300, max_shift: int = 300, sample_rate: int = 16000
    ) -> None:
        """
        :param min_shift: mimimum value of pitch shift, an integer value measured by 1/100 of a tone)
        :param max_shift: maximum value of pitch shift
        :param sample_rate: sample rate of the audio for transformation
        """
        self.min_shift = min_shift
        self.max_shift = max_shift
        self.sample_rate = sample_rate
        assert (
            self.max_shift >= self.min_shift
        ), "PitchShift init: min value should be less or equal to max value, given {self.min_shift} > {self.max_shift}"

    def __call__(self, audio: torch.tensor) -> torch.tensor:
        """
        :param audio: audio for transformation of the shape [B, N]
            where
                B - batch size
                N - length of the signal

        Returns audio of the same shape with random pitch shift
        """
        shift = np.random.randint(self.min_shift, self.max_shift + 1)
        effects = [["pitch", str(shift)], ["rate", str(self.sample_rate)]]

        waveform2, sr = torchaudio.sox_effects.apply_effects_tensor(
            audio, self.sample_rate, effects
        )
        ## assert that the length of waveform did not change
        assert sr == self.sample_rate
        pitched_length = waveform2.shape[-1]
        length = audio.shape[-1]

        waveform2 = waveform2.view(-1, pitched_length)
        if pitched_length > length:
            waveform2 = waveform2[:, :-length]
        elif pitched_length < length:
            waveform2 = F.pad(waveform2, (0, length - pitched_length))
        return waveform2


## Reverb
class RandomReverb:
    """
    Class for creating transform that adds random reverb
    """

    def __init__(
        self,
        min_room_scale: int = 0,
        max_room_scale: int = 100,
        sample_rate: int = 16000,
    ) -> None:
        """
        :param min_room_scale: minimum value of room-scale
        :param max_room_scale: maximum value of room-scale
        :param sample_rate: sample rate of the audio for transformation
        """
        self.min_room_scale = min_room_scale
        self.max_room_scale = max_room_scale
        self.sample_rate = sample_rate

    def __call__(self, audio: torch.tensor) -> torch.tensor:
        """
        :param audio: audio for transformation of the shape [B, N]
            where
                B - batch size
                N - length of the signal

        Returns audio of the same shape with random reverb added
        """
        room_scale = np.random.randint(self.min_room_scale, self.max_room_scale + 1)

        effects = [["reverb", str(50), str(50), str(room_scale)]]
        waveform2, _ = torchaudio.sox_effects.apply_effects_tensor(
            audio, self.sample_rate, effects
        )
        return torch.mean(waveform2, dim=0).unsqueeze(0)


class AudioAug:
    """
    Class for composing different audio transformations
    """

    def __init__(
        self,
        prob: float,
        augs: dict[str, dict[str, any]],
        sample_rate: int = 16000,
        x_size: int = 20480,
    ) -> None:
        """
        :param prob: probability of performing augmentation
        :param augs: augmentations dict([name of aug]: [dictionary with aug arguments and their values])
        :param sample_rate: sample rate of the audio for transformation
        :param x_size: length of the audios
        """
        transforms_list = []
        self.sample_rate = sample_rate

        for aug, aug_args in augs.items():
            if aug == "pitch":
                t = RandomPitchShift(sample_rate=sample_rate, **aug_args)
            elif aug == "add":
                t = RandomMusanNoise(sample_rate=sample_rate, **aug_args)
            elif aug == "reverb":
                t = RandomReverb(sample_rate=sample_rate, **aug_args)
            else:
                raise ValueError(f"unknown augmentation mode: {aug}")
            transforms_list.append(t)

        self.transform = ComposeTransform(transforms_list)
        self.x_size = x_size
        self.prob = prob

    def __call__(self, x: torch.tensor) -> torch.tensor:
        """
        :param x: audio for augmentation of the shape [B, N]
            where
                B - batch size
                N - length of the signal

        returns audio of the same shape augmented with probability self.prob
        """
        aug_prob = np.random.uniform(0, 1)
        if aug_prob >= self.prob:
            return x.clone()

        y = self.transform(x)

        if torch.isnan(y).any() or torch.isinf(y).any():
            return x.clone()
        if y.size(1) > x.size(1):
            y = y[:, : x.size(1)]
        if y.size(1) < x.size(1):
            y = F.pad(y, (0, x.size(1) - y.size(1)))

        return y
