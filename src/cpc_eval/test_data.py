from .data import PhoneLibriDataset, SpeakerLibriDataset, VoxcelebDataset, SHALDataset, SpeechCommandsDataset, SamromurDataset
import hydra
import os
import pandas as pd
from tqdm import tqdm


# загрузка всех частей, проход по всему датасету, длина, проверка лейбла

@hydra.main(
    version_base=None, config_path="../../conf/new_class", config_name="config"
)
def test_shal(args):
    for split in ['train', 'val', 'test']:
        dataset = SHALDataset(args.data.root_path, split)
        for i in range(len(dataset)):
            sig, mask, y = dataset[i]
            assert sig.shape == (1, 160000)
            assert mask.shape == (160000,)
            audio_path = dataset.paths[i]
            assert int(os.path.basename(audio_path).split("_")[0]) - 1 == y


@hydra.main(
    version_base=None, config_path="../../conf/new_class", config_name="config"
)
def test_speechcommands(args):
    label_dicts = []
    for split in ['train', 'val', 'test']:
        dataset = SpeechCommandsDataset(root=args.data.root_path, 
                                        subset=split,
                                        val_split_files=args.data.val_split_files,
                                        test_split_files=args.data.test_split_files,
                                        )
        for i in range(len(dataset)):
            sig, mask, y = dataset[i]
            assert sig.shape == (1, 160000)
            assert mask.shape == (160000,)
            audio_path = dataset.paths[i]
            id2class = {v: k for k, v in dataset.class2id.items()}
            label_dicts.append(dataset.class2id)
            assert os.path.dirname(audio_path) == id2class[y.item()]

    assert label_dicts[0] == label_dicts[1] == label_dicts[2]


@hydra.main(
    version_base=None, config_path="../../conf/new_class", config_name="config"
)
def test_samromur(args):
    metadata = pd.read_csv(args.data.metadata_path, sep='\t')
    subset_dict = {"train": "train",
                   "val": "dev",
                   "test": "test"}
    gender2label = {"male": 0,
                    "female": 1}
    speaker2age = {}
    speaker2gender = {}
    speaker2subset = {}

    for split in ['train', 'val', 'test']:
        
        dataset = SamromurDataset(root=args.data.root_path, 
                                  subset=split,
                                  metadata_path=args.data.metadata_path,
                                  class_task=args.data.class_task
                                )

        for i in tqdm(range(len(dataset)), total=len(dataset)):
            sig, mask, y = dataset[i]
            assert sig.shape == (1, 160000)
            assert mask.shape == (160000,)


        
    pass
if __name__ == "__main__":
    # test_shal()
    # test_speechcommands()
    test_samromur()