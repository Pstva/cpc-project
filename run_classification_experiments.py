import os

TRAIN_PATH = "data/data_sampled/train-clean-100"
TRAIN_SPLIT_PATH = "data/for_classification/train_split.txt"
TEST_SPLIT_PATH = "data/for_classification/test_split.txt"
ALIGNED_PHONES = "data/converted_aligned_phones/converted_aligned_phones.txt"
CHECKPOINTS_PATH = "models/classifiers/"
LOGGING_FOLDER = "logs/classifier_logs/"
MAX_EPOCHS = 200
PATIENCE = 10
GPUS = 1
SEED = 42
BS = 64

tasks = ["speaker", "phone"]
lrs = [2e-4]
classifier_layers = [1, 2]


def main():
    # pretrained mode
    features_modes = ["cpc-pretrained"]
    cpc_names = ["mixed_k12"]
    cpc_ckpts = ["models/cpc/mixed_k12_pos-1/cpc_base_epoch=21_val_avg_acc=0.917.ckpt"]
    for i, CPC_CHECKPOINT_PATH in enumerate(cpc_ckpts):
        for TASK in tasks:
            if TASK == "speaker":
                emb_mode = "c_mean"
            else:
                emb_mode = "c"
            for FEATURE_MODE in features_modes:
                for LR in lrs:
                    for class_layers in classifier_layers:
                        cpc_name = cpc_names[i]
                        logging_folder = os.path.join(
                            LOGGING_FOLDER, f"cpc/{cpc_name}/"
                        )
                        model_save_path = os.path.join(
                            CHECKPOINTS_PATH, f"cpc/{cpc_name}/"
                        )
                        print(f"Starting {TASK} task in mode {FEATURE_MODE}, lr={LR}")
                        print()
                        cmd = f"""
                                        python3 -m src.classifier.train_classifiers \
                                            -i {TRAIN_PATH} \
                                            --train-split-path {TRAIN_SPLIT_PATH} \
                                            --test-split-path {TEST_SPLIT_PATH} \
                                            --aligned-phones {ALIGNED_PHONES} \
                                            --checkpoints-path {model_save_path} \
                                            --logging-folder {logging_folder} \
                                            --max-epochs {MAX_EPOCHS} \
                                            --patience {PATIENCE} \
                                            --features-mode {FEATURE_MODE} \
                                            --cpc {CPC_CHECKPOINT_PATH} \
                                            --task {TASK} \
                                            --bs {BS} \
                                            --seed {SEED} \
                                            --gpus {GPUS} \
                                            --class-model-lr {LR} \
                                            --classifier-layers {class_layers} \
                                            --emb-mode {emb_mode}
                                        """

                        print(cmd)
                        os.system(cmd)

    # all baselines - mfcc, cpc-fully, cpc-random on speaker and phone tasks

    features_modes = ["mfcc", "cpc-fully", "cpc-random"]

    for TASK in tasks:
        for FEATURE_MODE in features_modes:
            for LR in lrs:
                for class_layers in classifier_layers:
                    if TASK == "speaker":
                        emb_mode = "c_mean"
                    else:
                        emb_mode = "c"
                    logging_folder = os.path.join(LOGGING_FOLDER, "baselines2/")
                    model_save_path = os.path.join(CHECKPOINTS_PATH, "baselines2/")
                    print(f"Starting {TASK} task in mode {FEATURE_MODE}, lr={LR}")
                    print()
                    cmd = f"""
                            python3 -m src.classifier.train_classifiers \
                                -i {TRAIN_PATH} \
                                --train-split-path {TRAIN_SPLIT_PATH} \
                                --test-split-path {TEST_SPLIT_PATH} \
                                --aligned-phones {ALIGNED_PHONES} \
                                --checkpoints-path {model_save_path} \
                                --logging-folder {logging_folder} \
                                --max-epochs {MAX_EPOCHS} \
                                --patience {PATIENCE} \
                                --features-mode {FEATURE_MODE} \
                                --task {TASK} \
                                --bs {BS} \
                                --seed {SEED} \
                                --gpus {GPUS} \
                                --class-model-lr {LR} \
                                --classifier-layers {class_layers} \
                                --emb-mode {emb_mode}
                            """

                    print(cmd)
                    os.system(cmd)


if __name__ == "__main__":
    main()
