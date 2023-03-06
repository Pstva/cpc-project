import os
import json
from src.classifier.train_classifiers import train_model, create_parser
from src.utils import config2args

# TODO: check cpc-facebook

def make_baseline_configs(root_ckpt_path='models/classifiers/', root_log_path='logs/classifiers/'):
    features_modes = ["cpc-facebook", "mfcc",  "cpc-fully", "cpc-random" ]
    tasks = ['speaker', 'phone']
    class_layers = [1, 2]
    avg_over_time = [0, 1]
    emb_modes = ["c", "z"]

    baseline_experiments = []
    for features_mode in features_modes:
        for task in tasks:
            for class_layer in class_layers:
                for emb_mode in emb_modes:
                    for avg_over in avg_over_time:
                        # for phone only avg_over=0 is valid
                        if avg_over == 1 and task == 'phone':
                            continue
                        # emb_mode do not affect mfcc
                        if emb_mode == 'z' and features_mode == 'mfcc':
                            continue
                        exp_folder = f"{features_mode}_{task}_layers={class_layer}_emb={emb_mode}_avg={avg_over}"
                        ckpt_path = os.path.join(root_ckpt_path, "baseline", exp_folder)
                        logging_path = os.path.join(root_log_path, "baseline", exp_folder)
                        add_config = {
                            "--features-mode": features_mode, 
                            "--task": task, 
                            "--classifier-layers": class_layer,
                            "--avg-over-time" : avg_over,
                            "--emb-mode": emb_mode,
                            "--checkpoints-path" : ckpt_path,
                            "--logging-folder" : logging_path,
                        }
                        if features_mode == 'cpc-facebook':
                            add_config.update({
                                "--cpc-checkpoint-path" : "data/libri-light-data/cpc_600h.ckpt"
                            })
                        baseline_experiments.append(add_config)

    return baseline_experiments


def make_full_cpc_configs(models: dict[str, str], root_ckpt_path='models/classifiers/', root_log_path='logs/classifiers/'):
    tasks = ['speaker', 'phone']
    class_layers = [1, 2]
    avg_over_time = [0, 1]
    emb_modes = ["c", "z"]

    cpc_experiments = []
    for model_name, model_path in models.items():
        for task in tasks:
            for class_layer in class_layers:
                for emb_mode in emb_modes:
                    for avg_over in avg_over_time:
                        # for phone only avg_over=0 is valid
                        if avg_over == 1 and task == 'phone':
                            continue
                        exp_folder = f"cpc-pretrained_{model_name}_{task}_layers={class_layer}_emb={emb_mode}_avg={avg_over}"
                        ckpt_path = os.path.join(root_ckpt_path, "cpc", exp_folder)
                        logging_path = os.path.join(root_log_path, "cpc", exp_folder)
                        add_config = {
                            "--features-mode": "cpc-pretrained", 
                            "--task": task, 
                            "--classifier-layers": class_layer,
                            "--avg-over-time" : avg_over,
                            "--emb-mode": emb_mode,
                            "--checkpoints-path" : ckpt_path,
                            "--logging-folder" : logging_path,
                            "--cpc-checkpoint-path" : model_path
                        }
                        cpc_experiments.append(add_config)


    return cpc_experiments



def make_short_cpc_configs(models: dict[str, str], root_ckpt_path='models/classifiers/', root_log_path='logs/classifiers/'):
    tasks = ['speaker', 'phone']
    class_layer = 1 #??
    avg_over_time = [0, 1] #??
    emb_mode = "c" #??

    cpc_experiments = []
    for model_name, model_path in models.items():
        for task in tasks:
            for avg_over in avg_over_time:
                    exp_folder = f"cpc-pretrained_{model_name}_{task}_avg={avg_over}"
                    ckpt_path = os.path.join(root_ckpt_path, "cpc", exp_folder)
                    logging_path = os.path.join(root_log_path, "cpc", exp_folder)
                    add_config = {
                            "--feature-mode": "cpc-pretrained", 
                            "--task": task, 
                            "--classifier-layers": class_layer,
                            "--avg-over-time" : avg_over,
                            "--emb-mode": emb_mode,
                            "--checkpoints-path" : ckpt_path,
                            "--logging-folder" : logging_path,
                            "--cpc-checkpoint-path" : model_path
                        }
                    cpc_experiments.append(add_config)
                    # for phone only avg_over=0 is valid
                    if avg_over == 0 and task == 'phone':
                        continue

    return cpc_experiments


def run(experiments):
    standard_config_file = 'configs/classification/standard_config.json'
    for experiment in experiments:
        # load config for experiment
        config = json.load(open(standard_config_file, "r"))
        config.update(experiment)

        # run experiment
        parser = create_parser()
        print(config2args(config))
        args = parser.parse_args(config2args(config))

        train_model(args)
        # save it to the logging folder
        json.dump(config, open(os.path.join(experiment["--logging-folder"], 'config.json'), 'a'))


def main():
    # baseline experiments (all modes, all tasks)
    baseline_configs = make_baseline_configs()
    run(baseline_configs)

    # # cpc resnet small experiments (with ResnetEncoder)
    # models = {"mixed_k12_pos-1" : "models/cpc/mixed_k12_pos-1/cpc_base_epoch=19_val_avg_acc=0.917.ckpt",
    #           "same_k12_pos-1": "models/cpc/same_k12_pos-1/cpc_base_epoch=20_val_avg_acc=0.921.ckpt"}
    # configs = make_full_cpc_configs(models)
    # run(configs)

    # # cpc resnet big experiments (with BigResNetEncoder)
    # models = {"" : ""}
    # configs = make_full_cpc_configs(models)
    # run(configs)

    # todo: ? ablation with encoder (with CPCEncoder)
    # make_short_cpc_configs

    # todo: ? ablation with K, samplers
    # make_short_cpc_configs


if __name__ == "__main__":
    main()
