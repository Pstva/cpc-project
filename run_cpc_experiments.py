import os
import json
from src.cpc.train_cpc import train_model, create_parser
from src.utils import config2args


standard_config_file = 'configs/cpc/standard_config.json'
experiments = [
    {
    "--sampler-type": "mixed-speaker", 
    "--encoder": "ResnetEncoder",
    "--checkpoints-path": "models/cpc/mixed_k12_pos-1",
    "--logging-folder" : "logs/cpc_logs/mixed_k12_pos-1"\
    }, 
    {
    "--sampler-type": "same-speaker", 
    "--encoder": "ResnetEncoder",
    "--checkpoints-path": "models/cpc/same_k12_pos-1",
    "--logging-folder" : "logs/cpc_logs/same_k12_pos-1"
    }
]


# TODO: CPCEncoder, mixed-k12, same-k12
# ResnetEncoder, same-k12

def main():
    for experiment in experiments:
        # load congif for experiment
        config = json.load(open(standard_config_file, "r"))
        config.update(experiment)
        # save it to the logging folder
        json.dump(config, open(os.path.join(experiment["logging_folder"], 'config.json'), 'a'))
        # run experiment
        parser = create_parser()
        args = parser.parse_args(config2args(config))
        train_model(args)


if __name__ == "__main__":
    main()
