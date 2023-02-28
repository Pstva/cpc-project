import os

sampler_types = ["mixed-speaker"]  # ['mixed-speaker', 'same-speaker']
Ks = [12]
n_pos_num = [-1]  # all windows in a batch are positive examples
ENCODER = "ResnetEncoder"
RNN = "GRU"
DECODER = "Linear"


EPOCHS = 200
PATIENCE = 20


def main():
    for sampler_type in sampler_types:
        for k in Ks:
            for n_pos in n_pos_num:
                if sampler_type == "mixed-speaker":
                    ckpt_to_save = f"mixed_k{k}_pos{n_pos}"
                else:
                    ckpt_to_save = f"same_k{k}_pos{n_pos}"

                cmd = f"""python3 -m src.cpc.train_cpc \
                    -i data/data_sampled/train-clean-100 \
                    -v data/data_sampled/dev-clean \
                    --checkpoints-path models/cpc/{ckpt_to_save} \
                    --model-type cpc_base_model \
                    --model-name cpc_base \
                    --logging-folder logs/cpc_logs/{ckpt_to_save} \
                    --sampler-include-current \
                    --sampler-type {sampler_type} \
                    --max-epochs {EPOCHS} \
                    --patience {PATIENCE} \
                    --gpus 2 \
                    --n-neg 128 \
                    --n-pos {n_pos} \
                    --bs 8 \
                    --encoder {ENCODER} \
                    --rnn {RNN} \
                    --decoder {DECODER}
                """
                os.system(cmd)


if __name__ == "__main__":
    main()
