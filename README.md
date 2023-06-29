# Self-Supervised Learning with Contrastive Predictive Coding

### Training CPC_norm_960h

```sh
python3 -m src.cpc.train_cpc data=train_960_overlap \
    sample=same_exclude \
    architecture=encodernorm_gru \
    K=12 \
    model_name=encodernorm_gru_960h \
    optimizer=AdamW \
    model_params.patience=15 \
    aug="ar_0.7_past|fut" \
    model_params.gpus=1 \
    val_check_interval=0.3 \
    model_params.emb_dim=512
```


### Evaluating it on all tasks CPC_norm_960h

```sh
python3 -m src.cpc_eval.train_classifier --multirun \
    data=voxceleb1_id_40,shal,samromur_children,samromur_gender,train_libri,test_libri,voxceleb1_id  \
    features=cpc_pretrained \
    task=speaker \
    classifier=single \
    emb_mode=encoder \
    output=pretrained \
    cpc_ckpt="encodernorm_gru_960h" \
    train_params.normalize_cpc=0 \
    train_params.class_model_lr=0.002

python3 -m src.cpc_eval.train_classifier --multirun \
    data=speechcommands1,speechcommands2 \
    features=cpc_pretrained \
    task=speaker \
    classifier=single \
    emb_mode=encoder \
    output=pretrained \
    cpc_ckpt="encodernorm_gru_960h" \
    train_params.normalize_cpc=0 \
    train_params.class_model_lr=0.002 \
    train_params.class_unit_length=16000

python3 -m src.cpc_eval.train_classifier --multirun \
    data=train_libri_phone \
    features=cpc_pretrained \
    task=phone \
    classifier=single \
    emb_mode=encoder \
    output=pretrained \
    train_params.normalize_cpc=0 \
    train_params.class_model_lr=0.002 \
    cpc_ckpt="encodernorm_gru_960h"
```
