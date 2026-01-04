# train_single.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
import argparse
import yaml
from tqdm import tqdm

# DDP
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

from transformers import WhisperForConditionalGeneration, WhisperFeatureExtractor
from transformers import EncodecModel, AutoProcessor
from transformers import AutoFeatureExtractor, ClapModel
from transformers import HubertModel, Wav2Vec2FeatureExtractor
from transformers import WavLMConfig, WavLMModel

from models.audio_tokenizer.modeling_audio_vae import AudioVAE
from models.vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from models.modeling_xcodec2 import XCodec2Model

from models.emotion_classifier import (
    LinearClassifier
)
from data.dataset import PrecomputedFeatureDataset
from data.utils import (
    setup_ddp, cleanup_ddp, collate_features,
    evaluate, set_seed,
    extract_whisper_features, extract_mingtok_features,
    extract_encodec_features, extract_clap_features,
    extract_vibevoice_features, extract_xcodec2_features,
    extract_hubert_features, extract_wavlm_features,
    log_loss_to_csv,log_val_results_to_csv,
    plot_confusion_matrix,
)

MODEL_MAP= {
    "mingtok_whisper_v2":"FAS (Ours)",
    "mingtok_whisper_v2_gated_fusion":"Gated Fusion",
    "mingtok_whisper_v2_concat":"Concat Fusion",
    "hubert_en":"HuBERT",
    "hubert_zh":"HuBERT",
    "whisper_v3":"Whisper",
    "whisper_v2":"Whisper",
    "Encodec":"EnCodec",
    "Vibevoice":"VibeVoice",
    "Xcodec2":"XCodec2",
    "WavLM":"WavLM",
    "Wav2Vec2":"Wav2Vec 2.0",
    "clap":"CLAP",
}

def get_model_identifier(cfg):
    name = cfg['name']
    version = cfg.get('version', '')
    level = cfg.get('level', 'frame') 
    full_name = f"{name}_{version}" if version else name
    return full_name, level

EXTRACT_FUNC_MAP = {
    "extract_mingtok_features": extract_mingtok_features,
    "extract_whisper_features": extract_whisper_features,
    "extract_encodec_features": extract_encodec_features,
    "extract_clap_features": extract_clap_features,
    "extract_vibevoice_features": extract_vibevoice_features,
    "extract_xcodec2_features": extract_xcodec2_features,
    "extract_hubert_features": extract_hubert_features,
    "extract_wavlm_features": extract_wavlm_features,
}

CLASSIFIER_MAP = {
    "LinearClassifier": LinearClassifier,
    # "SelfAttention_Classifier_polling": SelfAttention_Classifier_polling,
}

def load_single_model_and_extractor(config, modality, local_rank):
    model = None
    processor = None

    cfg = config[modality]

    if modality == 'acoustic':
        if cfg['name'] in ["MingTok_acoustic"]:
            model = AudioVAE.from_pretrained(cfg['model_path']).to(local_rank)
        elif cfg['name'] == "Encodec":
            model = EncodecModel.from_pretrained(cfg['model_path']).to(local_rank)
            processor = AutoProcessor.from_pretrained(cfg['model_path'])
        elif cfg['name'] == "Vibevoice":
            model = VibeVoiceForConditionalGenerationInference.from_pretrained(
                cfg['model_path'],
                torch_dtype=torch.bfloat16,
                device_map=local_rank,
                attn_implementation='sdpa'
            )
        elif cfg['name'] == "Xcodec2":
            model = XCodec2Model.from_pretrained(cfg['model_path']).to(local_rank)
        elif cfg['name'] == "hubert":
            model = HubertModel.from_pretrained(cfg['model_path']).to(local_rank)
            processor = Wav2Vec2FeatureExtractor.from_pretrained(cfg['model_path'])
        elif cfg['name'] == "WavLM":
            model = WavLMModel.from_pretrained(cfg['model_path']).to(local_rank)
        else:
            raise NotImplementedError(f"Unsupported acoustic model: {cfg['name']}")
    else:  # semantic
        if cfg['name'].startswith("whisper"):
            model = WhisperForConditionalGeneration.from_pretrained(cfg['model_path']).to(local_rank)
            processor = WhisperFeatureExtractor.from_pretrained(cfg['model_path'])
        elif cfg['name'] == "clap":
            model = ClapModel.from_pretrained(cfg['model_path']).to(local_rank)
            processor = AutoFeatureExtractor.from_pretrained(cfg['model_path'])
        elif cfg['name'] in ["MingTok_semantic", "MingTok_unified"]:
            model = AudioVAE.from_pretrained(cfg['model_path']).to(local_rank)
        elif cfg['name'] == "hubert":
            model = HubertModel.from_pretrained(cfg['model_path']).to(local_rank)
            processor = Wav2Vec2FeatureExtractor.from_pretrained(cfg['model_path'])
        elif cfg['name'] == "WavLM":
            model = WavLMModel.from_pretrained(cfg['model_path']).to(local_rank)
        else:
            raise NotImplementedError(f"Unsupported semantic model: {cfg['name']}")

    if model is not None:
        model.eval()
    return model, processor


def run_training(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # === modality ===
    if config.get('acoustic') is not None:
        modality = 'acoustic'
    elif config.get('semantic') is not None:
        modality = 'semantic'
    else:
        raise ValueError("Config must specify 'acoustic' or 'semantic'")

    SEED = 42
    set_seed(SEED)
    rank, local_rank, world_size = setup_ddp()

    if rank == 0:
        print(f"Starting single-modality ({modality}) training on {world_size} GPUs.")
        print(f"Using config: {config_path}")

    dataset_config = config.get('datasets', {})
    feature_cache_dir = dataset_config.get('feature_cache_dir', './feature_cache')

    def build_dataset_list(dataset_type):
        sets = []
        for ds in dataset_config.get(dataset_type, []):
            name = ds['name']
            model_id, level = get_model_identifier(config[modality])
            cache_path = os.path.join(
                feature_cache_dir,
                f"{model_id}_{name}_{level}_features_cache_{dataset_type}"
            )
            sets.append({
                "name": name,
                "annotations": ds["annotations"],
                "audio_dir": ds["audio_dir"],
                "level": level,
                "cache_path": cache_path,
            })
        return sets

    TRAIN_SETS = build_dataset_list('train')
    VAL_SETS = build_dataset_list('val')

    # cache & train
    num_train = len(TRAIN_SETS)
    num_val = len(VAL_SETS)
    train_flag = torch.zeros(num_train, dtype=torch.int).to(local_rank)
    val_flag = torch.zeros(num_val, dtype=torch.int).to(local_rank)

    if rank == 0:
        for i, tr in enumerate(TRAIN_SETS):
            train_flag[i] = 0 if os.path.exists(tr["cache_path"]) else 1
        for i, v in enumerate(VAL_SETS):
            val_flag[i] = 0 if os.path.exists(v["cache_path"]) else 1

    dist.broadcast(train_flag, src=0)
    dist.broadcast(val_flag, src=0)

    needs_extract = any(train_flag) or any(val_flag)

    model = processor = None
    if needs_extract:
        model, processor = load_single_model_and_extractor(config, modality, local_rank)

    # feature for train
    for (tr, need) in zip(TRAIN_SETS, train_flag):
        if need:
            func = EXTRACT_FUNC_MAP[config[modality]['extract_func']]
            kwargs = {
                'level': tr['level'], 
            }
            if config[modality]['extract_func'] == 'extract_mingtok_features':
                kwargs['type'] = config[modality].get('type', modality)
            if modality == 'semantic':
                func(model, processor, rank, local_rank, world_size,
                     tr["annotations"], tr["audio_dir"], tr["cache_path"], "Train", **kwargs)
            else:
                func(model, processor, rank, local_rank, world_size,
                     tr["annotations"], tr["audio_dir"], tr["cache_path"], "Train", **kwargs)
    dist.barrier()

    # feature for val
    for (v, need) in zip(VAL_SETS, val_flag):
        if need:
            func = EXTRACT_FUNC_MAP[config[modality]['extract_func']]
            kwargs = {
                'level': tr['level'], 
            }
            if config[modality]['extract_func'] == 'extract_mingtok_features':
                kwargs['type'] = config[modality].get('type', modality)
            if modality == 'semantic':
                func(model, processor, rank, local_rank, world_size,
                     v["annotations"], v["audio_dir"], v["cache_path"], "Val", **kwargs)
            else:
                func(model, processor, rank, local_rank, world_size,
                     v["annotations"], v["audio_dir"], v["cache_path"], "Val", **kwargs)
    dist.barrier()

    # === Build Datasets===
    train_datasets = []
    for tr in TRAIN_SETS:
        ds = PrecomputedFeatureDataset(tr["annotations"], tr["cache_path"], name="train")
        train_datasets.append(ds)

    combined_train_dataset = ConcatDataset(train_datasets)
    id_to_emotion = {v: k for k, v in train_datasets[0].emotion_to_id.items()}
    NUM_CLASSES = train_datasets[0].num_classes

    train_sampler = DistributedSampler(combined_train_dataset, num_replicas=world_size, rank=rank)
    train_loader = DataLoader(
        combined_train_dataset,
        batch_size=config['training']['batch_size'],
        sampler=train_sampler,
        collate_fn=collate_features,
        pin_memory=True,
        num_workers=8,
        drop_last=True
    )

    val_loaders = []
    for v in VAL_SETS:
        val_ds = PrecomputedFeatureDataset(v["annotations"], v["cache_path"], name=v["name"])
        val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False)
        val_loader = DataLoader(val_ds, batch_size=1, sampler=val_sampler,
                                collate_fn=collate_features,
                                pin_memory=True, num_workers=8, drop_last=False)
        val_loaders.append((v["name"], val_loader))

    # === classifier ===
    cls_cfg = config['classifier']
    classifier_class = CLASSIFIER_MAP[cls_cfg['type']]

    input_dim = config[modality]['feature_dim']

    classifier_kwargs = {
        'input_dim': input_dim, 
        'num_classes': NUM_CLASSES,
    }
    for k, v in cls_cfg.items():
        if k not in ['type']:
            classifier_kwargs[k] = v

    classifier = classifier_class(**classifier_kwargs).to(local_rank)
    classifier_ddp = DDP(classifier, device_ids=[local_rank], find_unused_parameters=True)

    # === Training config ===
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        classifier_ddp.parameters(),
        lr=float(config['training']['lr']),
        weight_decay=float(config['training']['weight_decay'])
    )
    num_epochs = config['training']['num_epochs']

    warmup_epochs = config['training'].get('lr_warmup_epochs', 0)
    lr_warmup_ratio = config['training'].get('lr_warmup_ratio', 0.0)
    scheduler_type = config['training'].get('lr_scheduler', 'none').lower()

    warmup_epochs = max(0, min(int(num_epochs * lr_warmup_ratio), num_epochs - 1))

    if warmup_epochs > 0:
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=1e-8,
            end_factor=1.0,
            total_iters=warmup_epochs
        )
    else:
        warmup_scheduler = None
    
    main_scheduler = None
    if scheduler_type == 'cosine' and num_epochs > warmup_epochs:
        main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=num_epochs - warmup_epochs,
            eta_min=1e-7 
        )
    
    best_val_acc_main = 0.0
    VAL_EPOCHS = 1
    VAL_RATE = 0.99

    scaler = torch.amp.GradScaler()
    for epoch in range(num_epochs):
        train_sampler.set_epoch(epoch)
        classifier_ddp.train()
        total_loss_sum = torch.zeros(1).to(local_rank)
        correct_preds = torch.zeros(1).to(local_rank)
        total_samples = torch.zeros(1).to(local_rank)

        for feats, labels in train_loader:

            if feats is None:
                continue
            feats = feats.to(local_rank)
            labels = labels.to(local_rank)

            optimizer.zero_grad()
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                logits = classifier_ddp(feats) 
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(classifier_ddp.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            batch_size = labels.size(0)
            total_loss_sum += loss.detach() * batch_size
            preds = torch.argmax(logits, dim=1)
            correct_preds += (preds == labels).sum()
            total_samples += batch_size

        dist.all_reduce(total_loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(correct_preds, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_samples, op=dist.ReduceOp.SUM)

        # === lr ===
        if warmup_scheduler is not None and epoch < warmup_epochs:
            warmup_scheduler.step()
        elif main_scheduler is not None and epoch >= warmup_epochs:
            main_scheduler.step()

        if (epoch + 1) % VAL_EPOCHS == 0 and (epoch + 1) > int(num_epochs * VAL_RATE):
            all_val_results = []
            all_val_results_with_preds = []
            for name, loader in val_loaders:
                val_loss, val_acc, weighted_f1 = evaluate(
                    rank, local_rank, world_size, classifier_ddp, loader, criterion, id_to_emotion=id_to_emotion
                )
                all_val_results.append((name, val_loss, val_acc, weighted_f1))
                all_val_results_with_preds.append((name, val_loss, val_acc, weighted_f1, val_labels, val_preds))

            BEST_INDEX = 3 # ASEC
            main_val_acc = all_val_results[BEST_INDEX][2] 
            if rank == 0 and main_val_acc > best_val_acc_main:
                best_val_acc_main = main_val_acc
                save_path = f"checkpoint/single_{modality}_{config.get('model_name', 'default')}_best.pth"
                torch.save(classifier_ddp.module.state_dict(), save_path)
                print(f"Best model saved based on {all_val_results[0][0]}: {main_val_acc:.4f}")
                log_val_results_to_csv(config, all_val_results, log_dir="./log")
                # === Confusion Matrix ===
                _, _, _, _, val_labels, val_preds = all_val_results_with_preds[BEST_INDEX]
                cm_save_path = f"figures/cm_{config['model_name']}_{all_val_results[BEST_INDEX][0]}_epoch{epoch+1}.png"
                plot_confusion_matrix(
                    y_true=val_labels,
                    y_pred=val_preds,
                    class_names=[id_to_emotion[i] for i in range(NUM_CLASSES)],
                    save_path=cm_save_path,
                    title=f"Confusion Matrix of {MODEL_MAP[config['model_name']]} on {all_val_results[BEST_INDEX][0]}"
                )
                print(f"Confusion matrix saved to {cm_save_path}")

        if rank == 0:
            avg_loss = total_loss_sum.item() / total_samples.item()
            acc = correct_preds.item() / total_samples.item()
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_loss:.4f}, Acc: {acc:.4f}")
            loss_info = {
                "epoch": int(epoch+1),
                "train_loss": avg_loss
            }
            log_loss_to_csv(config, loss_info, loss_dir="./log")
            if (epoch + 1) % VAL_EPOCHS == 0 and (epoch + 1) > int(num_epochs * VAL_RATE):
                for name, v_loss, v_acc, v_f1 in all_val_results:
                    print(f"  → Val [{name}] - Loss: {v_loss:.4f}, Acc: {v_acc:.4f}, F1: {v_f1:.4f}")

    if rank == 0:
        final_path = f"checkpoint/single_{modality}_{config.get('model_name', 'default')}_final.pth"
        torch.save(classifier_ddp.module.state_dict(), final_path)
        import json
        with open("checkpoint/label_map.json", 'w') as f:
            json.dump(id_to_emotion, f, indent=4)
        print(f"Training finished. Model {config.get('model_name', 'default')} and label map saved.")

    cleanup_ddp()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
    args = parser.parse_args()
    run_training(args.config)