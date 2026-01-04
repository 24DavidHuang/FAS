# train_fusion.py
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
from transformers import Wav2Vec2Model

from models.audio_tokenizer.modeling_audio_vae import AudioVAE
from models.vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from models.modeling_xcodec2 import XCodec2Model

from models.emotion_classifier import (
    LinearClassifier, GatedFusion_Classifier,
    BalancedConcatClassifier,
)
from models.FAS_classifier import (
    AcousticSemanticFusion
)
from data.dataset import PrecomputedFusionDataset
from data.utils import (
    setup_ddp, cleanup_ddp, collate_fusion_features,
    evaluate_fusion_feature, set_seed,
    extract_whisper_features, extract_mingtok_features,
    extract_encodec_features, extract_clap_features,
    extract_vibevoice_features,extract_xcodec2_features,
    extract_hubert_features, extract_wavlm_features,
    extract_wav2vec2_features,
    log_loss_to_csv,log_val_results_to_csv,
    plot_confusion_matrix,
)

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
    "extract_wav2vec2_features": extract_wav2vec2_features,
}

MODEL_MAP= {
    "mingtok_whisper_v2":"FAS (Ours)",
    "FAS":"FAS (Ours)",
    "mingtok_whisper_v2_gated_fusion":"Gated Fusion",
    "mingtok_whisper_v2_concat":"Concat Fusion",
    "mingtok_clap":"FAS w/ MingTok-Audio + CLAP",
    "hubert_clap":"FAS w/ HuBERT + CLAP",
    "hubert_en":"HuBERT",
    "hubert_zh":"HuBERT",
    "whisper_v3":"Whisper",
    "whisper_v2":"Whisper",
    "Encodec":"EnCodec",
    "Vibevoice":"VibeVoice",
    "Vibevoice_clap":"FAS w/ VibeVoice + CLAP",
    "Xcodec2":"XCodec2",
    "Xcodec2_whisper_v2":"FAS w/ XCodec2 + Whisper",
    "Xcodec2_clap":"FAS w/ XCodec2 + CLAP",
    "WavLM":"WavLM",
    "Wav2Vec2":"Wav2Vec 2.0",
    "clap":"CLAP",
}

CLASSIFIER_MAP = {
    "LinearClassifier": LinearClassifier,
    "GatedFusion_Classifier": GatedFusion_Classifier,
    "BalancedConcatClassifier": BalancedConcatClassifier,
    "AcousticSemanticFusion": AcousticSemanticFusion,
}

def load_model_and_extractor(config, local_rank):
    acoustic_model = None
    semantic_model = None
    acoustic_processor = None
    semantic_processor = None

    ac_cfg = config['acoustic']
    se_cfg = config['semantic']

    if ac_cfg['name'] in ["MingTok_acoustic", "MingTok_semantic"]:
        acoustic_model = AudioVAE.from_pretrained(ac_cfg['model_path']).to(local_rank)
        acoustic_model.eval()
    elif ac_cfg['name'] == "Encodec":
        acoustic_model = EncodecModel.from_pretrained(ac_cfg['model_path']).to(local_rank)
        acoustic_processor = AutoProcessor.from_pretrained(ac_cfg['model_path'])
        acoustic_model.eval()
    elif ac_cfg['name'] == "Vibevoice":
        acoustic_model = VibeVoiceForConditionalGenerationInference.from_pretrained(
            ac_cfg['model_path'],
            torch_dtype=torch.bfloat16,
            device_map=local_rank,
            attn_implementation='sdpa'
        )
        acoustic_model.eval()
    elif ac_cfg['name'] == "Xcodec2":
        acoustic_model = XCodec2Model.from_pretrained(ac_cfg['model_path']).to(local_rank)
        acoustic_model.eval()
    elif ac_cfg['name'] == "hubert":
        acoustic_model = HubertModel.from_pretrained(ac_cfg['model_path']).to(local_rank)
        acoustic_processor = Wav2Vec2FeatureExtractor.from_pretrained(ac_cfg['model_path'])
        acoustic_model.eval()
    elif ac_cfg['name'] == "WavLM":
        acoustic_model = WavLMModel.from_pretrained(ac_cfg['model_path']).to(local_rank)
    elif ac_cfg['name'] == "Wav2Vec2":
        acoustic_model = Wav2Vec2Model.from_pretrained(ac_cfg['model_path'], torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2").to(local_rank)
    else:
        raise NotImplementedError(f"Unsupported acoustic model: {ac_cfg['name']}")

    if se_cfg['name'].startswith("whisper"):
        semantic_model = WhisperForConditionalGeneration.from_pretrained(se_cfg['model_path']).to(local_rank)
        semantic_processor = WhisperFeatureExtractor.from_pretrained(se_cfg['model_path'])
        semantic_model.eval()
    elif se_cfg['name'] == "clap":
        semantic_model = ClapModel.from_pretrained(se_cfg['model_path']).to(local_rank)
        semantic_processor = AutoFeatureExtractor.from_pretrained(se_cfg['model_path'])
        semantic_model.eval()
    elif se_cfg['name'] in ["MingTok_semantic", "MingTok_unified"]:
        semantic_model = AudioVAE.from_pretrained(se_cfg['model_path']).to(local_rank)
        semantic_model.eval()
    elif se_cfg['name'] == "hubert":
        semantic_model = HubertModel.from_pretrained(se_cfg['model_path']).to(local_rank)
        semantic_processor = Wav2Vec2FeatureExtractor.from_pretrained(se_cfg['model_path'])
        semantic_model.eval()
    elif se_cfg['name'] == "WavLM":
        semantic_model = WavLMModel.from_pretrained(se_cfg['model_path']).to(local_rank)
    elif se_cfg['name'] == "Wav2Vec2":
        semantic_model = Wav2Vec2Model.from_pretrained(se_cfg['model_path'], torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2").to(local_rank)
    else:
        raise NotImplementedError(f"Unsupported semantic model: {se_cfg['name']}")

    return acoustic_model, acoustic_processor, semantic_model, semantic_processor


def run_training(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    SEED = 42
    set_seed(SEED)
    rank, local_rank, world_size = setup_ddp()

    if rank == 0:
        print(f"Starting DDP on {world_size} GPUs.")
        print(f"Using config: {config_path}")
        print(f"Using classifier: {config['classifier']['type']}")
        print(f"Using acoustic length: {config['classifier'].get('target_len_acoustic','none')}")
        print(f"Using semantic length: {config['classifier'].get('target_len_semantic','none')}")
        print(f"Using compress method: {config['classifier'].get('compress_method','none')}")
        print(f"Using sampling strategy: {config['classifier'].get('sampling_strategy','none')}")
        print(f"Using num queries: {config['classifier'].get('num_queries','none')}")

    dataset_config = config.get('datasets', {})
    feature_cache_dir = dataset_config.get('feature_cache_dir', './feature_cache')

    TRAIN_SETS = []
    for ds in dataset_config.get('train', []):
        name = ds['name']
        acoustic_id, acoustic_level = get_model_identifier(config['acoustic'])
        semantic_id, semantic_level = get_model_identifier(config['semantic'])
        
        acoustic_cache = os.path.join(
            feature_cache_dir,
            f"{acoustic_id}_{name}_{acoustic_level}_features_cache_train"
        )
        semantic_cache = os.path.join(
            feature_cache_dir,
            f"{semantic_id}_{name}_{semantic_level}_features_cache_train"
        )

        TRAIN_SETS.append({
            "name": name,
            "annotations": ds["annotations"],
            "audio_dir": ds["audio_dir"],
            "acoustic_level": acoustic_level,
            "semantic_level": semantic_level,
            "acoustic_cache": acoustic_cache,
            "semantic_cache": semantic_cache,
        })

    VAL_SETS = []
    for ds in dataset_config.get('val', []):
        name = ds['name']
        acoustic_id, acoustic_level = get_model_identifier(config['acoustic'])
        semantic_id, semantic_level = get_model_identifier(config['semantic'])
        
        acoustic_cache = os.path.join(
            feature_cache_dir,
            f"{acoustic_id}_{name}_{acoustic_level}_features_cache_val"
        )
        semantic_cache = os.path.join(
            feature_cache_dir,
            f"{semantic_id}_{name}_{semantic_level}_features_cache_val"
        )
        VAL_SETS.append({
            "name": name,
            "annotations": ds["annotations"],
            "audio_dir": ds["audio_dir"],
            "acoustic_level": acoustic_level,
            "semantic_level": semantic_level,
            "acoustic_cache": acoustic_cache,
            "semantic_cache": semantic_cache,
        })
        
    # cache & train
    num_train_sets = len(TRAIN_SETS)
    num_val_sets = len(VAL_SETS)
    train_flags_tensor = torch.zeros(num_train_sets, 2, dtype=torch.int).to(local_rank)
    val_flags_tensor = torch.zeros(num_val_sets, 2, dtype=torch.int).to(local_rank)

    if rank == 0:
        for i, tr in enumerate(TRAIN_SETS):
            train_flags_tensor[i, 0] = 0 if os.path.exists(tr["acoustic_cache"]) else 1
            train_flags_tensor[i, 1] = 0 if os.path.exists(tr["semantic_cache"]) else 1
        for i, v in enumerate(VAL_SETS):
            val_flags_tensor[i, 0] = 0 if os.path.exists(v["acoustic_cache"]) else 1
            val_flags_tensor[i, 1] = 0 if os.path.exists(v["semantic_cache"]) else 1

    dist.broadcast(train_flags_tensor, src=0)
    dist.broadcast(val_flags_tensor, src=0)

    train_extract_flags = [(int(t[0]), int(t[1])) for t in train_flags_tensor]
    val_extract_flags = [(int(v[0]), int(v[1])) for v in val_flags_tensor]

    needs_acoustic = any(f[0] for f in train_extract_flags + val_extract_flags)
    needs_semantic = any(f[1] for f in train_extract_flags + val_extract_flags)

    acoustic_model = semantic_model = None
    acoustic_processor = semantic_processor = None

    if needs_acoustic or needs_semantic:
        acoustic_model, acoustic_processor, semantic_model, semantic_processor = load_model_and_extractor(config, local_rank)

    # feature for train
    for (tr, (need_ac, need_se)) in zip(TRAIN_SETS, train_extract_flags):
        if need_ac:
            func = EXTRACT_FUNC_MAP[config['acoustic']['extract_func']]
            kwargs = {
                'level': tr["acoustic_level"], 
            }
            if config['acoustic']['extract_func'] == 'extract_mingtok_features':
                kwargs['type'] = config['acoustic'].get('type', 'acoustic')
            func(acoustic_model, acoustic_processor, rank, local_rank, world_size,
                tr["annotations"], tr["audio_dir"],
                tr["acoustic_cache"], "Train", **kwargs)
        if need_se:
            func = EXTRACT_FUNC_MAP[config['semantic']['extract_func']]
            kwargs = {
                'level': tr["semantic_level"],
            }
            func(semantic_model, semantic_processor, rank, local_rank, world_size,
                tr["annotations"], tr["audio_dir"],
                tr["semantic_cache"], "Train", **kwargs)
    dist.barrier()

    # feature for val
    for (v, (need_ac, need_se)) in zip(VAL_SETS, val_extract_flags):
        if need_ac:
            func = EXTRACT_FUNC_MAP[config['acoustic']['extract_func']]
            kwargs = {
                'level': tr["acoustic_level"], 
            }
            if config['acoustic']['extract_func'] == 'extract_mingtok_features':
                kwargs['type'] = config['acoustic'].get('type', 'acoustic')
            func(acoustic_model, acoustic_processor, rank, local_rank, world_size,
                 v["annotations"], v["audio_dir"],
                 v["acoustic_cache"], "Val", **kwargs)
        if need_se:
            func = EXTRACT_FUNC_MAP[config['semantic']['extract_func']]
            kwargs = {
                'level': tr["semantic_level"],
            }
            if config['semantic']['extract_func'] == 'extract_mingtok_features':
                kwargs['type'] = config['acoustic'].get('type', 'semantic')
            func(semantic_model, semantic_processor, rank, local_rank, world_size,
                 v["annotations"], v["audio_dir"],
                 v["semantic_cache"], "Val", **kwargs)
    dist.barrier()

    # === Build Datasets ===
    train_datasets = []
    for tr in TRAIN_SETS:
        # ds = PrecomputedFusionDataset(tr["annotations"], tr["acoustic_cache"], tr["semantic_cache"], name="train")
        ds = PrecomputedFusionDataset(
            tr["annotations"], tr["acoustic_cache"], tr["semantic_cache"], name=tr["name"], 
            target_len_acoustic= config['classifier']['target_len_acoustic'],
            target_len_semantic= config['classifier']['target_len_semantic'],
            compress_method=config['classifier']['compress_method'], 
            sampling_strategy=config['classifier']['sampling_strategy']
        )
        train_datasets.append(ds)
    combined_train_dataset = ConcatDataset(train_datasets)
    id_to_emotion = {v: k for k, v in train_datasets[0].emotion_to_id.items()}
    NUM_CLASSES = train_datasets[0].num_classes

    train_sampler = DistributedSampler(combined_train_dataset, num_replicas=world_size, rank=rank, shuffle=config['training']['shuffle'], seed=SEED)
    train_loader = DataLoader(
        combined_train_dataset,
        batch_size=config['training']['batch_size'],
        sampler=train_sampler,
        collate_fn=collate_fusion_features,
        pin_memory=True,
        num_workers=2,
        drop_last=True
    )

    val_loaders = []
    for v in VAL_SETS:
        # val_ds = PrecomputedFusionDataset(v["annotations"], v["acoustic_cache"], v["semantic_cache"], name=v["name"])
        val_ds = PrecomputedFusionDataset(
            v["annotations"], v["acoustic_cache"], v["semantic_cache"], name=v["name"], 
            target_len_acoustic= config['classifier']['target_len_acoustic'],
            target_len_semantic= config['classifier']['target_len_semantic'],
            compress_method=config['classifier']['compress_method'], 
            sampling_strategy=config['classifier']['sampling_strategy']
        )
        val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False)
        val_loader = DataLoader(val_ds, batch_size=1, sampler=val_sampler, collate_fn=collate_fusion_features,
                                pin_memory=True, num_workers=2, drop_last=False)
        val_loaders.append((v["name"], val_loader))

    # === classifier ===
    cls_cfg = config['classifier']
    classifier_class = CLASSIFIER_MAP[cls_cfg['type']]
    classifier_kwargs = {
        'acoustic_dim': config['acoustic']['feature_dim'],
        'semantic_dim': config['semantic']['feature_dim'],
        'num_classes': NUM_CLASSES,
    }
    for k, v in cls_cfg.items():
        if k not in ['type']:
            classifier_kwargs[k] = v

    classifier = classifier_class(**classifier_kwargs).to(local_rank)
    classifier = torch.compile(classifier)
    classifier_ddp = DDP(classifier, device_ids=[local_rank], find_unused_parameters=True)

    # === Training config ===
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        classifier_ddp.parameters(),
        lr=float(config['training']['lr']),
        weight_decay=float(config['training']['weight_decay'])
    )
    num_epochs = config['training']['num_epochs']

    # === Warmup + Cosine ===
    warmup_epochs = config['training'].get('lr_warmup_epochs', 0)
    lr_warmup_ratio = config['training'].get('lr_warmup_ratio', 0.0)
    scheduler_type = config['training'].get('lr_scheduler', 'none').lower()

    # warmup epochs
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

        for acoustic_feats, semantic_feats, mask1, mask2, labels in train_loader:
            if acoustic_feats is None or semantic_feats is None:
                continue
            acoustic_feats = acoustic_feats.to(local_rank, non_blocking=True)
            semantic_feats = semantic_feats.to(local_rank, non_blocking=True)
            labels = labels.to(local_rank, non_blocking=True)

            optimizer.zero_grad()

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits = classifier_ddp(acoustic_feats, semantic_feats)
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
                val_loss, val_acc, weighted_f1, val_labels, val_preds = evaluate_fusion_feature(
                    rank, local_rank, world_size, classifier_ddp, loader, criterion, id_to_emotion=id_to_emotion
                )
                all_val_results.append((name, val_loss, val_acc, weighted_f1))
                all_val_results_with_preds.append((name, val_loss, val_acc, weighted_f1, val_labels, val_preds))

            BEST_INDEX = 3 # ASEC
            main_val_acc = all_val_results[BEST_INDEX][2] 
            if rank == 0 and main_val_acc > best_val_acc_main:
                best_val_acc_main = main_val_acc
                save_path = f"checkpoint/fusion_{config['model_name']}_best.pth"
                torch.save(classifier_ddp.module.state_dict(), save_path)
                print(f"Best model saved based on {all_val_results[BEST_INDEX][0]}: {main_val_acc:.4f}")
                log_val_results_to_csv(config, all_val_results, epo=epoch, log_dir="./log")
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
                "epoch": epoch+1,
                "train_loss": avg_loss
            }
            log_loss_to_csv(config, loss_info, loss_dir="./log")
            if (epoch + 1) % VAL_EPOCHS == 0 and (epoch + 1) > int(num_epochs * VAL_RATE):
                for name, v_loss, v_acc, v_f1 in all_val_results:
                    print(f"  → Val [{name}] - Loss: {v_loss:.4f}, Acc: {v_acc:.4f}, F1: {v_f1:.4f}")

    if rank == 0:
        final_path = f"checkpoint/fusion_{config['model_name']}_final.pth"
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