import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence
import pandas as pd
from tqdm import tqdm
import torchaudio
import numpy as np
import json
import random


parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
sys.path.append(parent_dir)

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

from models.audio_tokenizer.modeling_FAS import FAS 


EMOTION_LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
EMOTION_TO_ID = {e: i for i, e in enumerate(EMOTION_LABELS)}
ID_TO_EMOTION = {i: e for i, e in enumerate(EMOTION_LABELS)}
MAX_WAVEFORM_LENGTH = 1_310_720  # 4096 * 320

LABEL_MAPPING = {
    "surprised": "surprise",
    "sad": "sadness",
    "frustrated": "sadness",
    "happy": "joy",
    "hate": "disgust", 
    "neutral": "neutral",
    "angry": "anger",
    "fear": "fear",
    "fearful" : "fear",
    "boredom": "neutral",
    "disgusted": "disgust",
    "joy": "joy",
    "disgust": "disgust",
    "anger": "anger",
    "fear": "fear",
    "sadness": "sadness",
    "surprise": "surprise",
    "excited": "surprise"
}

def collate_fn_truncate_pad(batch):
    batch = [item for item in batch if item is not None]
    if not batch:
        return None, None, None, None

    waveforms, labels, names, orig_lengths = zip(*batch)

    truncated_waveforms = []
    truncated_lengths = []
    for wf, L in zip(waveforms, orig_lengths):
        if wf.size(0) > MAX_WAVEFORM_LENGTH:
            wf = wf[:MAX_WAVEFORM_LENGTH]
            L = min(L, MAX_WAVEFORM_LENGTH) 
        truncated_waveforms.append(wf)
        truncated_lengths.append(L)

    padded_waveforms = pad_sequence(truncated_waveforms, batch_first=True, padding_value=0.0)
    lengths_tensor = torch.tensor(truncated_lengths, dtype=torch.long)
    labels_tensor = torch.tensor(labels, dtype=torch.long)

    return padded_waveforms, labels_tensor, list(names), lengths_tensor


class AudioDataset(Dataset):
    def __init__(self, annotations_file, audio_dir, emotion_to_id=EMOTION_TO_ID):
        self.df = pd.read_csv(annotations_file)
        self.audio_dir = audio_dir

        # === mapping ===
        self.df['Emotion'] = (
            self.df['Emotion']
            .astype(str)
            .str.strip()
            .str.lower()
            .map(LABEL_MAPPING)
        )
        
        unknown = self.df['Emotion'].isna().sum()
        if unknown > 0:
            bad_labels = self.df[self.df['Emotion'].isna()]['Emotion'].unique()
            raise ValueError(f"Found {unknown} samples with unmapped emotions: {bad_labels}")

        if unknown > 0:
            bad_labels = self.df[self.df['Emotion'].isna()]['Emotion'].unique()
            raise ValueError(f"Found {unknown} samples with unmapped emotions: {bad_labels}")
        if emotion_to_id is None:
            unique_emotions = sorted(self.df['Emotion'].unique())
            self.emotion_to_id = {e: i for i, e in enumerate(unique_emotions)}
        else:
            self.emotion_to_id = emotion_to_id
        self.id_to_emotion = {v: k for k, v in self.emotion_to_id.items()}
        self.num_classes = len(self.emotion_to_id)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        try:
            row = self.df.iloc[idx]
            audio_path = os.path.join(self.audio_dir, f"{row['Name']}.wav")

            if not os.path.exists(audio_path):
                print(f"Warning: File not found: {audio_path}")
                return None

            waveform, sr = torchaudio.load(audio_path)

            if sr != 16000:
                waveform = torchaudio.functional.resample(waveform, sr, 16000)

            if waveform.shape[0] > 1:
                waveform = waveform[:1, :] 
            waveform = waveform.squeeze(0)  # [T]

            original_length = waveform.size(0)
            label = self.emotion_to_id[row['Emotion']]
            return waveform, label, row['Name'], original_length

        except Exception as e:
            print(f"Error loading {audio_path} (idx={idx}): {type(e).__name__}: {e}")
            return None


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_rank", type=int, default=0)
    args = parser.parse_args()

    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

    # ========== DDP ==========
    use_ddp = 'RANK' in os.environ
    if use_ddp:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = dist.get_world_size()
        torch.cuda.set_device(local_rank)
    else:
        rank = 0
        local_rank = args.local_rank
        world_size = 1
        torch.cuda.set_device(local_rank)

    if rank == 0:
        print(f"Starting end-to-end evaluation on {world_size} GPUs.")

    # ========== Path ==========
    ACOUSTIC_MODEL_PATH = "/path/to/models/MingTok-Audio"
    WHISPER_MODEL_PATH = "/path/to/models/whisper-large-v2"
    VAL_ANNOTATIONS = "/path/to/dataset/benchmark/val.csv"
    VAL_AUDIO_DIR = "/path/to/dataset/benchmark/audiodir"
    CHECKPOINT_PATH = "/path/to/checkpoint/xxx.pth"
    NUM_CLASSES = 7 

    # ========== Build Dataset ==========
    dataset = AudioDataset(VAL_ANNOTATIONS, VAL_AUDIO_DIR)

    if use_ddp:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
    else:
        sampler = None

    dataloader = DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler,
        collate_fn=collate_fn_truncate_pad,
        num_workers=8,
        pin_memory=True,
        drop_last=False
    )

    # ========== FAS ==========
    model = FAS(
        num_classes=NUM_CLASSES,
        mingtok_path=ACOUSTIC_MODEL_PATH,
        whisper_path=WHISPER_MODEL_PATH,
        checkpoint_path = CHECKPOINT_PATH,
        acoustic_dim=64,
        semantic_dim=1280, 
        device=torch.device(f"cuda:{local_rank}")
    ).to(local_rank)

    model.eval()

    if use_ddp:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    # ========== eval ==========
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", disable=rank != 0):
            if batch is None or batch[0] is None:
                continue
            waveform, label, _, lengths = batch 
            waveform = waveform.to(local_rank)
            lengths = lengths.to(local_rank)

            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                if use_ddp:
                    logits = model.module.forward_from_audio(waveform, sample_rate=16000, lengths=lengths)
                else:
                    logits = model.forward_from_audio(waveform, sample_rate=16000, lengths=lengths)
            pred = torch.argmax(logits, dim=1).item()
            all_preds.append(pred)
            all_labels.append(label)

    # ========== gather results ==========
    if use_ddp:
        all_preds_tensor = torch.tensor(all_preds, dtype=torch.long, device=local_rank)
        all_labels_tensor = torch.tensor(all_labels, dtype=torch.long, device=local_rank)

        # gather to rank 0
        gathered_preds = [torch.zeros_like(all_preds_tensor) for _ in range(world_size)]
        gathered_labels = [torch.zeros_like(all_labels_tensor) for _ in range(world_size)]

        dist.gather(all_preds_tensor, gather_list=gathered_preds if rank == 0 else None, dst=0)
        dist.gather(all_labels_tensor, gather_list=gathered_labels if rank == 0 else None, dst=0)

        if rank == 0:
            all_preds = torch.cat(gathered_preds).cpu().tolist()
            all_labels = torch.cat(gathered_labels).cpu().tolist()
    else:
        pass 

    # ========== ACC and F1==========
    if rank == 0:
        from sklearn.metrics import accuracy_score, f1_score

        acc = accuracy_score(all_labels, all_preds)
        weighted_f1 = f1_score(all_labels, all_preds, average='weighted')

        print(f"\n=== End-to-End Evaluation Results ===")
        print(f"Accuracy: {acc:.4f}")
        print(f"Weighted F1: {weighted_f1:.4f}")

        metrics = {
            "accuracy": float(acc),
            "weighted_f1": float(weighted_f1),
        }
        output_file = f"FAS_{os.path.basename(VAL_ANNOTATIONS).replace('.csv', '')}_metrics.json"
        with open(output_file, "w") as f:
            json.dump(metrics, f, indent=4)
        print(f"Metrics saved to {output_file}")

        # from sklearn.metrics import classification_report
        # print(classification_report(all_labels, all_preds, target_names=id_to_emotion.values()))

    if use_ddp:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()