import random
import numpy as np
from torch.nn.utils.rnn import pad_sequence
import torch

import os
import shutil
import torch.distributed as dist
from pathlib import Path

from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import torch.nn.functional as F

from data.dataset import AudioDataset

MAX_WAVEFORM_LENGTH = 1_310_720  # 4096 * 320

def set_seed(seed):
    """
    设置随机种子以确保实验可复现。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed) 

def setup_ddp():
    dist.init_process_group(backend="nccl")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size

def cleanup_ddp():
    dist.destroy_process_group()

def collate_features(batch):
    # ... (保持不变)
    batch = [item for item in batch if item is not None]
    if not batch: return None, None
    features, labels = zip(*batch)
    padded_features = pad_sequence(features, batch_first=True, padding_value=0.0)
    labels_tensor = torch.tensor(labels, dtype=torch.long)
    return padded_features, labels_tensor

def collate_fn_pad(batch):
    batch = [item for item in batch if item is not None]
    if not batch:
        return (None, None, None) if len(batch[0]) == 3 else (None, None)

    if len(batch[0]) == 3:
        audio_feats_list, labels, item_ids = zip(*batch)
    else:
        audio_feats_list, labels = zip(*batch)
        item_ids = None

    truncated_waveforms = []
    truncated_lengths = []
    for item in audio_feats_list:
        wf = item['waveform']
        orig_len = item['waveform_length']
        
        if wf.size(0) > MAX_WAVEFORM_LENGTH:
            wf = wf[:MAX_WAVEFORM_LENGTH]
            new_len = torch.tensor(MAX_WAVEFORM_LENGTH, dtype=orig_len.dtype, device=orig_len.device)
        else:
            new_len = orig_len
        
        truncated_waveforms.append(wf)
        truncated_lengths.append(new_len)

    # Padding
    padded_waveforms = pad_sequence(truncated_waveforms, batch_first=True, padding_value=0.0)
    lengths_tensor = torch.stack(truncated_lengths)
    labels_tensor = torch.tensor(list(labels), dtype=torch.long)

    batched_audio_feats = {
        'waveform': padded_waveforms,
        'waveform_length': lengths_tensor
    }

    if item_ids is not None:
        return batched_audio_feats, labels_tensor, list(item_ids)
    else:
        return batched_audio_feats, labels_tensor
    

def collate_fusion_features(batch, max_length=512):
    """
    Optimized collate with:
      - Efficient padding via pad_sequence
      - Avoid redundant loops
      - Minimal tensor creation
    """
    batch = [item for item in batch if item is not None]
    if not batch:
        return None, None, None, None, None

    # Unpack
    features_tuple_list, labels_list = zip(*batch)
    feat1_list, feat2_list = zip(*features_tuple_list)

    def maybe_downsample(tensor_list, target_max_len):
        """Downsample only long sequences, keep others as-is."""
        result = []
        for t in tensor_list:
            T = t.size(0)
            if T > target_max_len:
                # [T, D] -> [1, D, T] -> interpolate -> [target_max_len, D]
                t = t.transpose(0, 1).unsqueeze(0)  # [1, D, T]
                t = F.interpolate(t, size=target_max_len, mode='linear', align_corners=False)
                t = t.squeeze(0).transpose(0, 1)   # [target_max_len, D]
            result.append(t)
        return result

    # Downsample if needed (still per-sample, but unavoidable due to variable lengths)
    # feat1_list = maybe_downsample(feat1_list, max_length)
    # feat2_list = maybe_downsample(feat2_list, max_length)

    # Use built-in pad_sequence (much faster than manual loop)
    feat1_padded = pad_sequence(feat1_list, batch_first=True, padding_value=0.0)
    feat2_padded = pad_sequence(feat2_list, batch_first=True, padding_value=0.0)

    # Generate masks from lengths
    len1 = torch.tensor([t.size(0) for t in feat1_list])
    len2 = torch.tensor([t.size(0) for t in feat2_list])

    mask1 = torch.arange(feat1_padded.size(1)).unsqueeze(0) < len1.unsqueeze(1)
    mask2 = torch.arange(feat2_padded.size(1)).unsqueeze(0) < len2.unsqueeze(1)

    labels_tensor = torch.tensor(labels_list, dtype=torch.long)

    return feat1_padded, feat2_padded, mask1, mask2, labels_tensor


def extract_whisper_features(whisper_model, feature_extractor, rank, local_rank, world_size, annotations_file, audio_dir, feature_cache_dir, desc="Extracting", level="frame", downsample_factor=5):
    temp_cache_dir = str(Path(feature_cache_dir).parent / (Path(feature_cache_dir).name + ".tmp"))

    if rank == 0:
        if os.path.exists(temp_cache_dir):
            shutil.rmtree(temp_cache_dir)
        os.makedirs(temp_cache_dir, exist_ok=True)
        print(f"--- Starting {desc} Feature Extraction (temp dir: {temp_cache_dir}) ---")
    dist.barrier()

    success = False

    try:
        print(f"annotions_file: {annotations_file}, audio dir: {audio_dir}")
        dataset = AudioDataset(annotations_file, audio_dir, target_sample_rate=16000, return_item_id=True)
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
        loader = DataLoader(dataset, batch_size=8, sampler=sampler, collate_fn=collate_fn_pad, num_workers=8, drop_last=False)

        with torch.no_grad():
            progress_bar = tqdm(total=len(loader), desc=f"GPU {rank} Extracting", position=rank, disable=(rank!=0))
            for batch_data in loader:
                if batch_data is None or batch_data[0] is None: continue
                audio_feats, _, item_ids = batch_data
                    
                waveform_batch = audio_feats['waveform']
                waveform_list = [wav.numpy() for wav in waveform_batch]

                input_features = feature_extractor(waveform_list, sampling_rate=16000, return_tensors="pt").input_features.to(local_rank)
                last_hidden_state = whisper_model.model.encoder(input_features).last_hidden_state

                # pooling
                if level == "utterance":
                    last_hidden_state = torch.mean(last_hidden_state, dim=1) # [B, D]
                elif level == "frame":
                    # Expected: [B, 1500, D]
                    B, T, D = last_hidden_state.shape
                    # assert T == 1500, f"Unexpected sequence length: {T}, expected 1500"

                    # Transpose to [B, D, T] for adaptive_avg_pool1d
                    x = last_hidden_state.transpose(1, 2)  # [B, D, 1500]
                    target_len = T // downsample_factor  # 1500 // 5 = 300
                    x_pooled = F.adaptive_avg_pool1d(x, output_size=target_len)  # [B, D, 300]
                    last_hidden_state = x_pooled.transpose(1, 2)  # [B, 300, D]
                else:
                    raise ValueError(f"Unsupported level: {level}")
                print(f"whisper feature shape: {last_hidden_state.shape}")
                
                for i, item_id in enumerate(item_ids):
                    output_path = os.path.join(temp_cache_dir, f"{item_id}.pt")
                    if not os.path.exists(output_path):
                        torch.save(last_hidden_state[i].cpu().float(), output_path)
                
                if rank == 0: progress_bar.update(1)
            progress_bar.close()
        
        if rank == 0: print("Whisper feature extraction complete.")
        success = True

    except Exception as e:
        if rank == 0:
            print(f"[ERROR] {desc} feature extraction failed: {e}")
        raise 

    finally:
        dist.barrier()

        if rank == 0:
            if success:
                if os.path.exists(feature_cache_dir):
                    shutil.rmtree(feature_cache_dir)
                os.rename(temp_cache_dir, feature_cache_dir)
                print(f"{desc} feature extraction complete. Saved to {feature_cache_dir}")
            else:
                if os.path.exists(temp_cache_dir):
                    shutil.rmtree(temp_cache_dir)
                print(f"{desc} feature extraction failed. Temporary files cleaned.")

        del whisper_model, loader, sampler, dataset
        torch.cuda.empty_cache()
        dist.barrier()


def extract_mingtok_features(vae_model, processor, rank, local_rank, world_size, annotations_file, audio_dir, feature_cache_dir, desc="Train", type='acoustic', level="frame", downsample_factor=5):
    temp_cache_dir = str(Path(feature_cache_dir).parent / (Path(feature_cache_dir).name + ".tmp"))

    if rank == 0:
        if os.path.exists(temp_cache_dir):
            shutil.rmtree(temp_cache_dir)
        os.makedirs(temp_cache_dir, exist_ok=True)
        print(f"--- Starting {desc} Feature Extraction (temp dir: {temp_cache_dir}) ---")
    dist.barrier()

    success = False

    try:
        dataset = AudioDataset(annotations_file, audio_dir, target_sample_rate=16000, return_item_id=True)
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
        loader = DataLoader(dataset, batch_size=8, sampler=sampler, collate_fn=collate_fn_pad, num_workers=8, drop_last=False)

        with torch.no_grad():
            progress_bar = tqdm(total=len(loader), desc=f"GPU {rank} {desc}", position=rank, disable=(rank != 0))
            for batch_data in loader:
                if batch_data is None or batch_data[0] is None:
                    continue
                audio_feats, _, item_ids = batch_data

                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    audio_feats = {k: v.to(local_rank) for k, v in audio_feats.items()}
                    if type == 'acoustic':
                        emb, _ = vae_model.encode_latent(**audio_feats)
                    elif type == 'semantic':
                        emb, _, _ = vae_model.encode_unified_emb_from_waveform(**audio_feats)
                    else:
                        raise ValueError("type must be 'acoustic' or 'semantic'")

                # Pooling based on level
                if level == "utterance":
                    emb = torch.mean(emb, dim=1)  # [B, D]
                elif level == "frame":
                    B, T, D = emb.shape

                    # Transpose to [B, D, T] for adaptive_avg_pool1d
                    x = emb.transpose(1, 2) # [B, D, T]
                    target_len = T // downsample_factor
                    x_pooled = F.adaptive_avg_pool1d(x, output_size=target_len)
                    emb = x_pooled.transpose(1, 2)  # [B, T, D]
                else:
                    raise ValueError(f"Unsupported level: {level}")
            

                print(f"mingtok feature shape: {emb.shape}")

                # Save each sample
                for i, item_id in enumerate(item_ids):
                    output_path = os.path.join(temp_cache_dir, f"{item_id}.pt")
                    if not os.path.exists(output_path):
                        torch.save(emb[i].cpu().float(), output_path)  # float32 for compatibility

                if rank == 0:
                    progress_bar.update(1)
            progress_bar.close()

        if rank == 0:
            print(f"{desc} feature extraction complete.")
        success = True

    except Exception as e:
        if rank == 0:
            print(f"[ERROR] {desc} feature extraction failed: {e}")
        raise  # Re-raise to ensure proper failure handling

    finally:
        dist.barrier()  # Ensure all processes reach this point

        if rank == 0:
            if success:
                # Atomically replace the target directory
                if os.path.exists(feature_cache_dir):
                    shutil.rmtree(feature_cache_dir)
                os.rename(temp_cache_dir, feature_cache_dir)
                print(f"{desc} feature extraction complete. Saved to {feature_cache_dir}")
            else:
                # Clean up temp dir on failure
                if os.path.exists(temp_cache_dir):
                    shutil.rmtree(temp_cache_dir)
                print(f"{desc} feature extraction failed. Temporary files cleaned.")

        # Cleanup
        del vae_model, loader, sampler, dataset
        torch.cuda.empty_cache()
        dist.barrier()


from torchaudio.functional import resample

def extract_hubert_features(hubert_model, processor, rank, local_rank, world_size, annotations_file, audio_dir, feature_cache_dir, desc="Train", level="frame"):
    temp_cache_dir = str(Path(feature_cache_dir).parent / (Path(feature_cache_dir).name + ".tmp"))

    if rank == 0:
        if os.path.exists(temp_cache_dir):
            shutil.rmtree(temp_cache_dir)
        os.makedirs(temp_cache_dir, exist_ok=True)
        print(f"--- Starting {desc} Feature Extraction (temp dir: {temp_cache_dir}) ---")
    dist.barrier()

    success = False

    try:
        dataset = AudioDataset(annotations_file, audio_dir, target_sample_rate=16000, return_item_id=True)
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
        loader = DataLoader(dataset, batch_size=8, sampler=sampler, collate_fn=collate_fn_pad, num_workers=8, drop_last=False)


        with torch.no_grad():
            progress_bar = tqdm(total=len(loader), desc=f"GPU {rank} {desc}", position=rank, disable=(rank != 0))
            for batch_data in loader:
                if batch_data is None or batch_data[0] is None:
                    continue
                audio_feats, labels, item_ids = batch_data

                waveform_batch = audio_feats['waveform']
                waveform_list = [wav.numpy() for wav in waveform_batch]

                input_features = processor(waveform_list, sampling_rate=16000, return_tensors="pt").input_values.to(local_rank)
                last_hidden_state = hubert_model(input_features).last_hidden_state

                # if pooling
                if level == "utterance":
                    last_hidden_state = torch.mean(last_hidden_state, dim=1)
                elif level == "frame":
                    last_hidden_state = last_hidden_state   # [T, D]
                else:
                    raise ValueError(f"Unsupported level: {level}")
                print(f"hubert feature shape: {last_hidden_state.shape}")
                
                for i, item_id in enumerate(item_ids):
                    output_path = os.path.join(temp_cache_dir, f"{item_id}.pt")
                    if not os.path.exists(output_path):
                        torch.save(last_hidden_state[i].cpu().float(), output_path)

                if rank == 0:
                    progress_bar.update(1)
            progress_bar.close()

        if rank == 0:
            print(f"{desc} feature extraction complete.")
            success = True

    except Exception as e:
        if rank == 0:
            print(f"[ERROR] {desc} feature extraction failed: {e}")
        raise

    finally:
        dist.barrier()

        if rank == 0:
            if success:
                if os.path.exists(feature_cache_dir):
                    shutil.rmtree(feature_cache_dir)
                os.rename(temp_cache_dir, feature_cache_dir)
                print(f"{desc} feature extraction complete. Saved to {feature_cache_dir}")
            else:
                if os.path.exists(temp_cache_dir):
                    shutil.rmtree(temp_cache_dir)
                print(f"{desc} feature extraction failed. Temporary files cleaned.")

        del hubert_model, loader, sampler, dataset
        torch.cuda.empty_cache()
        dist.barrier()



def extract_encodec_features(encodec_model, processor, rank, local_rank, world_size, annotations_file, audio_dir, feature_cache_dir, desc="Train", level="frame"):
    temp_cache_dir = str(Path(feature_cache_dir).parent / (Path(feature_cache_dir).name + ".tmp"))

    if rank == 0:
        if os.path.exists(temp_cache_dir):
            shutil.rmtree(temp_cache_dir)
        os.makedirs(temp_cache_dir, exist_ok=True)
        print(f"--- Starting {desc} Feature Extraction (temp dir: {temp_cache_dir}) ---")
    dist.barrier()

    success = False

    try:
        # target_sr = processor.sampling_rate  # 24000
        target_sr = 24000  # 24000

        dataset = AudioDataset(annotations_file, audio_dir, target_sample_rate=16000, return_item_id=True)
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
        loader = DataLoader(dataset, batch_size=8, sampler=sampler, collate_fn=collate_fn_pad, num_workers=8, drop_last=False)


        with torch.no_grad():
            progress_bar = tqdm(total=len(loader), desc=f"GPU {rank} {desc}", position=rank, disable=(rank != 0))
            for batch_data in loader:
                if batch_data is None or batch_data[0] is None:
                    continue
                audio_feats, labels, item_ids = batch_data

                waveforms = audio_feats['waveform'].to(local_rank)      # [B, T_16k]
                lengths = audio_feats['waveform_length'].to(local_rank) # [B]

                # 1. Resample to 24kHz
                if target_sr != 16000:
                    waveforms = resample(waveforms, orig_freq=16000, new_freq=target_sr)
                    lengths = (lengths * target_sr / 16000).long()

                # 2. Add channel dim → [B, 1, T]
                waveforms = waveforms.unsqueeze(1)

                # 3. Create CORRECT padding_mask: [B, T] with 1/0 (int)
                B, _, T = waveforms.shape
                # arange: [T], lengths: [B] → broadcast to [B, T]
                arange = torch.arange(T, device=local_rank).expand(B, -1)  # [B, T]
                padding_mask = (arange < lengths.unsqueeze(1)).long()      # [B, T], dtype=torch.int64

                # 4. Encode
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    encoder_outputs = encodec_model.encode(waveforms, padding_mask=padding_mask)  # codes: [num_chunks, B, num_codebooks, T_enc]
                    codes = encoder_outputs.audio_codes
                    codes = codes[0]  # [B, num_codebooks, T_enc]
                    codes_for_decode = codes.permute(1, 0, 2).contiguous()  # [num_codebooks, B, T_enc]

                    quantized = encodec_model.quantizer.decode(codes_for_decode)  # [B, C, T_enc], e.g. [B, 128, T_enc]

                    # if pooling
                    if level == "utterance":
                        # [B, C, T] -> [B, C]
                        emb = quantized.mean(dim=-1)  # shape: [B, C]
                    elif level == "frame":
                        # [B, C, T] -> [B, T, C] 
                        emb = quantized.permute(0, 2, 1).contiguous()  # shape: [B, T_enc, C]
                    else:
                        raise ValueError(f"Unsupported level: {level}. Use 'frame' or 'utterance'.")


                for i, item_id in enumerate(item_ids):
                    output_path = os.path.join(temp_cache_dir, f"{item_id}.pt")
                    if not os.path.exists(output_path):
                        torch.save(emb[i].cpu().float(), output_path)

                if rank == 0:
                    progress_bar.update(1)
            progress_bar.close()

        if rank == 0:
            print(f"{desc} feature extraction complete.")
            success = True

    except Exception as e:
        if rank == 0:
            print(f"[ERROR] {desc} feature extraction failed: {e}")
        raise

    finally:
        dist.barrier() 

        if rank == 0:
            if success:
                if os.path.exists(feature_cache_dir):
                    shutil.rmtree(feature_cache_dir)
                os.rename(temp_cache_dir, feature_cache_dir)
                print(f"{desc} feature extraction complete. Saved to {feature_cache_dir}")
            else:
                if os.path.exists(temp_cache_dir):
                    shutil.rmtree(temp_cache_dir)
                print(f"{desc} feature extraction failed. Temporary files cleaned.")

        del encodec_model, loader, sampler, dataset
        torch.cuda.empty_cache()
        dist.barrier()



def extract_xcodec2_features(xcodec2_model, processor, rank, local_rank, world_size, annotations_file, audio_dir, feature_cache_dir, desc="Train", level="frame", downsample_factor=5):
    temp_cache_dir = str(Path(feature_cache_dir).parent / (Path(feature_cache_dir).name + ".tmp"))

    if rank == 0:
        if os.path.exists(temp_cache_dir):
            shutil.rmtree(temp_cache_dir)
        os.makedirs(temp_cache_dir, exist_ok=True)
        print(f"--- Starting {desc} xCodec Feature Extraction (temp: {temp_cache_dir}) ---")
    dist.barrier()

    success = False

    try:

        dataset = AudioDataset(annotations_file, audio_dir, target_sample_rate=16000, return_item_id=True)
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
        loader = DataLoader(dataset, batch_size=16, sampler=sampler,  collate_fn=collate_fn_pad, num_workers=8, drop_last=False)

        with torch.no_grad():
            progress_bar = tqdm(total=len(loader), desc=f"GPU {rank} {desc}", position=rank, disable=(rank != 0))
            for batch_data in loader:
                if batch_data is None or batch_data[0] is None:
                    continue
                audio_feats, labels, item_ids = batch_data

                waveforms = audio_feats['waveform'].to(local_rank)      # [B, T]
                lengths = audio_feats['waveform_length'].to(local_rank) # [B]

                # # Pad to multiple of 320 (xCodec requirement)
                # max_len = waveforms.size(1)
                # pad_len = (320 - (max_len % 320)) % 320
                # if pad_len > 0:
                #     waveforms = F.pad(waveforms, (0, pad_len))
                # # Note: lengths are not used in xCodec forward, but we keep for consistency

                # Process each sample individually (because w2v-bert feature extraction is per-sample)

                for i in range(waveforms.size(0)):
                    wav = waveforms[i:i+1]  # [1, T]
                    item_id = item_ids[i]

                    output_path = os.path.join(temp_cache_dir, f"{item_id}.pt")
                    if os.path.exists(output_path):
                        continue  

                    vq_code = xcodec2_model.encode_code(input_waveform=wav)
                    vq_post_emb = xcodec2_model.generator.quantizer.get_output_from_indices(vq_code.transpose(1, 2))
                    # if pooling
                    if level == "utterance":
                        emb = torch.mean(vq_post_emb, dim=1) # [1, 2048]
                        emb = emb.squeeze(0)  # [2048]
                    elif level == "frame":
                        B, T, D = vq_post_emb.shape

                        # Transpose to [B, D, T] for adaptive_avg_pool1d
                        x = vq_post_emb.transpose(1, 2) # [B, D, T]
                        target_len = T // downsample_factor
                        x_pooled = F.adaptive_avg_pool1d(x, output_size=target_len)
                        emb = x_pooled.transpose(1, 2)  # [B, T, D]
                    else:
                        raise ValueError(f"Unsupported level: {level}")

                    # print(f"emb shape: {emb.shape}")

                    if not os.path.exists(output_path):
                        torch.save(emb.cpu().float(), output_path)

                if rank == 0:
                    progress_bar.update(1)
            progress_bar.close()

        success = True
        if rank == 0:
            print(f"{desc} xCodec feature extraction complete.")

    except Exception as e:
        if rank == 0:
            print(f"[ERROR] {desc} xCodec feature extraction failed: {e}")
        raise

    finally:
        dist.barrier()

        if rank == 0:
            if success:
                if os.path.exists(feature_cache_dir):
                    shutil.rmtree(feature_cache_dir)
                os.rename(temp_cache_dir, feature_cache_dir)
                print(f"{desc} xCodec features saved to {feature_cache_dir}")
            else:
                if os.path.exists(temp_cache_dir):
                    shutil.rmtree(temp_cache_dir)
                print(f"{desc} xCodec feature extraction failed. Cleaned temp dir.")

        # Cleanup
        del xcodec2_model, loader, sampler, dataset
        torch.cuda.empty_cache()
        dist.barrier()

def extract_vibevoice_features(vibevoice_model, processor, rank, local_rank, world_size, annotations_file, audio_dir, feature_cache_dir, desc="Train", level="frame", downsample_factor=5):
    temp_cache_dir = str(Path(feature_cache_dir).parent / (Path(feature_cache_dir).name + ".tmp"))

    if rank == 0:
        if os.path.exists(temp_cache_dir):
            shutil.rmtree(temp_cache_dir)
        os.makedirs(temp_cache_dir, exist_ok=True)
        print(f"--- Starting {desc} Vibevoice Feature Extraction (temp: {temp_cache_dir}) ---")
    dist.barrier()

    success = False

    try:

        dataset = AudioDataset(annotations_file, audio_dir, target_sample_rate=16000, return_item_id=True)
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
        loader = DataLoader(dataset, batch_size=16, sampler=sampler,  collate_fn=collate_fn_pad, num_workers=8, drop_last=False)

        with torch.no_grad():
            progress_bar = tqdm(total=len(loader), desc=f"GPU {rank} {desc}", position=rank, disable=(rank != 0))
            for batch_data in loader:
                if batch_data is None or batch_data[0] is None:
                    continue
                audio_feats, labels, item_ids = batch_data

                waveforms = audio_feats['waveform'].to(local_rank)      # [B, T]
                lengths = audio_feats['waveform_length'].to(local_rank) # [B]

                # audio_feats: (B, T) on CPU (assuming your collate_fn returns CPU tensor)
                # Move to GPU for VibeVoice tokenizer
                audio_tensor = waveforms.unsqueeze(1).to(dtype=torch.bfloat16, device=f"cuda:{local_rank}")  # (B, 1, T)

                # Forward through acoustic tokenizer
                _, latents = vibevoice_model.model.acoustic_tokenizer(audio=audio_tensor)  # latents: (B, T', D)

                # if pooling
                if level == "utterance":
                    latents = torch.mean(latents, dim=1) # [B, D]
                elif level == "frame":
                    B, T, D = latents.shape

                    # Transpose to [B, D, T] for adaptive_avg_pool1d
                    x = latents.transpose(1, 2) # [B, D, T]
                    target_len = T // downsample_factor
                    x_pooled = F.adaptive_avg_pool1d(x, output_size=target_len)
                    latents = x_pooled.transpose(1, 2)  # [B, T, D]
                else:
                    raise ValueError(f"Unsupported level: {level}")

                # Save each item in batch
                latents = latents.cpu().float()  # move to CPU before saving
                for i, item_id in enumerate(item_ids):
                    feat_path = os.path.join(temp_cache_dir, f"{item_id}.pt")
                    # Ensure directory exists (in case item_id contains subdirs like "spk/utt")
                    os.makedirs(os.path.dirname(feat_path), exist_ok=True)
                    torch.save(latents[i], feat_path)

                progress_bar.update(1)
            progress_bar.close()

        dist.barrier()
        success = True

    except Exception as e:
        print(f"[Rank {rank}] Error during {desc} VibeVoice feature extraction: {e}")
        success = False

    if rank == 0:
        if success:
            if os.path.exists(feature_cache_dir):
                shutil.rmtree(feature_cache_dir)
            os.rename(temp_cache_dir, feature_cache_dir)
            print(f"--- {desc} VibeVoice Feature Extraction finished. Saved to {feature_cache_dir} ---")
        else:
            if os.path.exists(temp_cache_dir):
                shutil.rmtree(temp_cache_dir)
            print(f"--- {desc} VibeVoice Feature Extraction failed. Cleaned temp dir. ---")
            # Cleanup
    del vibevoice_model, loader, sampler, dataset
    torch.cuda.empty_cache()
    dist.barrier()


def extract_clap_features(clap_model, processor, rank, local_rank, world_size, annotations_file, audio_dir, feature_cache_dir, desc="Train", level="frame"):
    temp_cache_dir = str(Path(feature_cache_dir).parent / (Path(feature_cache_dir).name + ".tmp"))

    if rank == 0:
        if os.path.exists(temp_cache_dir):
            shutil.rmtree(temp_cache_dir)
        os.makedirs(temp_cache_dir, exist_ok=True)
        print(f"--- Starting {desc} CLAP Feature Extraction (temp: {temp_cache_dir}) ---")
    dist.barrier()

    success = False

    try:
        dataset = AudioDataset(annotations_file, audio_dir, target_sample_rate=16000, return_item_id=True)
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
        loader = DataLoader(dataset, batch_size=256, sampler=sampler,  collate_fn=collate_fn_pad, num_workers=8, drop_last=False)

        with torch.no_grad():
            progress_bar = tqdm(total=len(loader), desc=f"GPU {rank} {desc}", position=rank, disable=(rank != 0))
            for batch_data in loader:
                if batch_data is None or batch_data[0] is None:
                    continue
                audio_feats, labels, item_ids = batch_data

                waveforms = audio_feats['waveform']   # [B, T]
                lengths = audio_feats['waveform_length'] # [B]

                #Resample to 48kHz

                waveforms = resample(waveforms, orig_freq=16000, new_freq=48000)
                lengths = (lengths * 48000 / 16000).long()

                inputs = processor(
                    raw_speech=[w.numpy() for w in waveforms],
                    sampling_rate=48000,
                    return_tensors="pt"
                ).to(local_rank)

                inputs = {k: v.to(local_rank) for k, v in inputs.items()}

                audio_embed = clap_model.get_audio_features(**inputs)
                audio_embed = audio_embed.unsqueeze(1) # [B, D] -> [B, 1, D]
                # print(f"CLAP audio_embed: {audio_embed.shape}")

                # pooling
                # audio_embed = audio_embed.mean(dim=1)  # [B, D]

                audio_embed= audio_embed.cpu().float()  # move to CPU before saving
                for i, item_id in enumerate(item_ids):
                    feat_path = os.path.join(temp_cache_dir, f"{item_id}.pt")
                    # Ensure directory exists (in case item_id contains subdirs like "spk/utt")
                    os.makedirs(os.path.dirname(feat_path), exist_ok=True)
                    torch.save(audio_embed[i], feat_path)

                progress_bar.update(1)
            progress_bar.close()

        dist.barrier()
        success = True

    except Exception as e:
        print(f"[Rank {rank}] Error during {desc} CLAP feature extraction: {e}")
        success = False

    if rank == 0:
        if success:
            if os.path.exists(feature_cache_dir):
                shutil.rmtree(feature_cache_dir)
            os.rename(temp_cache_dir, feature_cache_dir)
            print(f"--- {desc} CLAP Feature Extraction finished. Saved to {feature_cache_dir} ---")
        else:
            if os.path.exists(temp_cache_dir):
                shutil.rmtree(temp_cache_dir)
            print(f"--- {desc} CLAP Feature Extraction failed. Cleaned temp dir. ---")
            # Cleanup
    del clap_model, loader, sampler, dataset
    torch.cuda.empty_cache()
    dist.barrier()


def extract_wavlm_features(wavlm_model, processor, rank, local_rank, world_size, annotations_file, audio_dir, feature_cache_dir, desc="Train", level="frame"):
    temp_cache_dir = str(Path(feature_cache_dir).parent / (Path(feature_cache_dir).name + ".tmp"))

    if rank == 0:
        if os.path.exists(temp_cache_dir):
            shutil.rmtree(temp_cache_dir)
        os.makedirs(temp_cache_dir, exist_ok=True)
        print(f"--- Starting {desc} WavLM Feature Extraction (temp: {temp_cache_dir}) ---")
    dist.barrier()

    success = False

    try:

        dataset = AudioDataset(annotations_file, audio_dir, target_sample_rate=16000, return_item_id=True)
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
        loader = DataLoader(dataset, batch_size=16, sampler=sampler,  collate_fn=collate_fn_pad, num_workers=8, drop_last=False)

        with torch.no_grad():
            progress_bar = tqdm(total=len(loader), desc=f"GPU {rank} {desc}", position=rank, disable=(rank != 0))
            for batch_data in loader:
                if batch_data is None or batch_data[0] is None:
                    continue
                audio_feats, labels, item_ids = batch_data

                waveforms = audio_feats['waveform'].to(local_rank)   # [B, T]
                lengths = audio_feats['waveform_length'] # [B]

                audio_embed  = wavlm_model(waveforms, output_hidden_states=True).hidden_states[-1]
                # print(f"audio_embed: {audio_embed.shape}")


                if level == "utterance":
                    audio_embed = torch.mean(audio_embed, dim=1) # [B, D]
                elif level == "frame":
                    audio_embed = audio_embed   # [B, T, D]
                else:
                    raise ValueError(f"Unsupported level: {level}")

                audio_embed= audio_embed.cpu().float()  # move to CPU before saving
                for i, item_id in enumerate(item_ids):
                    feat_path = os.path.join(temp_cache_dir, f"{item_id}.pt")
                    # Ensure directory exists (in case item_id contains subdirs like "spk/utt")
                    os.makedirs(os.path.dirname(feat_path), exist_ok=True)
                    torch.save(audio_embed[i], feat_path)

                progress_bar.update(1)
            progress_bar.close()

        dist.barrier()
        success = True

    except Exception as e:
        print(f"[Rank {rank}] Error during {desc} WavLM feature extraction: {e}")
        success = False

    if rank == 0:
        if success:
            if os.path.exists(feature_cache_dir):
                shutil.rmtree(feature_cache_dir)
            os.rename(temp_cache_dir, feature_cache_dir)
            print(f"--- {desc} WavLM Feature Extraction finished. Saved to {feature_cache_dir} ---")
        else:
            if os.path.exists(temp_cache_dir):
                shutil.rmtree(temp_cache_dir)
            print(f"--- {desc} WavLM Feature Extraction failed. Cleaned temp dir. ---")
            # Cleanup
    del wavlm_model, loader, sampler, dataset
    torch.cuda.empty_cache()
    dist.barrier()


def extract_wav2vec2_features(wav2vec2_model, processor, rank, local_rank, world_size, annotations_file, audio_dir, feature_cache_dir, desc="Train", level="frame"):
    temp_cache_dir = str(Path(feature_cache_dir).parent / (Path(feature_cache_dir).name + ".tmp"))

    if rank == 0:
        if os.path.exists(temp_cache_dir):
            shutil.rmtree(temp_cache_dir)
        os.makedirs(temp_cache_dir, exist_ok=True)
        print(f"--- Starting {desc} Wav2Vec2 Feature Extraction (temp: {temp_cache_dir}) ---")
    dist.barrier()

    success = False

    try:

        dataset = AudioDataset(annotations_file, audio_dir, target_sample_rate=16000, return_item_id=True)
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
        loader = DataLoader(dataset, batch_size=16, sampler=sampler,  collate_fn=collate_fn_pad, num_workers=8, drop_last=False)

        with torch.no_grad():
            progress_bar = tqdm(total=len(loader), desc=f"GPU {rank} {desc}", position=rank, disable=(rank != 0))
            for batch_data in loader:
                if batch_data is None or batch_data[0] is None:
                    continue
                audio_feats, labels, item_ids = batch_data

                waveforms = audio_feats['waveform'].to(device=local_rank, dtype=wav2vec2_model.dtype)  # [B, T]
                waveforms.to(wav2vec2_model.dtype)
                lengths = audio_feats['waveform_length'] # [B]

                audio_embed  = wav2vec2_model(waveforms, output_hidden_states=True).hidden_states[-1]
                # print("audio_embed type:", type(audio_embed))
                # print("audio_embed:", audio_embed)
                # print(f"audio_embed: {len(audio_embed)}")
                # print(f"audio_embed shape: {audio_embed.shape}")

                if level == "utterance":
                    audio_embed = torch.mean(audio_embed, dim=1) # [B, D]
                elif level == "frame":
                    audio_embed = audio_embed   # [B, T, D]
                else:
                    raise ValueError(f"Unsupported level: {level}")

                audio_embed= audio_embed.cpu().float()  # move to CPU before saving
                for i, item_id in enumerate(item_ids):
                    feat_path = os.path.join(temp_cache_dir, f"{item_id}.pt")
                    # Ensure directory exists (in case item_id contains subdirs like "spk/utt")
                    os.makedirs(os.path.dirname(feat_path), exist_ok=True)
                    torch.save(audio_embed[i], feat_path)

                progress_bar.update(1)
            progress_bar.close()

        dist.barrier()
        success = True

    except Exception as e:
        print(f"[Rank {rank}] Error during {desc} Wav2Vec2 feature extraction: {e}")
        success = False

    if rank == 0:
        if success:
            if os.path.exists(feature_cache_dir):
                shutil.rmtree(feature_cache_dir)
            os.rename(temp_cache_dir, feature_cache_dir)
            print(f"--- {desc} Wav2Vec2 Feature Extraction finished. Saved to {feature_cache_dir} ---")
        else:
            if os.path.exists(temp_cache_dir):
                shutil.rmtree(temp_cache_dir)
            print(f"--- {desc} Wav2Vec2 Feature Extraction failed. Cleaned temp dir. ---")
            # Cleanup
    del wav2vec2_model, loader, sampler, dataset
    torch.cuda.empty_cache()
    dist.barrier()

from sklearn.metrics import f1_score, classification_report
def evaluate(rank, local_rank, world_size, classifier_ddp, val_loader, criterion, id_to_emotion):
    classifier_ddp.eval()
    
    total_loss_sum = torch.zeros(1).to(local_rank)
    correct_preds_sum = torch.zeros(1).to(local_rank)
    total_samples = torch.zeros(1).to(local_rank)

    local_preds_list = []
    local_labels_list = []

    with torch.no_grad():
        for features_batch, labels in val_loader:
            if features_batch is None or labels is None:
                continue
                
            features_batch = features_batch.to(local_rank)
            labels = labels.to(local_rank)

            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                logits = classifier_ddp(features_batch)
                loss = criterion(logits, labels)

            batch_size = labels.size(0)
            total_loss_sum += loss.item() * batch_size
            
            preds = torch.argmax(logits, dim=1)
            correct_preds_sum += (preds == labels).sum()
            total_samples += batch_size

            local_preds_list.extend(preds.cpu().tolist())
            local_labels_list.extend(labels.cpu().tolist())

            # if rank == 0:
            #     preds_str = [id_to_emotion[p] for p in preds.cpu().tolist()]
            #     labels_str = [id_to_emotion[l] for l in labels.cpu().tolist()]
            #     print(f"prediction: {preds_str}, label: {labels_str}")

    dist.all_reduce(total_loss_sum, op=dist.ReduceOp.SUM)
    dist.all_reduce(correct_preds_sum, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_samples, op=dist.ReduceOp.SUM)

    gathered_preds_lists = [None] * world_size
    gathered_labels_lists = [None] * world_size
    dist.all_gather_object(gathered_preds_lists, local_preds_list)
    dist.all_gather_object(gathered_labels_lists, local_labels_list)

    
    avg_loss = 0.0
    accuracy = 0.0
    weighted_f1 = 0.0

    all_preds = [pred for sublist in gathered_preds_lists for pred in sublist]
    all_labels = [label for sublist in gathered_labels_lists for label in sublist]

    if rank == 0:
        if total_samples.item() > 0:
            avg_loss = total_loss_sum.item() / total_samples.item()
            accuracy = correct_preds_sum.item() / total_samples.item()
            weighted_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
        else:
            print("Warning: No samples processed during evaluation.")

    return avg_loss, accuracy, weighted_f1, all_preds, all_labels


def evaluate_fusion_feature(rank, local_rank, world_size, classifier_ddp, val_loader, criterion, id_to_emotion):
    classifier_ddp.eval()
    
    total_loss_sum = torch.zeros(1).to(local_rank)
    correct_preds_sum = torch.zeros(1).to(local_rank)
    total_samples = torch.zeros(1).to(local_rank)

    local_preds_list = []
    local_labels_list = []

    with torch.no_grad():
        for acoustic_feats, semantic_feats, mask1, mask2, labels in val_loader:
            if acoustic_feats is None or semantic_feats is None or labels is None:
                continue
                
            acoustic_feats = acoustic_feats.to(local_rank)
            semantic_feats = semantic_feats.to(local_rank)
            labels = labels.to(local_rank)

            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                logits = classifier_ddp(acoustic_feats, semantic_feats)
                loss = criterion(logits, labels)

            batch_size = labels.size(0)
            total_loss_sum += loss.item() * batch_size
            
            preds = torch.argmax(logits, dim=1)
            correct_preds_sum += (preds == labels).sum()
            total_samples += batch_size

            local_preds_list.extend(preds.cpu().tolist())
            local_labels_list.extend(labels.cpu().tolist())

    dist.all_reduce(total_loss_sum, op=dist.ReduceOp.SUM)
    dist.all_reduce(correct_preds_sum, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_samples, op=dist.ReduceOp.SUM)

    gathered_preds_lists = [None] * world_size
    gathered_labels_lists = [None] * world_size
    dist.all_gather_object(gathered_preds_lists, local_preds_list)
    dist.all_gather_object(gathered_labels_lists, local_labels_list)

    all_preds = [pred for sublist in gathered_preds_lists for pred in sublist]
    all_labels = [label for sublist in gathered_labels_lists for label in sublist]

    avg_loss = 0.0
    accuracy = 0.0
    weighted_f1 = 0.0

    if rank == 0:
        if total_samples.item() > 0:
            avg_loss = total_loss_sum.item() / total_samples.item()
            accuracy = correct_preds_sum.item() / total_samples.item()

            from sklearn.metrics import f1_score
            weighted_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
        else:
            print("Warning: No samples processed during evaluation.")

    return avg_loss, accuracy, weighted_f1, all_labels, all_preds


import os
import pandas as pd

def log_val_results_to_csv(config, val_results, epo, log_dir="./log"):
    os.makedirs(log_dir, exist_ok=True)
    model_name = config.get('model_name', 'default')
    log_file = os.path.join(log_dir, f"{model_name}.csv")

    display_names = [
        "MELD test",
        "RAVDESS test",
        "ESD",
        "CASE(zero-shot)",
        "Emo-Emilia",
        "EMOVO",
        "EmoDB"
    ]
    name_mapping = {
        "MELD": "MELD test",
        "RAVDESS": "RAVDESS test",
        "ESD": "ESD",
        "CASE": "CASE(zero-shot)",
        "Emo-Emilia": "Emo-Emilia",
        "EMOVO": "EMOVO",
        "EmoDB": "EmoDB"
    }

    row_data = {"epo": epo}
    all_columns = ["epo"]

    is_fusion = 'acoustic' in config and 'semantic' in config
    if is_fusion:
        base_cols = ["Acoustic", "Semantic", "dim", "Classifier"]
        row_data.update({
            "Acoustic": config['acoustic'].get('name', 'Unknown'),
            "Semantic": config['semantic']['name'],
            "dim": f"{config['acoustic']['feature_dim']}+{config['semantic']['feature_dim']}",
            "Classifier": config['classifier']['type'],


        })
    else:
        modality_name = None
        feature_dim = None
        if 'semantic' in config:
            modality_name = config['semantic']['name']
            feature_dim = config['semantic']['feature_dim']
        elif 'acoustic' in config:
            modality_name = config['acoustic'].get('name', 'Unknown')
            feature_dim = config['acoustic']['feature_dim']
        else:
            modality_name = "Unknown"
            feature_dim = "N/A"
        base_cols = ["Model", "FeatureDim", "Classifier"]
        row_data.update({
            "Model": modality_name,
            "FeatureDim": feature_dim,
            "Classifier": config['classifier']['type']
        })

    all_columns.extend(base_cols)

    hp_columns = [
        "batch_size", "num_epochs", "lr", "weight_decay",
        "lr_warmup_ratio", "lr_scheduler",
        "hidden_dim", "num_queries",
        "acoustic_len", "semantic_len", "compress_method", "sampling_strategy",
        "dropout"
    ]
    train_cfg = config.get('training', {})
    cls_cfg = config.get('classifier', {})
    hp_values = {
        "batch_size": train_cfg.get("batch_size"),
        "num_epochs": train_cfg.get("num_epochs"),
        "lr": train_cfg.get("lr"),
        "weight_decay": train_cfg.get("weight_decay"),
        "lr_warmup_ratio": train_cfg.get("lr_warmup_ratio"),
        "lr_scheduler": train_cfg.get("lr_scheduler"),
        "hidden_dim": cls_cfg.get("hidden_dim"),
        "num_queries": cls_cfg.get("num_queries"),
        "acoustic_len": cls_cfg.get("target_len_acoustic"),
        "semantic_len": cls_cfg.get("target_len_semantic"),
        "compress_method": cls_cfg.get("compress_method"),
        "sampling_strategy": cls_cfg.get("sampling_strategy"),
        "dropout": cls_cfg.get("dropout")
    }
    row_data.update(hp_values)
    all_columns.extend(hp_columns)

    result_columns = []
    for name in display_names:
        acc_col = f"{name}_ACC"
        f1_col = f"{name}_F1"
        result_columns.extend([acc_col, f1_col])
        row_data[acc_col] = None
        row_data[f1_col] = None

    for raw_name, _, acc, f1 in val_results:
        if raw_name in name_mapping:
            std_name = name_mapping[raw_name]
            row_data[f"{std_name}_ACC"] = round(acc, 4)
            row_data[f"{std_name}_F1"] = round(f1, 4)

    all_columns.extend(result_columns)

    if os.path.exists(log_file):
        df = pd.read_csv(log_file)
        for col in all_columns:
            if col not in df.columns:
                df[col] = pd.NA
        df = df[all_columns]
    else:
        df = pd.DataFrame(columns=all_columns)

    new_row_dict = {col: row_data.get(col, None) for col in all_columns}
    new_row = pd.DataFrame([new_row_dict], columns=all_columns)

    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(log_file, index=False, na_rep='')

def log_loss_to_csv(config, loss, loss_dir="./log"):

    model_name = config.get('model_name', 'default')
    loss_dir = os.path.join(loss_dir, f"{model_name}_loss")
    os.makedirs(loss_dir, exist_ok=True)
    log_file = os.path.join(loss_dir, f"training_log.csv")

    columns = ["epoch", "train_loss"]
    row_data = {
        "epoch": loss["epoch"],
        "train_loss": loss["train_loss"]
    }

    if os.path.exists(log_file):
        df = pd.read_csv(log_file)
    else:
        df = pd.DataFrame(columns=columns)

    new_row = pd.DataFrame([row_data])
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(log_file, index=False, na_rep='')




from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


def plot_confusion_matrix(y_true, y_pred, class_names, save_path, title="Confusion Matrix"):
    """
    Plot and save confusion matrix as PNG.

    Args:
        y_true (list or np.ndarray): Ground truth labels (integers).
        y_pred (list or np.ndarray): Predicted labels (integers).
        class_names (list of str): Class names corresponding to label indices.
        save_path (str): Path to save the PNG figure.
        title (str): Title of the plot.
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    plt.figure(figsize=(8, 6))
    sns.set(font_scale=1.2)
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'shrink': 0.8}
    )
    plt.title(title)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()