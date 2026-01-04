# dataset.py
import os
import pandas as pd
import torch
import torchaudio
from torch.utils.data import Dataset
import torch.nn.functional as F

def get_energy_scores(x):
    return torch.norm(x, p=2, dim=-1)

def random_sampling(x, k):
    """
    Randomly sample k tokens from the input sequence.

    Args:
        x: Tensor of shape (B, T, D)
        k: int, number of tokens to sample

    Returns:
        Sampled tensor of shape (B, k, D)
    """
    B, T, D = x.shape

    if T <= k:
        if T == k:
            return x
        # If T < k, upsample via interpolation (same as top_k_sampling)
        return F.interpolate(x.transpose(1, 2), size=k, mode='linear', align_corners=False).transpose(1, 2)

    # Generate random indices for each batch
    # We sample without replacement using torch.rand + argsort
    rand_vals = torch.rand(B, T, device=x.device)
    _, random_indices = torch.topk(rand_vals, k, dim=1, sorted=False)  # (B, k)

    # Expand indices to gather full feature vectors
    random_indices = random_indices.unsqueeze(-1).expand(-1, -1, D)  # (B, k, D)
    sampled_x = x.gather(dim=1, index=random_indices)  # (B, k, D)

    return sampled_x

def top_k_sampling(x, scores, k):
    B, T, D = x.shape
    if T <= k:
        if T == k:
            return x
        return F.interpolate(x.transpose(1, 2), size=k, mode='linear', align_corners=False).transpose(1, 2)
    _, top_indices = torch.topk(scores, k=k, dim=1, sorted=True)
    top_indices = top_indices.unsqueeze(-1).expand(-1, -1, D)
    return x.gather(dim=1, index=top_indices)

def intelligent_compress_deterministic(x, target_len, compress_method="energy", sampling_strategy = "top_k"):
    """
    Deterministic version of intelligent compression.
    Input: [T, D] or [1, T, D]
    Output: [target_len, D]
    """
    if x.dim() == 2:
        x = x.unsqueeze(0)  # [1, T, D]
    B, T, D = x.shape
    assert B == 1, "Only single sample supported in dataset"

    if T <= target_len:
        if T == target_len:
            return x.squeeze(0)
        return F.interpolate(x.transpose(1, 2), size=target_len, mode='linear', align_corners=False).transpose(1, 2).squeeze(0)

    # Compute scores
    if compress_method == "energy":
        scores = get_energy_scores(x)  # [1, T]
    elif compress_method == "none":
        scores = None
    else:
        raise ValueError(f"Unsupported compress_method: {compress_method}")

    if sampling_strategy == "top_k":
        # Top-k sampling (deterministic)
        sampled = top_k_sampling(x, scores, target_len)  # [1, target_len, D]
    elif sampling_strategy == "random":
        # random sampling (deterministic)
        sampled = random_sampling(x, target_len)  # [1, target_len, D]
    else:
        raise ValueError(f"Unsupported sampling_strategy: {sampling_strategy}")

    return sampled.squeeze(0)  # [target_len, D]


class AudioDataset(Dataset):
    def __init__(self, annotations_file, audio_dir, target_sample_rate=16000, return_item_id=False):
        """
        A generic audio dataset loader for preprocessed CSV files with the following format:
            Name,Text,Emotion
            dia0_utt0.wav,"hello",happy

        Args:
            annotations_file (str): Path to the preprocessed CSV file (must contain 'Name' and 'Emotion' columns)
            audio_dir (str): Directory containing .wav audio files
            target_sample_rate (int): Target sampling rate for all audio samples
            return_item_id (bool): Whether to return the item ID (filename without .wav extension)
        """
        print(f"annotations: {annotations_file}")
        self.annotations = pd.read_csv(annotations_file)
        self.audio_dir = audio_dir
        self.target_sample_rate = target_sample_rate
        self.return_item_id = return_item_id

        # Map emotion labels to class IDs
        self.emotions = sorted(self.annotations['Emotion'].dropna().unique())
        self.emotion_to_id = {emo: i for i, emo in enumerate(self.emotions)}
        self.id_to_emotion = {i: emo for i, emo in enumerate(self.emotions)}
        self.num_classes = len(self.emotions)

        print(f"Found {self.num_classes} unique emotions: {self.emotions}")
        print(f"Emotion to ID mapping: {self.emotion_to_id}")

        # Resamplers will be created on-the-fly and cached (to support various input sample rates)
        self._resampler_cache = {}

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        row = self.annotations.iloc[idx]
        audio_filename = row['Name'] + '.wav'
        emotion_str = row['Emotion']

        # Handle missing emotion labels safely (optional)
        if pd.isna(emotion_str):
            print(f"Warning: Missing emotion label for {audio_filename}")
            return None

        audio_path = os.path.join(self.audio_dir, audio_filename)

        # Load audio
        try:
            waveform, orig_sr = torchaudio.load(audio_path)
        except Exception as e:
            print(f"Error loading {audio_path}: {e}")
            return None

        # Resample if necessary
        if orig_sr != self.target_sample_rate:
            if orig_sr not in self._resampler_cache:
                self._resampler_cache[orig_sr] = torchaudio.transforms.Resample(
                    orig_freq=orig_sr,
                    new_freq=self.target_sample_rate
                )
            resampler = self._resampler_cache[orig_sr]
            waveform = resampler(waveform)

        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Squeeze to 1D tensor [T]
        waveform = waveform.squeeze(0)

        # Get label ID
        label = self.emotion_to_id[emotion_str]

        # Prepare output features
        audio_feats = {
            'waveform': waveform,
            'waveform_length': torch.tensor(waveform.size(0), dtype=torch.long)
        }

        item_id = audio_filename.rsplit('.', 1)[0] if self.return_item_id else None

        if self.return_item_id:
            return audio_feats, label, item_id
        else:
            return audio_feats, label


# --- Newly added Dataset and collate_fn ---
class PrecomputedFeatureDataset(Dataset):
    def __init__(self, annotations_file, feature_dir, name="MELD"):
        self.annotations = pd.read_csv(annotations_file)
        self.feature_dir = feature_dir
        self.name = name
        self.model_emotions = [
            "anger",
            "disgust",
            "fear",
            "joy",
            "neutral",
            "sadness",
            "surprise"
        ]
        self.emotion_to_id = {emo: i for i, emo in enumerate(self.model_emotions)}
        self.num_classes = len(self.model_emotions)

        unique_emotions = set(self.annotations['Emotion'].str.strip().str.lower())
        # print(unique_emotions)
        
        label_mapping = {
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
        self.annotations['Emotion'] = self.annotations['Emotion'].str.strip().str.lower()
        self.annotations['Emotion'] = self.annotations['Emotion'].map(label_mapping)
        # print(self.annotations['Emotion'])
        
        invalid = self.annotations['Emotion'].isna()
        if invalid.any():
            bad_labels = set(self.annotations.loc[invalid, 'Emotion'].values)
            raise ValueError(f"Found unsupported emotion labels after mapping: {bad_labels}. "
                             f"Supported: {list(self.model_emotions)}")

        self.type = type

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        info = self.annotations.iloc[idx]
        if self.name in  ["CASE", "train", "val", "MMM", "MELD_MER2024_IEMOCAP_train", "RAVDESS", "MELD", "Emo-Emilia", "ESD", "EMOVO", "EmoDB"]:
            dialogue_id = info['Name']   
        else:
            raise ValueError(f"Unsupported dataset name: {self.name}")
        feature_filename = f"{dialogue_id}.pt"
        
        feature_path = os.path.join(self.feature_dir, feature_filename)
        
        try:
            features = torch.load(feature_path, map_location='cpu')
            emotion_str = info['Emotion']
            if emotion_str not in self.emotion_to_id:
                raise ValueError(f"Unexpected emotion '{emotion_str}' in data.")
            label = self.emotion_to_id[info['Emotion']]
            return features, label
        except FileNotFoundError:
            # print(f"Warning: Feature file not found {feature_path}, skipping.")
            return None


class PrecomputedFusionDataset(Dataset):
    def __init__(
        self,
        annotations_file,
        feature_dir1,
        feature_dir2,
        name="MELD",
        target_len_acoustic=16,
        target_len_semantic=16,
        compress_method="energy",  # "energy", "change_rate", "uniqueness"
        sampling_strategy="top_k",  # only "top_k" is supported here
    ):
        if sampling_strategy not in ["top_k", "random"]:
            raise ValueError("Only 'top_k' and 'random' sampling are supported.")

        if not os.path.exists(annotations_file):
            raise FileNotFoundError(f"Annotations file not found: {annotations_file}")
        
        self.annotations = pd.read_csv(annotations_file)
        self.name = name
        self.target_len_acoustic = target_len_acoustic
        self.target_len_semantic = target_len_semantic
        self.compress_method = compress_method
        self.sampling_strategy = sampling_strategy

        unique_emotions = set(self.annotations['Emotion'].str.strip().str.lower())
        # print(f"{self.name}: {unique_emotions}")

        self.model_emotions = [
            "anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"
        ]
        self.emotion_to_id = {emo: i for i, emo in enumerate(self.model_emotions)}
        self.num_classes = len(self.model_emotions)



        label_mapping = {
            "surprised": "surprise",
            "sad": "sadness",
            "frustrated": "sadness",
            "happy": "joy",
            "hate": "disgust",
            "neutral": "neutral",
            "angry": "anger",
            "fear": "fear",
            "fearful": "fear",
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
        self.annotations['Emotion'] = self.annotations['Emotion'].str.strip().str.lower()
        self.annotations['Emotion'] = self.annotations['Emotion'].map(label_mapping)
        invalid = self.annotations['Emotion'].isna()
        if invalid.any():
            bad_labels = set(self.annotations.loc[invalid, 'Emotion'].unique())
            raise ValueError(f"Unsupported emotion labels: {bad_labels}. Supported: {self.model_emotions}")

        valid_data = []
        for _, row in self.annotations.iterrows():
            if self.name in ["CASE", "train", "val", "MMM", "MELD_MER2024_IEMOCAP_train", "RAVDESS", "MELD", "Emo-Emilia", "ESD", "EMOVO", "EmoDB"]:
                dialogue_id = row['Name']
            else:
                raise ValueError(f"Unsupported dataset name: {self.name}")
            
            fname = f"{dialogue_id}.pt"
            path1 = os.path.join(feature_dir1, fname)
            path2 = os.path.join(feature_dir2, fname)
            if os.path.isfile(path1) and os.path.isfile(path2):
                valid_data.append((row, path1, path2))
        
        self.data = valid_data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row, path1, path2 = self.data[idx]
        
        # Load features
        if not os.path.exists(path1) or os.path.getsize(path1) == 0:
            raise RuntimeError(f"Feature file missing or empty: {path1}")
        if not os.path.exists(path2) or os.path.getsize(path2) == 0:
            raise RuntimeError(f"Feature file missing or empty: {path2}")
        
        feat1 = torch.load(path1, map_location='cpu')  # [T1, D1]
        feat2 = torch.load(path2, map_location='cpu')  # [T2, D2]

        # Apply deterministic intelligent compression
        feat1_compressed = intelligent_compress_deterministic(
            feat1, self.target_len_acoustic, self.compress_method, self.sampling_strategy
        )  # [target_len_acoustic, D1]
        feat2_compressed = intelligent_compress_deterministic(
            feat2, self.target_len_semantic, self.compress_method, self.sampling_strategy
        )  # [target_len_semantic, D2]

        label = self.emotion_to_id[row['Emotion']]
        return (feat1_compressed, feat2_compressed), label