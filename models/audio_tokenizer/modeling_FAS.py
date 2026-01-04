# models/modeling_FAS.py

import torch
import torch.nn as nn
from transformers import (
    WhisperForConditionalGeneration,
    WhisperFeatureExtractor,
)
from models.audio_tokenizer.modeling_audio_vae import AudioVAE


class FAS(nn.Module):
    """
    Acoustic-Semantic Fusion (FAS) Model for Speech Emotion Recognition.
    
    Supports two usage modes:
      1. Precomputed features: forward(acoustic_feats, semantic_feats)
      2. End-to-end audio input: forward_from_audio(waveforms, sample_rate)

    Args:
        num_classes (int): Number of emotion classes.
        mingtok_path (str): Path to pretrained MingTok (AudioVAE) checkpoint.
        whisper_path (str): Path to pretrained Whisper model (e.g., 'openai/whisper-base').
        fusion_type (str): 'gated', 'concat', etc.
        acoustic_dim (int): Dimension of MingTok acoustic embedding (after pooling).
        semantic_dim (int): Dimension of Whisper encoder output (after pooling).
        device (torch.device, optional): Device to load models on. Default: None (use current).
        **fusion_kwargs: Additional args for fusion classifier.
    """
    def __init__(
        self,
        num_classes: int,
        mingtok_path: str,
        whisper_path: str,
        checkpoint_path:str = f"checkpoint/FAS_classifier_final.pth",
        fusion_type: str = "fusion",
        acoustic_dim: int = 64,
        semantic_dim: int = 1280,
        device: torch.device = None,
        **fusion_kwargs
    ):
        super(FAS, self).__init__()
        
        self.num_classes = num_classes
        self.acoustic_dim = acoustic_dim
        self.semantic_dim = semantic_dim
        self.fusion_type = fusion_type.lower()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # === Load MingTok (Acoustic Encoder) ===
        print(f"Loading MingTok from {mingtok_path}...")
        self.mingtok = AudioVAE.from_pretrained(mingtok_path).to(self.device)
        self.mingtok.eval()
        for param in self.mingtok.parameters():
            param.requires_grad_(False)  # Freeze during inference

        # === Load Whisper (Semantic Encoder) ===
        print(f"Loading Whisper from {whisper_path}...")
        self.whisper = WhisperForConditionalGeneration.from_pretrained(
            whisper_path,
        ).to(self.device)
        self.whisper.eval()

        self.whisper_feature_extractor = WhisperFeatureExtractor.from_pretrained(whisper_path)

        # === Build Fusion Classifier ===
        print(f"Loading classifier from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        if fusion_type == "fusion":
            from models.emotion_classifier import AcousticFusionWithPatchMerger
            self.fusion_classifier = AcousticFusionWithPatchMerger(
                acoustic_dim=acoustic_dim,
                semantic_dim=semantic_dim,
                num_classes=num_classes,
                num_patches=8, 
                hidden_dim=512, 
                dropout=0.4,
                **fusion_kwargs
            )
        elif fusion_type == "concat":
            from models.emotion_classifier import BalancedConcatClassifier
            self.fusion_classifier = BalancedConcatClassifier(
                acoustic_dim=acoustic_dim,
                semantic_dim=semantic_dim,
                num_classes=num_classes,
                **fusion_kwargs
            )
        else:
            raise ValueError(f"Unsupported Classifier type: {fusion_type}")
        
        self.fusion_classifier.load_state_dict(checkpoint)
        self.fusion_classifier.to(self.device)

    def extract_acoustic_features(
        self, 
        waveforms: torch.Tensor, 
        lengths: torch.Tensor = None
    ) -> torch.Tensor:
        with torch.no_grad():
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                B, T = waveforms.shape
                if lengths is None:
                    lengths = torch.full((B,), T, dtype=torch.long, device=waveforms.device)
                inputs = {
                    "waveform": waveforms.to(self.device),
                    "waveform_length": lengths.to(self.device)
                }
                emb, _ = self.mingtok.encode_latent(**inputs)  # [B, L, D]
                emb = torch.mean(emb, dim=1)  # [B, D]
                return emb.float()

    def extract_semantic_features(self, waveforms: torch.Tensor, sample_rate: int = 16000) -> torch.Tensor:
        """
        Extract semantic features using Whisper encoder.
        Args:
            waveforms: [B, T] — raw audio, float32.
            sample_rate: int, expected 16000.
        Returns:
            [B, semantic_dim]
        """
        with torch.no_grad():
            # Convert to list of numpy arrays for feature extractor
            waveform_list = [w.cpu().numpy() for w in waveforms]
            inputs = self.whisper_feature_extractor(
                waveform_list, sampling_rate=sample_rate, return_tensors="pt"
            ).input_features.to(self.device)

            # Use encoder only (no decoder)
            encoder_out = self.whisper.model.encoder(inputs).last_hidden_state  # [B, L, D]
            pooled = torch.mean(encoder_out, dim=1).to(self.device)  # [B, D]
            return pooled

    def forward(self, acoustic_feats: torch.Tensor, semantic_feats: torch.Tensor) -> torch.Tensor:
        """
        Standard forward pass using pre-extracted features (for training & evaluation).
        """
        acoustic_feats = acoustic_feats.to(self.device)
        semantic_feats = semantic_feats.to(self.device)
        return self.fusion_classifier(acoustic_feats, semantic_feats)

    def forward_from_audio(
        self, 
        waveforms: torch.Tensor, 
        sample_rate: int = 16000,
        lengths: torch.Tensor = None 
    ) -> torch.Tensor:
        assert sample_rate == 16000, "Whisper requires 16kHz audio."
        assert waveforms.dim() == 2, "Expected [batch, time]"

        if lengths is None:
            lengths = torch.full((waveforms.size(0),), waveforms.size(1), dtype=torch.long, device=waveforms.device)
        
        acoustic = self.extract_acoustic_features(waveforms, lengths)
        semantic = self.extract_semantic_features(waveforms, sample_rate)
        return self.fusion_classifier(acoustic, semantic)

    def predict_emotions(self, waveforms: torch.Tensor, sample_rate: int = 16000, id_to_emotion=None):
        """
        Convenient prediction function returning emotion labels.
        """
        logits = self.forward_from_audio(waveforms, sample_rate)
        preds = torch.argmax(logits, dim=1)
        if id_to_emotion:
            return [id_to_emotion[p.item()] for p in preds]
        return preds

    def __repr__(self):
        return (
            f"FAS(\n"
            f"  num_classes={self.num_classes},\n"
            f"  fusion_type='{self.fusion_type}',\n"
            f"  device={self.device}\n"
            f")"
        )