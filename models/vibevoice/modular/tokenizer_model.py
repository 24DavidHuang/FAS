from modular_vibevoice_tokenizer import VibeVoiceAcousticTokenizerModel
from configuration_vibevoice import VibeVoiceAcousticTokenizerConfig
import torch
from torch import nn
from typing import Union, Dict
from transformers import AutoConfig, AutoModel
from transformers.models.auto import CONFIG_MAPPING, MODEL_MAPPING

from safetensors.torch import load_file
import os

import librosa
from scipy.io.wavfile import write as write_wav

def load_audio(file_path, sr=16000):
    audio, sr = librosa.load(file_path, sr=sr)
    return audio


class VibeVoiceAcousticTokenizerWarrper(VibeVoiceAcousticTokenizerModel):
    def __init__(self, config):
        # print("Step 1: Loading tokenizer configuration...")
        # config = VibeVoiceAcousticTokenizerConfig.from_json_file(f"{model_path}/tokenizer_config.json")
        # print("Step 2: Loading tokenizer model...")

        super().__init__(config)
        
    def forward(self,x: Union[torch.Tensor, Dict], **kwargs):
        input_audio = None
        if isinstance(x, torch.Tensor):
            input_audio =x 
            if input_audio.dim() == 1:
                input_audio = input_audio.unsqueeze(0).unsqueeze(0)
            elif input_audio.dim() == 2:
                input_audio = input_audio.unsqueeze(1)
        elif isinstance(x, dict):
            audio_features = x.get('audio_features')
            if audio_features is not None:
                input_audio = audio_features.get('input_values')
            else:
                raise ValueError("No audio_features found in input dictionary.")
        else:
            raise ValueError("Input must be a torch.Tensor or a dictionary containing 'audio_features'.")
        
        reconstructed_audio, latents = super().forward(audio = input_audio, **kwargs)

        return reconstructed_audio


# 1. 注册你的 Config 类
if "vibevoice_acoustic_tokenizer" not in CONFIG_MAPPING:
    CONFIG_MAPPING._extra_content["vibevoice_acoustic_tokenizer"] = VibeVoiceAcousticTokenizerConfig

# 2. 注册你的 Model 类（注意：必须是 Warrper，和 config.json 一致）
if "vibevoice_acoustic_tokenizer" not in MODEL_MAPPING._extra_content:
    MODEL_MAPPING._extra_content["vibevoice_acoustic_tokenizer"] = VibeVoiceAcousticTokenizerWarrper

if __name__ == "__main__":

    model_path = "/home/dell/models/vibevoice-tokenizer"

    audio_file_path = "/home/dell/test.mp3"
    output_audio_path = './temp_output/output.wav'

    if not os.path.exists(output_audio_path.split("/")[-2]):
        os.makedirs(output_audio_path.split("/")[-2])

    # 方法一
    # model = VibeVoiceAcousticTokenizerWarrper.from_pretrained(
    #     model_path, 
    #     trust_remote_code=True
    # )

    #方法二
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True)

    # 方法三
    # config = VibeVoiceAcousticTokenizerConfig.from_pretrained(model_path)
    # model = VibeVoiceAcousticTokenizerWarrper(config)
    # state_dict = load_file(f"{model_path}/new_model.safetensors")
    # model.load_state_dict(state_dict, strict=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    audio = load_audio(audio_file_path)
    input_audio_tensor = torch.tensor(audio).to(device)
    print(f"Input audio shape: {input_audio_tensor.shape}")

    with torch.no_grad():
        reconstructed_audio = model(input_audio_tensor)
    reconstructed_audio = reconstructed_audio.cpu().numpy()
    write_wav(output_audio_path, 16000, reconstructed_audio)

    # print(f"Encoded latents shape: {latents.shape}")
    print(f"Reconstructed audio shape: {reconstructed_audio.shape}")