<h1 align="center">
    When Tone and Words Disagree
</h1>
<p align="center">
    <img src="./images/ant-bailing.png" width="100"/>
<p>

<div align="center">
    <p>
    Official PyTorch code and dataset of <br>
    <b><em>When Tone and Words Disagree: Towards Robust Speech Emotion Recognition under Acoustic-Semantic Conflict</em></b>
    </p>
    <p>
        <a href="./paper/paper.pdf"><img src="https://img.shields.io/badge/Paper-PDF-red" alt="Paper PDF"></a>
        <img src="https://img.shields.io/badge/Platform-linux-lightgrey" alt="Platform">
        <img src="https://img.shields.io/badge/Python-3.11+-orange" alt="Python">
        <img src="https://img.shields.io/badge/PyTorch-2.6.0+-brightgreen" alt="PyTorch">
        <!-- <img src="https://img.shields.io/badge/License-MIT-red.svg" alt="License"> -->
    </p>
</div>

## Abstract
Speech Emotion Recognition (SER) systems often assume congruence between vocal emotion and lexical semantics.
However, in real-world interactions, acoustic-semantic conflict is common yet overlooked, where the emotion conveyed by tone contradicts the literal meaning of spoken words.
We show that state-of-the-art SER models, including ASR-based, self-supervised learning (SSL) approaches and Audio Language Models (ALMs), suffer performance degradation under such conflicts due to semantic bias or entangled acoustic–semantic representations.
To address this, we propose theFusion Acoustic-Semantic (FAS) framework, which explicitly disentangles acoustic and semantic pathways and bridges them through a lightweight, query-based attention module.
To enable systematic evaluation, we introduce the Conflict in Acoustic-Semantic Emotion (CASE), the first dataset dominated by clear and interpretable acoustic-semantic conflicts in varied scenarios.
Extensive experiments demonstrate that FAS consistently outperforms existing methods in both in-domain and zero-shot settings.
Notably, on the CASE benchmark, conventional SER models fail dramatically, while FAS sets a new SOTA with 59.38\% accuracy.

<p align="center">
    <img src="./images/FAS.png" width="400"/>
<p>

## Overview

- [Abstract](#abstract)
- [Overview](#overview)
- [News](#news)
- [Environment Setup](#environment-setup)
- [Inference](#inference)
- [Datasets Prepare](#datasets-prepare)
- [Evaluation](#evaluation)
- [Training](#training)
- [License](#license)
- [Acknowledgement](#acknowledgement)

## News

- [2025.12.15] 🔥🔥🔥 We have released our code of **FAS framework** on Github.

- [2025.12.15] 🔥🔥🔥 We released our pre-trained FAS checkpoint in the `./FAS/checkpoint/fusion_FAS_final.pth`.

- [2025.12.15] 🔥🔥🔥 We released our Conflict in Acoustic-Semantic Emotion (CASE) benchmark in the [Google Drive](https://drive.google.com/file/d/1H5x1Igf-Yn9NnBhZBp8lFtaebzYaPvjB/view?usp=sharing).


## Environment Setup

Install the required packages using `./FAS/environment.yaml`.

```bash
git clone https://github.com/24DavidHuang/FAS.git
cd ./FAS
conda env create -f environment.yaml
conda activate FAS

pip install flash-attn==2.7.3 --no-build-isolation
```


## Inference
You cloud use the following code to perform inference for Speech Emotion Classification.

Run `infer.sh` in shell to perform single sample inference:
```bash
bash infer.sh
```

`infer.sh`:
```bash
cd /path/to/FAS

python --nproc_per_node=8 --rdzv_endpoint="localhost:29700" infer/FAS_infer.py
# torchrun --nproc_per_node=8 --rdzv_endpoint="localhost:29701" infer/FAS_eval.py
```

Check `FAS_infer.py` in path `./FAS/infer` for more detail:

```python
import os
import sys

# Get the parent directory of the current script's directory
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)

from models.audio_tokenizer.modeling_FAS import FAS
import torchaudio
import torch

# Define emotion labels and mappings
EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
EMOTION_TO_ID = {e: i for i, e in enumerate(EMOTION_LABELS)}
ID_TO_EMOTION = {i: e for i, e in enumerate(EMOTION_LABELS)}

# Initialize the model
model = FAS(
    num_classes=7,
    mingtok_path="/home/dell/models/MingTok-Audio",
    whisper_path="/home/dell/models/whisper-large-v2",
    checkpoint_path="/home/dell/MingTok-Audio/checkpoint/fusion_FAS_final.pth",
    acoustic_dim=64,
    semantic_dim=1280
)

# Load audio (assumed to be at 16kHz)
waveform, sr = torchaudio.load("/path/to/audio.wav")  # [1, T]
assert sr == 16000, "Audio sample rate must be 16kHz"

# Add batch dimension if needed (ensure input shape is [B, T])
waveform = waveform.unsqueeze(0) if waveform.dim() == 1 else waveform  # [B, T]

# Perform inference using the convenient prediction method
predict_emotion = model.predict_emotions(waveform, sample_rate=16000, id_to_emotion=ID_TO_EMOTION)
print("Predicted emotion:", predict_emotion)
```

## Datasets Prepare

1. Visit the following link to download SER datasets mentioned in our paper:
   + [IEMOCAP](https://hf-mirror.com/datasets/Ar4ikov/iemocap_audio_text)
   + [MER2024](https://hf-mirror.com/datasets/MERChallenge/MER2024)
   + [CMU-MOSEI](https://hf-mirror.com/datasets/cairocode/cmu_mosei_wav)
   + [MELD](https://www.modelscope.cn/datasets/Westwest/MELD)
   + [RAVDESS](https://zenodo.org/records/6403363)
   + [ESD](https://drive.google.com/file/d/1scuFwqh8s7KIYAfZW1Eu6088ZAK2SI-v/view?pli=1)
   + [**CASE (Ours)**](https://drive.google.com/file/d/1H5x1Igf-Yn9NnBhZBp8lFtaebzYaPvjB/view?usp=sharing) · [Conflict type annotations](data/CASE/CASE_all_with_type.json) add a `type` field for each of the 378 utterances.
   + [Emo-Emilia](https://www.modelscope.cn/datasets/ASLP-lab/Emo-Emilia)
   + [EMOVO](https://hf-mirror.com/datasets/confit/emovo/blob/main/emovo.py)
   + [EmoDB](https://hf-mirror.com/datasets/renumics/emodb/tree/main/data)

2. Move the downloaded datasets to the following directory: `/path/to/dataset`:
   ```
   dataset/
   ├── IEMOCAP/
   ├── MER2024/
   ├── CMU-MOSEI/
   ├── MELD/
   ├── RAVDESS/
   ├── ESD/
   ├── CASE/
   ├── Emo-Emilia/
   ├── EMOVO/
   └── EmoDB/
   ```

3. Make a csv file to record the path of audio and label for each dataset. The format of the csv file is as follows:
    ```csv
    Name,Text,Emotion
    0011_000420,Tom now let our arrows fly!,angry
    0011_000676,They are made of wood.,angry
    0011_000435,Suppose I take grandmother a fresh vegetable.,angry
    0011_000679,And his heart wagged with joy like a lamb's tail.,angry
    0011_000516,They ate beef the butcher shop.,angry
    0011_000542,I have had to grow old.,angry
    0011_000690,So Tom saw lastnight as it were broad daylight.,angry
    ```

1. Move the csv files to the following directory: `/path/to/dataset`:
   ```
   dataset/
   ├── IEMOCAP/
   ├── MER2024/
   ├── CMU-MOSEI/
   ├── MELD/
   ├── RAVDESS/
   ├── ESD/
   ├── CASE/
   ├── Emo-Emilia/
   ├── EMOVO/
   └── EmoDB/
    ├── IEMOCAP_train.csv
    ├── MER2024_train.csv
    ├── MELD_train.csv
    ├── MELD_test.csv
    ├── RAVDESS_train.csv
    ├── ESD_train.csv
    ├── CASE_test.csv
    ├── Emo-Emilia_test.csv
    ├── EMOVO_test.csv
    └── EmoDB_test.csv
   ```


## Evaluation

You cloud use the following code to perform Multi-GPU evalution on SER benchmarks.

Modify `FAS_eval` in path `./FAS/infer` to change the path to your benchmark and models:
```python
# FAS_eval.py
......
ACOUSTIC_MODEL_PATH = "/path/to/models/MingTok-Audio"
WHISPER_MODEL_PATH = "/path/to/models/whisper-large-v2"
VAL_ANNOTATIONS = "/path/to/dataset/benchmark/val.csv"
VAL_AUDIO_DIR = "/path/to/dataset/benchmark/audiodir"
CHECKPOINT_PATH = "/path/to/checkpoint/xxx.pth"
......
```

Run `infer.sh` in shell to perform single dataset evaluation on Multi-GPU:
```bash
bash infer.sh
```

`infer.sh`:
```bash
cd /path/to/FAS

# python --nproc_per_node=8 --rdzv_endpoint="localhost:29700" infer/FAS_infer.py
torchrun --nproc_per_node=8 --rdzv_endpoint="localhost:29701" infer/FAS_eval.py
```

## Training
You cloud use the following code to perform DDP training with datasets you build.

1. Visit `./config/FAS.yaml` to modify the dataset path and model path:
    ```yaml
    model_name: "FAS"

    acoustic:
      name: "MingTok_acoustic"
      model_path: "/path/to/models/MingTok-Audio"
      feature_dim: 64
      extract_func: "extract_mingtok_features"
      type: "acoustic" 

    semantic:
      version: v2
      name: "whisper"
      model_path: "/path/to/models/whisper-large-v2"
      feature_dim: 1280
      extract_func: "extract_whisper_features"

    classifier:
      type: "AcousticFusionWithPatchMerger"
      hidden_dim: 512
      num_patches: 8
      dropout: 0.4

    training:
      batch_size: 256
      shuffle: true
      num_epochs: 100
      lr: 2e-4           # [1e-5, 3e-5, 1e-4, 3e-4]
      weight_decay: 1e-4  # [1e-5, 1e-4, 3e-4, 5e-4]
      lr_warmup_ratio: 0.05      
      lr_scheduler: "cosine"     #("none" or "cosine")

    datasets:
      feature_cache_dir: "./feature_cache"

      train:
        - name: "MELD"
          annotations: "/path/to/dataset/MELD/MELD_train.csv"
          audio_dir: "/path/to/dataset/MELD/train_wavs"
        
        - name: "IEMOCAP"
          annotations: "/path/to/dataset/IEMOCAP/IEMOCAP_train.csv"
          audio_dir: "/path/to/dataset/IEMOCAP/train_wavs"

        - name: "MER2024"
          annotations: "/path/to/dataset/MER2024/MER2024_train.csv"
          audio_dir: "/path/to/dataset/MER2024/train_wavs"

        - name: "RAVDESS"
          annotations: "/path/to/dataset/RAVDESS/RAVDESS_train.csv"
          audio_dir: "/path/to/dataset/RAVDESS/train_wavs"

        - name: "ESD"
          annotations: "/path/to/dataset/ESD/ESD_train.csv"
          audio_dir: "/path/to/dataset/ESD/train_wavs"

        - name: "your_dataset" 
          annotations: "/path/to/dataset/your_dataset_train.csv"
          audio_dir: "/path/to/dataset/your_dataset/train_wavs"

      val:
        - name: "MELD"
          annotations: "/path/to/dataset/MELD/MELD_test.csv"
          audio_dir: "/path/to/dataset/MELD/test_wavs"

        - name: "RAVDESS"
          annotations: "/path/to/dataset/RAVDESS/RAVDESS_test.csv"
          audio_dir: "/path/to/dataset/RAVDESS/test_wavs"

        - name: "ESD"
          annotations: "/path/to/dataset/ESD/ESD_test.csv"
          audio_dir: "/path/to/dataset/ESD/test_wavs"

        - name: "CASE"
          annotations: "/path/to/dataset/CASE_test.csv"
          audio_dir: "/path/to/dataset/CASE/test_wavs"

        - name: "Emo-Emilia"
          annotations: "/path/to/dataset/Emo-Emilia/Emo-Emilia_test.csv"
          audio_dir: "/path/to/dataset/Emo-Emilia/test_wavs"

        - name: "EMOVO"
          annotations: "/path/to/dataset/EMOVO/EMOVO_test.csv"
          audio_dir: "/path/to/dataset/EMOVO/test_wavs"

        - name: "EmoDB"
          annotations: "/path/to/dataset/emodb/EmoDB_test.csv"
          audio_dir: "/path/to/dataset/emodb/test_wavs"
        
        - name: "your_benchmark"
          annotations: "/path/to/dataset/your_benchmark_test.csv"
          audio_dir: "/path/to/dataset/your_benchmark/test_wavs"

    ```

2. Run the following code to start training:
    ```bash
    cd /path/to/FAS

    torchrun --nproc_per_node=8 --rdzv_endpoint="localhost:29500" train_fusion.py --config configs/FAS.yaml

    # for other config files, you can set the following command such as:
    # torchrun --nproc_per_node=8 --rdzv_endpoint="localhost:29501" train_single.py --config configs/WavLM.yaml
    ```

## License

This project is licensed under the Apache-2.0 License. See the [LICENSE](LICENSE) file for details.


## Acknowledgement

Build on: [Ming-UniAudio](https://github.com/inclusionAI/Ming-UniAudio).
