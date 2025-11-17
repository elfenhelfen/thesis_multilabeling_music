# Automated Music Tagging with Deep Neural Networks

This repository contains the code and material for my master's thesis:

**“Automatisierte Musik-Labelung mit tiefen neuronalen Netzen und Zeit-Frequenz-Features – Analyse des Einflusses des zeitlichen Kontexts und unterschiedlicher Pooling-Strategien auf die Klassifikationsgüte.”**

The project investigates whether extending the **temporal context** of the input — without increasing model complexity — can improve multilabel music tagging performance, and how different **pooling strategies** affect the models’ classification quality.

📄 **Thesis (PDF)**: [`ki_basierte_genreklass_eva_schmitz.pdf`](./ki_basierte_genreklass_eva_schmitz.pdf)
🎵 **Dataset**: [MTG-Jamendo dataset](https://github.com/MTG/mtg-jamendo-dataset) (subset, see thesis for details)

---

## What this project demonstrates

From a Data Science / ML perspective, this project showcases:

- End-to-end **machine learning pipeline** using pre-computed mel-spectrograms based on real-world audio data
- **Convolutional neural networks** for multi-label classification (music tagging)
- **Model comparison**: different temporal contexts and pooling strategies
- Reproducible experiments using **Python**, **Poetry** and (optionally) **Docker**


---

## Problem & Approach

**Goal:** Predict multiple semantic tags (genre, mood & instrument) for music tracks using pre-computed mel-spectrograms as input features.

**Overview of the workflow:**

1. **Data preparation**
   - Use the [MTG-Jamendo dataset](https://github.com/MTG/mtg-jamendo-dataset), specifically the **raw_30s/melspecs** subset (pre-computed mel-spectrograms of tracks ≥ 30s).
   - Build a custom **data pipeline** that links mel-spectrogram files to tag annotations, encodes multi-label targets, and prepares train/validation/test splits.

2. **Modeling**
   - Convolutional neural network architectures for multi-label music tagging, based on the model by **Choi et al. (2016)**.
   - `ModelChoiOriginal`: baseline CNN that closely reproduces the original 4-layer architecture for ~30 s input context (target width 1366).
   - `ModelChoiDouble`: same convolutional stack and parameterisation, adapted to **double-width** mel-spectrograms (target width 2732) by adjusting max-pooling so that the final feature map is still 1×1 before the dense output layer,  while **preserving the asymmetric pooling structure** of the original model.
   - `ModelChoiGlobal`: same convolutional stack for double-width inputs, but instead of changing pooling kernels, a **global pooling layer** (`GlobalAveragePooling2D` or `GlobalMaxPooling2D`) is applied before the output layer.
   - Across these variants, the **model complexity remains roughly constant**, while **temporal input context** and **pooling strategy** are systematically varied.

3. **Evaluation**
   - Models are evaluated on the test split using multi-label metrics (ROC-AUC, PR-AUC, F1). 
   - Automated logging and plotting provide ROC/PR curves, AUC trajectories, and learning-rate schedules across epochs. 
   - Experiments show that extending temporal context only improves performance when combined with an appropriate pooling strategy:
     - Global Average Pooling on double-width inputs achieves the best overall results (ROC-AUC ≈ 93.6, PR-AUC ≈ 59.9). 
     - Simply doubling the input width without architectural changes (Choi Double) does not improve performance. 
     - The reproduced Choi Original model performs competitively and matches (or slightly exceeds) the published baseline.
   - Training analyses highlight the influence of batch size, input width, and adaptive learning-rate schedules on convergence behavior.

For detailed methodology and results, see the thesis PDF.

---

## Repository structure

```text
project/
├── Dockerfile
├── docker-compose.yml
├── Ergebnisse/
├── ki_basierte_genreklass_eva_schmitz.pdf
├── plots/
├── poetry.lock
├── pyproject.toml
├── README.md
└── src/
    └── multiclass_jamendo/
        ├── __init__.py
        ├── config.py
        ├── data_pipeline.py
        ├── main.py
        ├── evaluation/
        │   ├── __init__.py
        │   ├── metrics.py
        │   ├── plotting.py
        │   └── result_logger.py
        ├── models/
        │   ├── __init__.py
        │   ├── base_model.py
        │   ├── model_choi_original.py
        │   ├── model_choi_double.py
        │   ├── model_choi_global.py
        │   └── model_cnn_attention.py
        └── notebooks/
```

## Setup & Installation

### 1. Dataset: MTG-Jamendo (raw_30s/melspecs)

This project uses the [MTG-Jamendo dataset](https://github.com/MTG/mtg-jamendo-dataset).  
You will need the **`raw_30s/melspecs`** subset:

- Follow the installation / download instructions in the MTG-Jamendo repository.
- Make sure you have:
  - the directory with **mel-spectrograms** (`raw_30s/melspecs`)
  - the **tag annotation file** `autotagging_top50tags.tsv`
  - the **tag list file** `top50.txt`

Follow the installation instructions in the MTG-Jamendo repository.
You don’t need the raw audio for this project, only the pre-computed mel-spectrograms.

---

### 2. Clone this repository

```bash
git clone git@github.com:elfenhelfen/thesis_multilabeling_music.git
cd project
```

### 3. Configure dataset paths

Update the following entries in the given .env file to match the locations of your downloaded dataset

PATH_MELSPECS=/path/to/raw_30s/melspecs
TAG_PATH=/path/to/autotagging_top50tags.tsv
TAG_LIST_PATH=/path/to/top50.txt

### 4. Install dependencies (Poetry)
```bash
poetry install
```

### 5. Run experiments

All experiments are executed via main.py.

**Quick test run (small sample)**:
```bash
python src/multiclass_jamendo/main.py \
  --model choi_orig \
  --max_samples 20 \
  --epochs 1 \
  --batch_size 4
```
**Full training example**:

```bash
python src/multiclass_jamendo/main.py \
  --model choi_double \
  --epochs 50 \
  --batch_size 16
```
Available models:

- `choi_orig`
- `choi_double`
- `choi_global` (runs avg & max pooling variants)

Training results (plots + CSV files) are saved to: `plots/<MODEL>_<TIMESTAMP>/`.

