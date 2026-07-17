# Composer Classification with Deep Learning

Final team project for **AAI-511: Neural Networks and Deep Learning** (University of San Diego, MS Applied Artificial Intelligence).

## Overview

Identifying the composer of a piece of music is difficult, even for trained listeners. This project uses deep learning to predict the composer of a symbolic musical score (MIDI) among four classical composers: **Bach, Beethoven, Chopin, and Mozart**.

Two architectures are compared, each paired with a representation suited to its inductive bias:

| Model | Input representation | Intuition |
|---|---|---|
| **LSTM** | Sequences of note events (pitch, duration, velocity, timing) | Music as a time series |
| **CNN** | Piano-roll matrices (pitch × time) | Music as a 2-D image |

## Dataset

[MIDI Classic Music (Kaggle)](https://www.kaggle.com/datasets/blanderbuss/midi-classic-music) — ~1,600 MIDI files across the four target composers, downloaded programmatically at runtime (no credentials required).

## Pipeline

1. **Data collection** — recursive corpus scan and composer labeling
2. **Pre-processing** — cleaning, piece-level train/val/test split (prevents data leakage), segmentation into 100-note windows, pitch-transposition augmentation
3. **Feature extraction** — note-event sequences (LSTM) and 88-key piano rolls (CNN)
4. **Model building & training** — both architectures with early stopping and learning-rate scheduling
5. **Evaluation** — accuracy, precision, recall, confusion matrices, and piece-level majority voting
6. **Optimization** — hyperparameter tuning against the validation set

## Running the Notebook

Open `notebooks/final_project.ipynb` in Google Colab with a GPU runtime (`Runtime → Change runtime type → GPU`) and run all cells. The pipeline is fully deterministic (fixed random seed) and requires no accounts or API keys; data pre-processing and feature extraction complete in roughly 10 minutes.

Key libraries: TensorFlow/Keras, pretty_midi, music21, scikit-learn, NumPy, pandas.

## Team

- Wael Alhathal  
- Nathan Butcher  
- Mandeep Saini
