# 🌿 AgriTech 4x Image Super-Resolution

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-035a7d?style=for-the-badge&logo=kaggle&logoColor=white)
![Rank](https://img.shields.io/badge/Leaderboard-Rank_9-gold?style=for-the-badge)

## 📌 Overview
In modern Agri-Tech, automated drones and cheap mobile sensors are deployed to detect early signs of crop disease. However, hardware limitations and severe cellular compression often result in heavily degraded images. 

This project tackles that exact problem by implementing a state-of-the-art **Conditional Generative Adversarial Network (cGAN)** and **Residual Channel Attention Network (RCAN)** pipeline to perform blind 4x Super-Resolution. The model takes severely degraded 32x32 inputs and mathematically reconstructs pristine 128x128 images, perfectly preserving high-frequency biological textures (veins, chlorosis, necrotic lesions) without hallucinating fake symptoms.

## 🏆 Results
* **Metric:** Mean Absolute Error (MAE)
* **Baseline Score:** 17.35
* **My Final Score:** 15.91
* **Leaderboard Rank:** 9th Place (Top 10 Finish)

## 🧠 Architecture & Methodology
This repository contains a highly customized deep learning pipeline built from scratch, prioritizing mathematical precision over mere visual aesthetics to strictly minimize L1/MAE loss.

### 1. The Generator (30-Block RCAN)
* Deployed a massive 30-block Residual Channel Attention Network.
* Replaced standard interpolation with **Bicubic Alignment** to strictly preserve spatial coordinate grids.
* Utilized Global Residual Learning to force the network to only predict missing high-frequency details.

### 2. Advanced Training Dynamics
* **Loss Scheduling:** Utilized Charbonnier Loss ($\epsilon = 1e-6$) for a smooth 150-epoch gradient descent, followed by a violent "snap" to exact Kaggle L1 Loss for the final 50 epochs.
* **Stochastic Weight Averaging (SWA):** Silently averaged the weights over the final 50 epochs with a frozen microscopic learning rate to find the absolute dead-center of the minimum error bowl.
* **Train-Time Augmentation:** Dynamically multiplied the dataset size via horizontal flips and 90-degree rotations.

### 3. Inference & Ensembling Strategies
* **8-Way Test-Time Augmentation (TTA):** Averaged the outputs of 8 distinct geometric rotations/flips during inference to smooth out microscopic hallucinations.
* **Discretization Correction:** Implemented precise `np.round()` logic prior to `uint8` casting to eliminate the 0.5-pixel darkening bias inherent to basic truncation.
* **The "Golden Ratio" Ensemble:** The final output is a 75/25 weighted mathematical ensemble fusing a massive unconstrained 30-block RCAN with a heavily regularized (AdamW) 20-block RCAN.

## 🚀 Usage
*(Add instructions here on how to run your code, e.g., `pip install -r requirements.txt`, `python train.py`, etc.)*
