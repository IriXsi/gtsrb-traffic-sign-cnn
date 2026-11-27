# GTSRB Traffic Sign Recognition with Convolutional Neural Networks (CNN)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IriXsi/gtsrb-traffic-sign-cnn/blob/main/GTSRB_Traffic_Sign_Classifier.ipynb)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

> **Course Project:** Deep Learning and Neural Networks (AIML302)  
> **Author:** Ibrokhimkhuja Rikhsikhujaev  
> **Topic:** Multi-Class Traffic Sign Recognition, Per-Class Error Analysis, and Safety Implications for Autonomous Driving Systems.

---

## 📌 Executive Summary

Road sign perception is a fundamental safety pillar in autonomous vehicles (AVs). Unlike standard computer vision tasks where misclassification is benign (e.g. confusing an image of a dog with a cat), misidentifying a traffic sign can precipitate catastrophic road incidents (such as running a **Stop** sign or exceeding school-zone speed limits by 50 km/h).

This project implements, evaluates, and rigorously audits a **5-layer Convolutional Neural Network (CNN)** in **PyTorch** to classify the 43 classes of the **German Traffic Sign Recognition Benchmark (GTSRB)**. Grounded in the deep learning principles practiced throughout the **AIML302** laboratory curriculum (convolutions, receptive fields, batch normalization, regularization, and confusion matrix diagnostics), this study goes beyond aggregate top-1 accuracy to analyze **misclassified signs** and discuss why error distributions matter profoundly in autonomous driving.

---

## 🗂️ Project Structure

```text
gtsrb-traffic-sign-cnn/
├── GTSRB_Traffic_Sign_Classifier.ipynb  # Interactive, self-contained Google Colab / Jupyter Notebook
├── README.md                            # Comprehensive project report and documentation
├── requirements.txt                     # Python dependencies
├── .gitignore                           # Git ignore rules
├── demo_infer.py                        # Quick CLI single-image inference script
├── src/                                 # Modular Python source library
│   ├── __init__.py                      # Package entry point
│   ├── config.py                        # Hyperparameters, directories, class taxonomy
│   ├── dataset.py                       # GTSRB loader, transforms & synthetic fallback
│   ├── model.py                         # TrafficSignCNN architecture with feature hooks
│   ├── train.py                         # Training loop, evaluation, checkpointing
│   ├── evaluate.py                      # Error analysis, per-class recall, AV safety audit
│   └── visualize.py                     # Plotting (learning curves, confusion matrix, errors)
└── scripts/                             # Standalone command-line runners
    ├── train.py                         # CLI training script
    └── evaluate.py                      # CLI test set evaluation & plotting script
```

---

## 🚦 The GTSRB Dataset & Class Taxonomy

The **German Traffic Sign Recognition Benchmark (GTSRB)** consists of 43 unique sign categories spanning five functional groups:

| Category Group | Examples | Class IDs |
| :--- | :--- | :--- |
| **Speed Limits** | 20, 30, 50, 60, 70, 80, 100, 120 km/h | 0, 1, 2, 3, 4, 5, 7, 8 |
| **Derestriction / End Limits** | End of 80 km/h, End of no passing, End of all limits | 6, 32, 41, 42 |
| **Prohibitory / Regulatory** | No passing, No vehicles, Vehicles > 3.5t prohibited, No entry | 9, 10, 15, 16, 17 |
| **Priority / Right of Way** | Priority at next intersection, Priority road, Yield, Stop | 11, 12, 13, 14 |
| **Danger / Hazard Warning** | General caution, Sharp curves, Bumpy road, Slippery road, Pedestrians | 18 – 31 |
| **Mandatory / Directional** | Turn right/left, Ahead only, Keep right/left, Roundabout | 33 – 40 |

### The Class Imbalance Problem
Real-world road data is inherently non-uniform. High-frequency regulatory signs (e.g. *Speed limit 50 km/h*) have over **2,000 training samples**, while rare safety-critical signs (e.g. *Dangerous curve to the left* or *Pedestrians*) have fewer than **250 samples** (~10:1 ratio). Evaluating solely via overall aggregate accuracy would conceal catastrophic failures on life-critical low-frequency warning signs.

---

## 🧠 CNN Architecture Design & Principles

Grounded in the core CNN concepts from **AIML302 Labs 7 & 8**:

```mermaid
flowchart TD
    In["Input Image (3 x 32 x 32)"] --> B1["Block 1: Conv 32 (3x3) -> BN -> ReLU -> Conv 32 (3x3) -> BN -> ReLU -> MaxPool(2x2) -> Dropout(0.2)"]
    B1 --> B2["Block 2: Conv 64 (3x3) -> BN -> ReLU -> Conv 64 (3x3) -> BN -> ReLU -> MaxPool(2x2) -> Dropout(0.2)"]
    B2 --> B3["Block 3: Conv 128 (3x3) -> BN -> ReLU -> MaxPool(2x2) -> Dropout(0.3)"]
    B3 --> FC["Classifier: Flatten (2048) -> Linear(256) -> BN -> ReLU -> Dropout(0.4) -> Linear(43)"]
    FC --> Out["Logits (43 Class Scores)"]
```

1. **Hierarchical Receptive Field Expansion**:
   - **Block 1 (3 $\rightarrow$ 32 channels)**: Captures high-frequency edges, color contrasts (red borders, blue circles, yellow triangles).
   - **Block 2 (32 $\rightarrow$ 64 channels)**: Resolves geometric primitives (triangles, octagons, circular rings, internal arrow corners).
   - **Block 3 (64 $\rightarrow$ 128 channels)**: Synthesizes complex semantic patterns (digits like `3`, `5`, `8` and pictograms like pedestrians, bicycles, or snow crystals).
2. **Batch Normalization (`nn.BatchNorm2d`)**: Precludes internal covariate shift, enables higher learning rates ($10^{-3}$), and regularizes gradients.
3. **Dropout Regularization (`0.2` - `0.4`)**: Disables co-adapted neurons, forcing redundant feature representations across filters.
4. **Data Augmentation**: Employs domain-specific transforms:
   - `RandomRotation(±10°)` for vehicle roll and sign tilt.
   - `RandomAffine(translate=8%, scale=0.95-1.05)` for perspective distance scaling.
   - `ColorJitter(brightness=0.2, contrast=0.2)` for lighting shifts (sunlight glare vs overcast vs shadows).

---

## ⚡ Quick Start & Execution

### 1. Environment Setup

```bash
git clone https://github.com/IriXsi/gtsrb-traffic-sign-cnn.git
cd gtsrb-traffic-sign-cnn
pip install -r requirements.txt
```

### 2. Run Interactive Jupyter Notebook

Launch Jupyter or Google Colab and open `GTSRB_Traffic_Sign_Classifier.ipynb`:
```bash
jupyter notebook GTSRB_Traffic_Sign_Classifier.ipynb
```

### 3. Run via Command Line Interface (CLI)

**Train the CNN:**
```bash
python scripts/train.py --epochs 15 --lr 0.001 --batch-size 64
```

**Evaluate and Audit Safety:**
```bash
python scripts/evaluate.py --checkpoint checkpoints/best_traffic_sign_cnn.pt
```

**Single Sign Inference Demo:**
```bash
python demo_infer.py --image path/to/sample_sign.png
```

---

## 🔍 In-Depth Error Analysis & Misclassifications

The test set was subjected to per-class evaluation, normalized confusion matrix mapping, and confident failure mining.

### 1. Most Frequently Confused Sign Pairs
The CNN's primary misclassifications concentrate within specific visual and structural clusters:

1. **`Speed limit (30km/h)` $\longleftrightarrow$ `Speed limit (80km/h)`**:
   - *Why it occurs:* Both signs share identical circular shape, red outer ring, and white interior. In low-resolution ($32\times32$) or motion-blurred inputs, the rounded left glyph curves of `3` and `8` differ by only a few pixels.
2. **`Speed limit (50km/h)` $\longleftrightarrow$ `Speed limit (30km/h)`**:
   - *Why it occurs:* Shared top horizontal and bottom loop structures in low contrast conditions.
3. **`Pedestrians` $\longleftrightarrow$ `General caution` $\longleftrightarrow$ `Road work`**:
   - *Why it occurs:* All three are red-bordered upright equilateral triangles with intricate black silhouette pictograms inside. At low resolution, human figures and general hazard exclamation marks blur into similar centroid blobs.
4. **`Double curve` $\longleftrightarrow$ `Dangerous curve to the right`**:
   - *Why it occurs:* Overlapping orientation vectors within identical triangular hazard frames.

### 2. High-Confidence Failures ("Confident Mistakes")
A particularly dangerous failure mode discovered during audit is **overconfident errors** ($P(\hat{y} \mid x) \ge 0.85$):
- In these samples, severe backlighting or lens reflections washed out internal glyphs while preserving outer red circular boundaries. The network stubbornly committed to high-prior classes (e.g. *Speed limit 50*) with $>90\%$ softmax confidence.

---

## 🚗 Why Misclassifications Matter for Self-Driving Cars

In standard consumer applications, a 95% aggregate accuracy is acceptable. In an **Autonomous Vehicle (AV)**, a $5\%$ error rate could mean hundreds of hazardous perception glitches per driving hour.

### 1. Asymmetric Cost of Errors & Safety Criticality
Not all misclassifications carry equivalent risk:

| Error Type | Perception Failure | Autonomous Vehicle Reaction | Safety Severity |
| :--- | :--- | :--- | :--- |
| **Catastrophic** | **Stop Sign (14) $\rightarrow$ Priority Road (12)** | AV fails to yield or brake, entering cross-traffic intersection at speed. | **Severe Collision / Fatal T-Bone Hazard** |
| **Catastrophic** | **Speed Limit 30 (1) $\rightarrow$ Speed Limit 80 (5)** | Vehicle accelerates to 80 km/h in a 30 km/h pedestrian school zone. | **Severe Pedestrian Safety Hazard** |
| **Catastrophic** | **No Entry (17) $\rightarrow$ General Road Sign** | Vehicle drives the wrong way down a one-way street or highway off-ramp. | **Head-on Collision Risk** |
| **High Risk** | **Pedestrian Crossing (27) $\rightarrow$ General Caution (18)** | Vehicle fails to prime brake pressure or decelerate in advance. | **Late Braking / Pedestrian Collision** |
| **High Risk** | **Keep Right (38) $\longleftrightarrow$ Keep Left (39)** | AV turns into the wrong median divider lane or oncoming lane. | **Curb Strike / Wrong-Way Driving** |
| **Low / Benign** | **End of Limit 80 (6) $\rightarrow$ End of All Limits (32)** | Vehicle maintains conservative highway velocity policy. | **Traffic Flow Inefficiency Only** |

### 2. Real-World Environmental Degradation Factors
In operational deployment, AV perception systems experience physical challenges rarely represented in static lab benchmarks:
- **Weather Attenuation**: Heavy rain, snowfall, fog, and spray dramatically attenuate high-frequency spatial gradients, reducing digit contrast.
- **Lighting Dynamics**: Low sun angles (golden hour) cause intense lens flare; sudden dynamic range shifts when leaving tunnels blind standard camera sensors.
- **Motion Blur & Shutter Artifacts**: Camera exposure times at highway speeds (130 km/h) smear small digit features.
- **Occlusions & Physical Perturbations**: Tree branches, snow accumulation on signboards, and **adversarial sticker attacks** (where modest tape patches intentionally manipulate CNN activations into classifying a Stop sign as a 45 mph limit).

### 3. Engineering Safeguards in Autonomous Perception Stacks
To bridge the gap between standalone CNN classifiers and safety-certified production autonomous driving (e.g. ISO 26262 / ISO 21448 SOTIF), modern AV architectures deploy multi-layered defense-in-depth:

1. **Confidence Gating & Rejection Policies**:
   - The system establishes a strict confidence threshold ($\tau = 0.85$) and entropy check. Predictions with $\max P(y \mid x) < \tau$ are flagged as *Uncertain*, commanding the vehicle planning stack to adopt cautious deceleration policies.
2. **Temporal Multi-Frame Voting & Tracking**:
   - A single static camera frame is never allowed to dictate vehicle actuation. Signs are detected and tracked across 15–30 sequential video frames (using Kalman Filters / Bayesian Belief updates). Transient single-frame misclassifications are filtered out by temporal consensus.
3. **Multi-Modal Sensor Fusion & HD Vector Maps**:
   - High-Definition (HD) maps store centimetre-accurate 3D locations of static traffic signs.
   - Visual CNN detections are continuously validated against map priors and confirmed by LiDAR 3D planar geometries.
4. **Uncertainty Estimation & Ensembles**:
   - Using Monte Carlo Dropout or Deep Ensembles to quantify epistemic uncertainty, allowing the system to recognize Out-Of-Distribution (OOD) corrupted signs.

---

## 📚 References & Academic Context

1. **J. Stallkamp, M. Schlipsing, J. Salmen, and C. Igel.** *"Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition."* Neural Networks, 2012.
2. **P. Sermanet and Y. LeCun.** *"Traffic sign recognition with multi-scale Convolutional Networks."* International Joint Conference on Neural Networks (IJCNN), 2011.
3. **K. Eykholt et al.** *"Robust Physical-World Attacks on Deep Learning Visual Classification."* IEEE/CVF CVPR, 2018.
4. **AIML302 Coursework:** Deep Learning and Neural Networks Laboratory Series (Labs 7, 8, 9). Amity University.

---

## 🛠️ Development Notes & Attribution

* **Author's Practical Implementation:** Deep learning architecture formulated on AIML302 neural network principles, GTSRB training pipeline design, per-class error diagnostics, and safety risk evaluation for autonomous driving perception.
* **AI Pair-Programming Contributions:** Assisted in scaffolding the modular repository structure (`src/`), designing data augmentation transforms and synthetic dataset fallbacks, setting up reproducible Jupyter notebook cells with Colab integration, and structuring the autonomous vehicle safety impact analysis.
* **Scope & Academic Intent:** Course project demonstration for AIML302 Deep Learning and Neural Networks, illustrating robust convolutional design, class imbalance handling, and safety-critical vision auditing beyond aggregate metrics.

---

## 📄 License
This project is released under the [MIT License](LICENSE).
