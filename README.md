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
├── main.py                              # Localhost Web UI launcher (auto-opens browser)
├── GTSRB_Traffic_Sign_Classifier.ipynb  # Interactive, self-contained Google Colab / Jupyter Notebook
├── README.md                            # Comprehensive project report and documentation
├── LICENSE                              # MIT License
├── requirements.txt                     # Python dependencies
├── .gitignore                           # Git ignore rules
├── demo_infer.py                        # Quick CLI single-image inference script
├── templates/
│   └── index.html                       # Web UI (Classifier, Logs page, Model & Safety Audit)
├── outputs/                             # Generated training & evaluation plots
│   ├── training_curves.png              # Train/validation loss and accuracy over 15 epochs
│   ├── per_class_accuracy.png           # Sorted recall across all 43 classes
│   ├── confusion_matrix.png             # 43x43 normalized confusion matrix
│   └── misclassified_examples.png       # Sample misclassified signs with confidence scores
├── presentation/                        # Team presentation slides (Beamer / LaTeX)
│   └── gtsrb_presentation.tex           # AIML302 presentation with experimental results
├── src/                                 # Modular Python source library
│   ├── __init__.py                      # Package entry point
│   ├── config.py                        # Hyperparameters, directories, class taxonomy
│   ├── dataset.py                       # GTSRB loader, transforms & synthetic fallback
│   ├── model.py                         # TrafficSignCNN architecture with feature hooks
│   ├── train.py                         # Training loop, evaluation, checkpointing
│   ├── evaluate.py                      # Error analysis, per-class recall, AV safety audit
│   ├── visualize.py                     # Plotting (learning curves, confusion matrix, errors)
│   └── web_app.py                       # Flask server, URL/PC upload inference & event logger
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

### 2. Launch the Interactive Web UI (Recommended for Testing)

Run the main entry point to launch the localhost web dashboard (opens automatically in your browser):
```bash
python main.py
```
- **Sign Classifier (`/`):** Drag & drop or browse an image from your PC, paste a direct image URL, or **search web images** (Wikimedia/Openverse built-in, optional Google Custom Search API, 5 quick sign presets + expandable 43-sign catalog) and click any thumbnail to run the CNN immediately with Top-5 probabilities, `32×32` input preview, and `>= 85%` AV confidence gating.
- **Logs Page (`/logs`):** Separate section showing timestamped inference events, confidence gate decisions, latency, errors, filtering, and JSONL export.
- **Model & Safety Audit:** Interactive view of the test metrics and evaluation plots.

### 3. Run Interactive Jupyter Notebook

Launch Jupyter or Google Colab and open `GTSRB_Traffic_Sign_Classifier.ipynb`:
```bash
jupyter notebook GTSRB_Traffic_Sign_Classifier.ipynb
```

### 4. Run via Command Line Interface (CLI)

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

## 📊 Experimental Results & Evaluation

Trained for **15 epochs** (`batch_size=64`, `lr=0.001`, Adam optimizer with `ReduceLROnPlateau`) on the official GTSRB split (**22,644** training / **3,996** validation / **12,630** test images) with `675,595` trainable parameters:

| Metric | Observed Result |
| :--- | :--- |
| **Test Set Overall Accuracy** | **98.67%** (`12,462 / 12,630` correct, `168` misclassified) |
| **Macro Recall (Mean Per-Class Accuracy)** | **98.07%** |
| **Best Validation Checkpoint** | **Epoch 15** — Val Accuracy **99.75%**, Val Loss `0.0092` |
| **Worst Performing Class** | `[22] Bumpy road` — **78.3%** (`N=120`) |
| **Second Worst Class** | `[41] End of no passing` — **83.3%** (`N=60`) |
| **Confident Errors ($\ge 85\%$ softmax)** | **36** (`24` errors exceeded `90%` confidence) |
| **AV Safety Audit Breakdown** | **3** Critical / **72** High-Risk / **93** Moderate |

### Learning Curves & Per-Class Recall

![Training and Validation Curves](outputs/training_curves.png)

* **Smooth Convergence:** Validation accuracy reaches `99.75%` at epoch 15 without overfitting.
* **Safety-Critical Classes:** `[14] Stop` and `[17] No entry` both achieved **100.0%** test recall, while 41 of 43 classes exceeded `90%` recall.

![Per-Class Accuracy Sorted](outputs/per_class_accuracy.png)

---

## 🔍 In-Depth Error Analysis & Misclassifications

The **12,630-image** test set was evaluated via `scripts/evaluate.py` to produce a full `43×43` normalized confusion matrix, top confused sign pairs, and high-confidence failure inspection.

![Normalized Confusion Matrix](outputs/confusion_matrix.png)

### 1. Most Frequently Confused Sign Pairs (Observed)

| Rank | True Class | Predicted Class | Errors | Class Error Rate |
| :---: | :--- | :--- | :---: | :---: |
| **1** | `[22] Bumpy road` | `[25] Road work` | `22` | `18.3%` |
| **2** | `[18] General caution` | `[31] Wild animals crossing` | `19` | `4.9%` |
| **3** | `[12] Priority road` | `[15] No vehicles` | `13` | `1.9%` |
| **4** | `[6] End of speed limit (80km/h)` | `[20] Dangerous curve to the right` | `12` | `8.0%` |
| **5** | `[41] End of no passing` | `[9] No passing` | `10` | `16.7%` |

* **Triangular Hazard Clustering:** `[22] Bumpy road` and `[25] Road work` share red triangular borders and complex dark inner silhouettes; at $32\times32$ resolution, low-contrast or shadowed frames blur internal symbols together.
* **Derestriction Confusion:** `[41] End of no passing` is confused with `[9] No passing` (`16.7%` of its test instances) when faded diagonal bars reduce contrast against the circular disc.

### 2. High-Confidence Failures ("Confident Mistakes")
Out of **168** total misclassifications, **36** occurred with $\ge 85\%$ softmax confidence (**24** above $90\%$):
- Notable examples include `[2] Speed limit (50km/h) -> [1] Speed limit (30km/h)` (`100.0%` confidence), `[4] Speed limit (70km/h) -> [7] Speed limit (100km/h)` (`99.9%` confidence), and `[22] Bumpy road -> [25] Road work` (`99.7%` confidence).
- Among the **3 Critical** safety-audit failures, `[13] Yield` was twice misclassified at low confidence (`38.3%` as *End of all limits*, `18.3%` as *Ahead only*) and `[2] Speed limit (50km/h)` once as `[4] Speed limit (70km/h)` (`36.9%` confidence) — illustrating why **confidence gating ($\tau = 0.85$)** immediately catches low-confidence critical errors.

![Sample Misclassified Traffic Signs](outputs/misclassified_examples.png)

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
