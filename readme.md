# **Intent Classification & Out-of-Scope Detection on CLINC150**

This project evaluates the **CLINC150 dataset**, a widely used benchmark for intent classification and out-of-scope (OOS) detection in task-oriented dialogue systems. CLINC150 contains **150 diverse user intents** across multiple domains—including banking, credit cards, travel, utilities, and general chit-chat—alongside a dedicated set of **OOS queries** representing utterances that do not belong to any supported intent.

The project centers on the two core components of robust intent-understanding pipelines:

* **Intent Classification** — assigning one of 150 supported intents to an in-domain user utterance
* **Out-of-Scope Detection (OOS)** — identifying queries the system *cannot* safely map to any known intent, a critical capability for real-world assistants

Beyond baseline modeling, the project emphasizes **duplicate-free preprocessing, few-shot generalization, outlier exposure (OE), and multiple OOS detection strategies**—including energy-based scoring, Mahalanobis distance, and prototype similarity. The goal is to build a **realistic, reproducible pipeline** demonstrating how modern systems can accurately classify known intents while safely rejecting unsupported queries.

# ⭐ **Results Summary**

| Task                                                | Model          | Metric   | Score      |
| --------------------------------------------------- | -------------- | -------- | ---------- |
| Intent Classification (Full Data)                   | BERT-base      | Accuracy | **96.31%** |
| Intent Classification (Few-Shot, 50 samples/intent) | BERT-base      | Accuracy | **95.67%** |
| OOS Detection (Energy Score)                        | BERT-base (OE) | AUROC    | **0.977**  |
| OOS Detection (Mahalanobis)                         | BERT-base (OE) | AUROC    | **0.980**  |

# **Dataset Citation**

> [CLINC150 - UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/570/clinc150)

# **Dataset Overview**

The CLINC150 dataset contains user utterances annotated for **intent classification**, along with a dedicated set of **Out-of-Scope (OOS)** examples. Its balanced structure and explicit OOS splits make it ideal for benchmarking both supervised intent models and robust OOS detection methods.

### **1. In-Domain Intent Classification**

* **150 intent classes**
* **Perfectly balanced**: each intent has **100 train**, **20 val**, and **30 test** samples
* Each utterance maps to **exactly one** in-domain intent

| Split | # Samples | # Intents | Notes                  |
| ----- | --------- | --------- | ---------------------- |
| Train | 15,000    | 150       | 100 samples per intent |
| Val   | 3,000     | 150       | 20 samples per intent  |
| Test  | 4,500     | 150       | 30 samples per intent  |

### **2. Out-of-Scope (OOS) Samples**

CLINC150 also includes utterances that **do not belong to any in-domain intent**, enabling evaluation of a model’s ability to *reject unknown queries*.

| Split     | # OOS Samples |
| --------- | ------------- |
| OOS Train | 100           |
| OOS Val   | 100           |
| OOS Test  | 1,000         |

These examples span arbitrary conversational topics, making them valuable for training and evaluating realistic OOS detection methods.

# **PART I — Intent Classification**

## **1. Summary**

This section covers the **intent classification pipeline** for the **150-class CLINC150 benchmark**, evaluated under:

* **Few-shot settings:** 10, 20, 30, 40, 50 samples per intent
* **Full-data setting:** all 15,000 training examples

All experiments use the **cleaned, deduplicated, leakage-free dataset** and the official validation/test splits.

## **2. Data Cleaning & Preprocessing**

CLINC150 is already well-formatted and lowercased, so preprocessing focuses on ensuring a **strictly leakage-free evaluation**, which is especially important for few-shot experiments:

* Removal of **within-split duplicates**
* Removal of **cross-split duplicates** (train ↔ val ↔ test)
* Consistent tokenization across all runs
* Construction of few-shot subsets using stratified sampling

These steps ensure a **fair, reproducible, and leakage-free** set of experiments.

## **3. Modeling Approach**

* **Backbone:** `bert-base-uncased`
* **Head:** Linear classification layer on `[CLS]`
* **Loss:** Cross-entropy
* **Optimizer:** AdamW
* **Scheduler:** Linear decay with warmup
* **Early Stopping:** Patience = 3 (macro-F1 monitored)
* **Input Length:** 64 tokens
* **Evaluation Metrics:** Accuracy, macro-F1, full classification report

Hyperparameters were optimized on the full-data setting and then reused for all few-shot experiments for consistency. Each few-shot run is trained from scratch to avoid cross-condition contamination.

## **4. Results**

| Training Size  | Accuracy   | Macro-F1   |
| -------------- | ---------- | ---------- |
| **10-shot**    | 90.38%     | 90.31%     |
| **20-shot**    | 92.82%     | 92.75%     |
| **30-shot**    | 94.04%     | 93.98%     |
| **40-shot**    | 94.87%     | 94.84%     |
| **50-shot**    | 95.67%     | 95.65%     |
| **Full (15k)** | **96.31%** | **96.29%** |

Even under low-resource conditions (20–50 examples per intent), BERT shows strong generalization. Performance stabilizes near expected benchmarks at full scale, benefiting from CLINC150’s balanced sampling and clean structure.

# **PART II — Out-of-Scope Detection**

Modern intent classification systems deployed in real applications (banking assistants, customer-support chatbots, enterprise helpdesks) must safely detect when a user query **does not belong to any supported intent**. The CLINC150 dataset provides Out-of-Scope (OOS) examples explicitly for this purpose, making it ideal for studying realistic OOS detection pipelines.

This section walks through:

1. **Outlier Exposure (OE)** – training-time uncertainty regularization
2. **Baseline confidence methods** – MSP, MaxLogit, ODIN
3. **Energy-based detection**
4. **Mahalanobis distance detection**
5. **Prototype similarity scoring**

Each is evaluated using:

* **Full Model** (trained only on in-domain intents)
* **OE Model** (trained with Outlier Exposure)

## **1. Why OOS Detection Is Not “Just a 151st Intent”**

Unlike standard closed-set classification, OOS detection is an **open-set problem**: the system must recognize when an input lies *outside* the distribution of its 150 supported intents. Treating OOS as a simple “151st class” fails in practice because OOS space is **unbounded**—there are infinitely many ways a query can be out-of-domain, but the dataset provides only a tiny sample. A model trained to classify OOS as another label will simply memorize the provided examples rather than learning the broader concept of *“reject anything that does not resemble known intents.”*

Effective OOS detection instead requires modeling the **geometry of in-domain representations**—identifying when an input *fails to align* with any of the 150 intent manifolds. The methods in this section (OE, energy scoring, Mahalanobis distance, prototype similarity) are designed specifically for this **distributional** formulation of OOS uncertainty.

## **2. Outlier Exposure (OE)**

### **What is OE?**

Outlier Exposure trains the classifier to intentionally produce **uniform, low-confidence predictions** for OOS sentences, reducing the model's tendency to make overconfident mistakes. The model sees OOS text during training but **without labels**. This teaches it to:

* remain **uncertain** on unfamiliar inputs
* avoid confidently forcing OOS queries into known classes

This directly reduces the overconfidence problem found in transformers.

### **How OE Was Implemented**

We trained a second classifier with two components:

* **ID Loss:** standard supervised loss on 150 intents
* **OE Loss:** an uncertainty-maximization loss encouraging *flat* predictions for OOS samples

A weighting factor (λ = 0.5) controls how strongly the model learns from OOS uncertainty, following the recommendation in *Hendrycks et al., 2019 ("Deep Anomaly Detection with Outlier Exposure")*.

This preserves in-domain performance while improving OOS separability.

### **ID Performance (for reference)**

| Model          | Accuracy | Macro-F1 |
| -------------- | -------- | -------- |
| **Full Model** | 96.31%   | 96.29%   |
| **OE Model**   | 96.02%   | 95.99%   |

The slight decrease in ID accuracy is the expected trade-off for gaining much more reliable uncertainty calibration.

## **3. Confidence-Based Baselines (MSP, MaxLogit, ODIN)**

These classic baselines use only **logits** or **softmax** outputs, not embeddings.

**MSP (Max Softmax Probability)**

* Assumes OOS samples produce lower max-softmax scores.

**MaxLogit**

* Uses raw logits; avoids softmax normalization.

**ODIN**

* Temperature scaling
* Optional adversarial perturbation
* Designed to accentuate differences between ID and OOS

### **Results (Full Model vs OE Model)**

| Method          | Model | Precision | Recall | F1    | AUROC |
| --------------- | ----- | --------- | ------ | ----- | ----- |
| **MSP**         | Full  | 0.181     | 1.00   | 0.307 | 0.036 |
| MSP             | OE    | 0.181     | 1.00   | 0.307 | 0.029 |
| **MaxLogit**    | Full  | 0.181     | 1.00   | 0.307 | 0.030 |
| MaxLogit        | OE    | 0.181     | 1.00   | 0.307 | 0.023 |
| **ODIN (Temp)** | Full  | 0.181     | 1.00   | 0.307 | 0.030 |
| ODIN (Temp)     | OE    | 0.181     | 1.00   | 0.307 | 0.022 |
| **ODIN (Full)** | Full  | 0.181     | 1.00   | 0.307 | 0.029 |
| ODIN (Full)     | OE    | 0.181     | 1.00   | 0.307 | 0.022 |

**Interpretation:**
These methods struggle on CLINC150 because the OOS utterances are linguistically very similar to in-domain queries. Because confidence scores are tied to the model’s *in-distribution calibration*, they fail to capture deeper representational differences—especially when OOS text is intentionally phrased to resemble real user queries.

## **4. Energy-Based OOS Detection**

Energy is computed directly from logits and does not depend on softmax probabilities, following the formulation introduced by *Liu et al., 2020 ("Energy-Based Out-of-Distribution Detection")*.

Lower energy = ID
Higher energy = OOS

### **Results**

| Model          | Precision | Recall | F1    | AUROC |
| -------------- | --------- | ------ | ----- | ----- |
| **Full Model** | 0.785     | 0.863  | 0.822 | 0.970 |
| **OE Model**   | 0.846     | 0.852  | 0.849 | 0.977 |

**Interpretation:**
Energy is dramatically better than MSP/ODIN. OE provides a meaningful boost, making energy one of the best-performing methods overall.

## **5. Mahalanobis Distance**

This method operates on **embedding space**, not logits.

Process:

1. Extract `[CLS]` embeddings for all training samples
2. Compute a prototype (mean vector) for each of the 150 intents
3. Estimate a shared covariance across embeddings
4. For each input, compute the **distance to the nearest class prototype**

Large distance → more likely OOS.

### **Results**

| Model          | Precision | Recall | F1    | AUROC |
| -------------- | --------- | ------ | ----- | ----- |
| **Full Model** | 0.840     | 0.843  | 0.841 | 0.975 |
| **OE Model**   | 0.867     | 0.861  | 0.864 | 0.980 |

**Interpretation:**
Mahalanobis is the strongest and most stable OOS method in this project. OE improves it even further by regularizing the embedding space.

## **6. Prototype Similarity**

This method uses:

* the cosine similarity between a sample’s embedding and the nearest class prototype.

Low similarity → likely OOS.

### **Results**

| Model          | Precision | Recall | F1    | AUROC |
| -------------- | --------- | ------ | ----- | ----- |
| **Full Model** | 0.181     | 0.999  | 0.307 | 0.028 |
| **OE Model**   | 0.181     | 0.999  | 0.307 | 0.023 |

![Mahalanobis Confusion Matrix OE Model](oos_matrix.png)

**Interpretation:**
This method collapses on CLINC150. ID and OOS embeddings are too close, so prototype similarity cannot distinguish them. Prototype similarity performs best when semantic clusters are widely separated in embedding space. CLINC150’s intents are narrow and overlapping, causing prototypes to collapse toward one another—making cosine similarity ineffective for OOS separation.

## **7. Notes on Class Balance in OOS Evaluation**

While evaluating OOS detection on CLINC150, it is important to note that the **ID test set contains 4,500 samples**, whereas the **OOS test set contains 1,000 samples**. This introduces a moderate class imbalance in the evaluation split. However:

* the imbalance is **not extreme** (roughly 4.5:1),
* OOS detection metrics such as **AUROC** and **F1 at optimal threshold** remain **robust to label skew**,
* the confusion matrix confirms that the model is not simply gaming the distribution by predicting everything as ID.

As a result, the observed improvements—particularly for **Energy** and **Mahalanobis** scoring—represent **genuine separation** between ID and OOS distributions rather than artifacts of class imbalance. This aligns with the intended evaluation protocol for CLINC150 and supports the conclusion that the learned representations meaningfully distinguish in-domain utterances from out-of-scope queries.

# **How to Use This Repository**

1. **Install dependencies**

```bash
pip install -r requirements.txt
```

2. **Run the Complete Pipeline**

Execute notebooks **in order**:

```
01_Preprocessing.ipynb 
02_EDA.ipynb 
03_Full_Pipeline.ipynb  
04_Few_Shot_Pipeline.ipynb  
05_Intent_Evaluation.ipynb  
06_Outlier_Exposure.ipynb
07_OOS_Baseline.ipynb
08_OOS_Energy.ipynb
09_OOS_Mahalanobis.ipynb
10_OOS_Prototype_Similarity.ipynb
```

# **Conclusion**

This project delivers a complete pipeline for **intent classification** and **Out-of-Scope (OOS) detection** on CLINC150. BERT achieves strong performance even in few-shot settings, and full-data training stabilizes at high accuracy and macro-F1.

The OOS component is the key contribution: we benchmark multiple detection strategies and show that **confidence-based methods (MSP, MaxLogit, ODIN)** fail on CLINC150, while **energy scoring** and **Mahalanobis distance** provide clear, reliable separation between ID and OOS inputs. **Outlier Exposure (OE)** further improves uncertainty calibration with only a minor trade-off in ID accuracy.

Overall, the project demonstrates how to move beyond simple intent classifiers toward **deployment-ready, safety-aware intent understanding**, where the system not only predicts *what* the user wants but also knows *when it shouldn’t answer at all*.