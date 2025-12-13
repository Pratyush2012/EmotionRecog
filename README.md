**🎙️ Speech Emotion Recognition (Speaker-Independent)**

This project implements a speech emotion recognition system using classical machine learning techniques on the TESS (Toronto Emotional Speech Set) dataset.
The focus is on realistic evaluation, avoiding common pitfalls such as speaker leakage, and demonstrating a complete ML pipeline from raw audio to evaluation.


**📌 Project Overview**

Human emotions influence speech prosody through changes in pitch, energy, and spectral characteristics.
In this project, we classify emotional states from speech signals using:

MFCC-based audio features

Support Vector Machine (SVM) classifier

Speaker-independent evaluation using GroupKFold

The goal is not to maximize headline accuracy, but to build a robust and honest ML system that generalizes to unseen speakers.


**🗂️ Dataset**

- Dataset: TESS (Toronto Emotional Speech Set)

- Speakers: 2 (OAF, YAF)

- Emotions:
  - angry, disgust, fear, happy, neutral, sad, surprise

- Samples: ~5600 audio clips (WAV)

Each speaker utters the same set of sentences across different emotions, making speaker leakage a serious risk if not handled correctly.


**⚠️ Data Leakage & Evaluation Strategy**

A naive random train/test split leads to near-perfect accuracy (>99%), caused by the model learning speaker identity and recording conditions, not emotion.

To prevent this, we use:

✅ Speaker-Independent Evaluation

- GroupKFold cross-validation

- All samples from one speaker are held out during testing

- Ensures the model is evaluated on completely unseen speakers

This mirrors real-world deployment scenarios.


**🔊 Feature Extraction**

Audio features are extracted using librosa:

- 40 Mel-Frequency Cepstral Coefficients (MFCCs)

- Per-coefficient mean and standard deviation

- Final feature vector: 80 dimensions

* MFCC mean (40) + MFCC std (40) → 80-D feature vector

This representation reduces overfitting compared to flattening full MFCC time matrices.


**🤖 Model**

- Classifier: Support Vector Machine (SVM)

- Kernel: RBF

- Pipeline:

  - StandardScaler

  - SVC (C = 3.0, gamma = "scale")

 
**📊 Results**

Speaker-Independent Accuracy (GroupKFold, 2 folds):

- Mean accuracy: ~57%

- Chance level (7 classes): ~14%

- Despite being lower than naive splits, this result reflects true generalization performance and is significantly above chance.

- Confusion analysis shows that acoustically similar emotions (e.g., disgust vs surprise) are the most challenging.


**🛠️ Technologies Used**

- Python

- NumPy, Pandas

- Librosa

- Scikit-learn

- Matplotlib / Seaborn

- Jupyter Notebook

**🚀 Future Improvements**

- Add delta and delta-delta MFCC features

- Train a CNN on MFCC time-frequency representations

- Extend evaluation to larger multi-speaker datasets (e.g., CREMA-D)

- Deploy as a lightweight inference script

- Deploy a web app using react as front-end


