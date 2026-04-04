# DSMOTE: Density-Aware SMOTE for Imbalanced Learning

Official implementation of the paper:

**"A Hybrid Oversampling Framework for Addressing Class Imbalance in Network Intrusion Detection Systems Using Dynamic SMOTE (DSMOTE)"**

---

Check Visulaization: https://huggingface.co/spaces/eyad222/DSMOTE


![VIS](DEMO.gif)


## Overview

Class imbalance is a major challenge in Machine Learning, especially in Network Intrusion Detection Systems (NIDS), where minority attack classes are often underrepresented.

DSMOTE (Dynamic SMOTE) is a **density-aware oversampling algorithm** designed to improve minority class learning while avoiding noise and overfitting.

---

## Key Features

- ✔ Majority class reduction  
- ✔ PCA-based dimensionality reduction  
- ✔ KMeans clustering per class  
- ✔ Density-aware synthetic sample generation  
- ✔ Noise filtering using local distance constraints  
- ✔ Automatic class weight computation  

DSMOTE improves upon traditional methods such as SMOTE, Borderline-SMOTE, and ADASYN.

---

## Installation

```bash
pip install -r requirements.txt


## Citation

@article{dsmote2026,
  title={A Hybrid Oversampling Framework for Addressing Class Imbalance in Network Intrusion Detection Systems Using Dynamic SMOTE},
  author={Dr Wael.F.ElSersy, Eyad Magdy Kamal},
  year={2026}
}
