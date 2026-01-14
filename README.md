#  Medical X-Ray Pneumonia Detection (PyTorch)

An end-to-end Deep Learning project that classifies Chest X-Ray images as **NORMAL** or **PNEUMONIA** using a Convolutional Neural Network (CNN) built in **PyTorch**.

This project demonstrates a complete production-style pipeline:
- Image preprocessing & augmentation  
- CNN model design  
- Training on GPU (Colab T4)  
- Medical-grade evaluation (Precision, Recall, F1)  
- Best-model checkpointing  
- Inference on new images using a CLI script  

---

##  Features
- Custom CNN built from scratch in PyTorch  
- Data augmentation to reduce overfitting  
- Training & validation pipeline with accuracy tracking  
- Best model saving based on validation performance  
- Confusion Matrix & Classification Report  
- Command-line prediction on any X-Ray image  

---

##  Why this matters (Medical Context)
In medical diagnosis, **Recall is critical** — missing a Pneumonia case can be dangerous.  
This model focuses on strong generalization and high recall for Pneumonia, making it suitable for real-world screening scenarios.

---

##  Training
Open and run:
```
notebooks/training.ipynb
```

---

The notebook:
- Loads the dataset  
- Applies image transforms  
- Trains the CNN on GPU  
- Evaluates on test data  
- Saves the best model to `model/xray_cnn_best.pt`

## Installation
```
pip install -r requirements.txt
```



