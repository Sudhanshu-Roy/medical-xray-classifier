# Medical X-Ray Pneumonia Detection (PyTorch)

An end-to-end Deep Learning project that classifies Chest X-Ray images as **NORMAL** or **PNEUMONIA** using a Convolutional Neural Network (CNN) built in **PyTorch**.

This project demonstrates a complete production-style pipeline:
- Image preprocessing & augmentation
- CNN model design
- Training on GPU (Colab T4)
- Medical-grade evaluation (Precision, Recall, F1)
- Best-model checkpointing
- A web app for screening new images

---

## Features
- Custom CNN built from scratch in PyTorch
- Data augmentation to reduce overfitting
- Training & validation pipeline with accuracy tracking
- Best model saving based on validation performance
- Confusion Matrix & Classification Report
- Browser screening against a small FastAPI service

---

## Why this matters (Medical Context)
In medical diagnosis, **Recall is critical** — missing a Pneumonia case can be dangerous.
This model focuses on strong generalization and high recall for Pneumonia, making it suitable for real-world screening scenarios.

This is a research demonstration, not a medical device.

---

## Training
From the project root, open and run:

```
notebooks/training.ipynb
```

The notebook:
- Loads the dataset from `data/chest_xray`
- Applies image transforms
- Trains the CNN
- Evaluates on test data
- Saves the best model to `backend/models/xray_cnn_best.pt`

## Installation
Training dependencies:

```
pip install -r requirements.txt
```

The API has its own list in `backend/requirements.txt`.

## Web app

`backend/` serves the model. `frontend/` is the screening page.

### Backend

```
cd backend
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Set `ALLOWED_ORIGINS` to a comma-separated list of exact frontend origins, for example `http://localhost:5173,https://your-app.vercel.app`. `/predict` rejects every other browser origin. `/health` stays open so the host can check that the service is up.

### Frontend

```
cd frontend
npm install
npm run dev
```

The page waits on `/health`, then offers an upload and a few labelled test films. Locally it calls `http://localhost:8000`. On Vercel, set `API_URL` to the deployed backend URL with no trailing slash.

### Deploy
- **Render:** create a web service from this repo. `render.yaml` already uses `backend` as the root, installs `backend/requirements.txt`, and starts `uvicorn`. Set `ALLOWED_ORIGINS` to the frontend origin. Use an instance with at least 2 GB of RAM.
- **Vercel:** set the project root to `frontend`. Set `API_URL` to the Render URL.

## Command-line prediction
From the project root:

```
python predict_xray.py
```

The script loads `backend/models/xray_cnn_best.pt`.
