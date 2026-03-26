# ♻️ Trash Classification Web App

AI-powered waste classification using MobileNetV2 (PyTorch). Upload an image of waste to identify its type, check recyclability, and get disposal suggestions.

## 📁 Project Structure

```
Trash_Classification_Web_App/
├── backend/
│   ├── main.py          # FastAPI server
│   └── model.pth        # Your trained MobileNetV2 weights
├── frontend/
│   ├── index.html       # UI (HTML + CSS + JS)
│   └── background.jpg   # Background image
├── class_names.json     # ["cardboard","glass","metal","paper","plastic","trash"]
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### 1. Place your model

Copy your trained `model.pth` file into the `backend/` folder.

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the server

```bash
uvicorn backend.main:app --reload --port 8000
```

### 4. Open in browser

Navigate to **http://localhost:8000**

## 🔌 API

### `POST /predict`

Upload an image file to get a prediction.

| Field             | Type   | Description                                |
|-------------------|--------|--------------------------------------------|
| `predicted_class` | string | One of the 6 trash classes                 |
| `confidence`      | float  | Confidence percentage (0–100)              |
| `recyclable`      | string | `YES`, `NO`, or `Unknown`                 |
| `suggestion`      | string | Disposal / recycling tip                   |
| `low_confidence`  | bool   | `true` if confidence < 40%                 |

## 🛠 Tech Stack

- **Backend**: FastAPI + PyTorch + torchvision
- **Frontend**: HTML + CSS + Vanilla JS
- **Model**: MobileNetV2 (custom-trained on 6 trash classes)
