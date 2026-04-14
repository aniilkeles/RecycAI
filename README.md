♻️ RecycAI — AI-Powered Smart Waste Classification

RecycAI is an AI-powered web application that helps users identify waste types and learn how to dispose of them correctly. By leveraging deep learning and computer vision, it promotes environmental awareness and supports sustainable recycling habits.

🌐 Live Demo: https://recycai.net

🚀 Overview

RecycAI allows users to upload an image or capture one using their camera. The system instantly analyzes the image and:

Classifies the type of waste
Provides confidence scores
Indicates whether the item is recyclable
Suggests proper disposal methods

The goal is to make recycling simple, accessible, and intelligent for everyone.

🧠 AI Model

The core of the system is a deep learning model trained using transfer learning.

Architecture: EfficientNet (pretrained)
Framework: PyTorch
Dataset Size: 10,000+ images
Accuracy: ~96%
Classes (8):
Biological
Trash
Battery
Paper
Glass
Cardboard
Metal
Plastic

The model is optimized for real-time inference and deployed via a FastAPI backend.

⚙️ Features
📷 Image upload or real-time camera capture
⚡ Fast AI-powered classification
📊 Confidence score visualization
♻️ Recycling guidance & disposal suggestions
🤖 Integrated chatbot assistant for user questions
🌐 Fully deployed and accessible via web
🏗️ Tech Stack
Backend
FastAPI
PyTorch
Torchvision
Frontend
HTML
CSS
Vanilla JavaScript
AI / ML
EfficientNet (Transfer Learning)
Custom-trained model on waste dataset
📁 Project Structure
Trash_Classification_Web_App/
├── backend/
│   ├── main.py
│   └── model.pth
├── frontend/
│   ├── index.html
│   └── background.jpg
├── class_names.json
├── requirements.txt
└── README.md
🔌 API
POST /predict

Upload an image to classify waste.

Response:

predicted_class → Detected waste type
confidence → Confidence score (0–100)
recyclable → YES / NO / Unknown
suggestion → Disposal recommendation
low_confidence → Indicates uncertain predictions
🎯 How It Works
User uploads or captures an image
Image is sent to the FastAPI backend
The trained EfficientNet model processes the image
Prediction + confidence score is generated
Results and recycling suggestions are displayed instantly
🌍 Vision

RecycAI aims to bridge the gap between artificial intelligence and environmental sustainability. By making waste classification easy and accessible, it encourages individuals to take small but impactful steps toward a cleaner future.

📌 Future Improvements
Mobile application (iOS / Android)
More waste categories
Real-time video classification
Localization (multi-language support)
Integration with smart recycling systems
🤝 Contributing

Contributions, ideas, and feedback are welcome!
Feel free to fork the project or open an issue.
