♻️ RecycAI — AI-Powered Smart Waste Classification

RecycAI is an AI-powered waste classification platform that turns any device into a smart recycling assistant. By leveraging deep learning and computer vision, it helps users identify waste types instantly and learn how to dispose of them correctly.

🌐 Live Demo: https://recycai.net

🌍 Why This Matters

Incorrect waste sorting is one of the biggest challenges in modern recycling systems.
Contaminated recycling streams reduce efficiency and increase environmental damage.

RecycAI solves this problem by helping users make correct disposal decisions instantly — making recycling more accurate, accessible, and impactful.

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
📦 Classes (8)
Biological
Trash
Battery
Paper
Glass
Cardboard
Metal
Plastic

The model is optimized for real-time inference and deployed via a FastAPI backend.

🧪 Model Training Details
Transfer learning with pretrained EfficientNet weights
Data augmentation:
Rotation
Flipping
Brightness adjustments
Optimized for fast and accurate predictions
Trained on a custom waste dataset (10k+ images)

The final model achieves ~96% accuracy and is production-ready.

⚡ Features
📷 Image upload or real-time camera capture
⚡ Fast AI-powered classification (<1s inference)
📊 Confidence score visualization
♻️ Recycling guidance & disposal suggestions
🤖 Integrated chatbot assistant
🌐 Fully deployed and accessible via web
🤖 AI Assistant

RecycAI includes an integrated chatbot that helps users:

Understand recycling rules
Learn environmental impact
Ask questions about waste types

This transforms the platform from a simple classifier into an interactive learning system.

📊 Performance
Metric	Value
Accuracy	~96%
Classes	8
Inference	<1s
Dataset Size	10k+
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
Custom-trained model
☁️ Deployment
Backend served via FastAPI
Model runs with real-time inference
Frontend deployed as a web application
Accessible globally via: https://recycai.net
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
📌 Future Improvements
📱 Mobile application (iOS / Android)
🎥 Real-time video classification
🌍 Multi-language support
♻️ Smart recycling system integrations
📊 Advanced analytics dashboard
🤝 Contributing

Contributions, ideas, and feedback are welcome!
Feel free to fork the project or open an issue.
