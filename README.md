# 🐕 Dog Breed Classification Streamlit App

A beautiful and interactive web application for classifying dog breeds using a TensorFlow Lite model. Upload an image of a dog and get instant breed predictions with confidence scores!

## 🚀 Features

- **Interactive Image Upload**: Upload images directly or select from directory
- **Real-time Preview**: See your image before prediction
- **AI-Powered Classification**: Uses TensorFlow Lite model for fast predictions
- **120+ Dog Breeds**: Supports classification of over 120 different dog breeds
- **Confidence Scoring**: Shows prediction confidence percentage
- **Beautiful UI**: Modern, responsive design with custom styling
- **Mobile-Friendly**: Works great on both desktop and mobile devices

## 📋 Prerequisites

Before running the app, make sure you have:

1. **Python 3.8 or higher** installed on your system
2. **pip** package manager
3. The **dog_breed_model.tflite** file in the same directory as the app

## 🛠️ Installation & Setup

### Step 1: Clone or Download the Repository
```bash
# If you have git installed
git clone <repository-url>
cd dog-breed-classification

# Or download and extract the files to a folder
```

### Step 2: Install Dependencies
```bash
# Install required packages
pip install -r requirements.txt
```

**Alternative installation (if requirements.txt doesn't work):**
```bash
pip install streamlit tensorflow Pillow numpy
```

### Step 3: Verify Files
Make sure these files are in your project directory:
- `app.py` (the main Streamlit application)
- `dog_breed_model.tflite` (the AI model file)
- `requirements.txt` (dependencies list)
- `README.md` (this file)

## 🏃‍♂️ Running the App

### Method 1: Using Streamlit Command
```bash
streamlit run app.py
```

### Method 2: Using Python Module
```bash
python -m streamlit run app.py
```

### Step-by-Step Process:

1. **Open Terminal/Command Prompt**
   - Navigate to the project directory where `app.py` is located

2. **Run the Command**
   ```bash
   streamlit run app.py
   ```

3. **Access the App**
   - The app will automatically open in your default web browser
   - If it doesn't open automatically, go to: `http://localhost:8501`

4. **Use the App**
   - Upload a dog image using the file uploader
   - Or select an image from the current directory
   - Preview the image
   - Click the "🎯 PREDICT BREED" button
   - View the prediction results with confidence score

## 📱 How to Use the App

1. **Upload Image**: Use the file uploader to select a dog image (JPG, PNG, BMP formats supported)
2. **Preview**: The image will be displayed for confirmation
3. **Predict**: Click the "PREDICT BREED" button to classify the breed
4. **Results**: View the predicted breed name and confidence percentage
5. **Try Again**: Upload a different image to test more breeds

## 🐕 Supported Dog Breeds

The model can classify **120+ different dog breeds** including:

- **Popular Breeds**: Golden Retriever, Labrador Retriever, German Shepherd, French Bulldog
- **Small Breeds**: Chihuahua, Pug, Yorkshire Terrier, Maltese
- **Large Breeds**: Great Dane, Saint Bernard, Rottweiler, Siberian Husky
- **And many more!**

## 🔧 Troubleshooting

### Common Issues:

1. **"ModuleNotFoundError"**
   ```bash
   # Install missing packages
   pip install streamlit tensorflow Pillow numpy
   ```

2. **"Model file not found"**
   - Ensure `dog_breed_model.tflite` is in the same directory as `app.py`

3. **"Port already in use"**
   ```bash
   # Use a different port
   streamlit run app.py --server.port 8502
   ```

4. **Slow predictions**
   - This is normal for the first prediction (model loading)
   - Subsequent predictions should be faster

### System Requirements:
- **RAM**: Minimum 4GB (8GB recommended)
- **Storage**: At least 100MB free space
- **Internet**: Required for initial package installation

## 🌐 Deployment Options

### Local Development
- Follow the installation steps above
- Perfect for testing and development

### Cloud Deployment
The app can be deployed on:
- **Streamlit Cloud** (streamlit.io)
- **Heroku**
- **Google Cloud Platform**
- **AWS**
- **Azure**

## 📊 Technical Details

- **Model**: TensorFlow Lite (.tflite)
- **Input Size**: 224x224 pixels
- **Framework**: Streamlit + TensorFlow
- **Preprocessing**: Automatic image resizing and normalization
- **Output**: Breed name + confidence score

## 🤝 Contributing

Feel free to contribute to this project by:
- Reporting bugs
- Suggesting new features
- Improving the UI/UX
- Adding more dog breeds
- Optimizing performance

## 📄 License

This project is open source. Please check the repository for license details.

## 👨‍💻 Credits

**Created by: Ankush Kukde**

Connect with the creator:
- 🐙 [GitHub Profile](https://github.com/ankushkukde)
- 💼 [LinkedIn Profile](https://linkedin.com/in/ankushkukde)
- 📁 [Project Repository](https://github.com/ankushkukde/dog-breed-classification)

---

**Enjoy classifying dog breeds! 🐾**
