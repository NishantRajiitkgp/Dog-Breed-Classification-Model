import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import os

# Page configuration
st.set_page_config(
    page_title="Dog Breed Classification",
    page_icon="🐕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #2E86C1;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #34495E;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-result {
        font-size: 2rem;
        font-weight: bold;
        text-align: center;
        color: #E74C3C;
        background-color: #F8F9FA;
        padding: 1rem;
        border-radius: 10px;
        border: 2px solid #E74C3C;
        margin: 1rem 0;
    }
    .credits-section {
    background-color: #F4F4F4;
    padding: 2rem;
    border-radius: 10px;
    margin-top: 3rem;
    text-align: center;
    }

    /* Credits title */
    .credits-header {
    font-size: 1.8rem;
    font-weight: bold;
    color: #2C3E50;
    margin-bottom: 1rem;
    }

    /* Make "Created by" text black */
    .credits-section p strong {
    color: black;
    }

    /* Link buttons styling */
    .link-button {
    display: inline-block;
    padding: 0.5rem 1rem;
    margin: 0.5rem;
    background-color: #3498DB;
    color: white !important;   /* always white text */
    text-decoration: none;
    border-radius: 5px;
    font-weight: bold;
    transition: background-color 0.3s ease;
    }

    .link-button:hover {
    background-color: #2980B9;
    text-decoration: none;
    color: white !important;   /* stay white on hover */
    }
</style>
""", unsafe_allow_html=True)

# Load TFLite model
@st.cache_resource
def load_model():
    """Load and initialize the TFLite model"""
    try:
        tflite_model_path = 'dog_breed_model.tflite'
        interpreter = tf.lite.Interpreter(model_path=tflite_model_path)
        interpreter.allocate_tensors()
        return interpreter
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

# Dog breeds list (same as in notebook)
dog_breeds = ['Chihuahua', 'Japanese spaniel', 'Maltese dog', 'Pekinese', 'Shih', 'Blenheim spaniel', 'papillon', 'toy terrier',
              'Rhodesian ridgeback', 'Afghan hound', 'basset', 'beagle', 'bloodhound', 'bluetick', 'black', 'Walker hound',
              'English foxhound', 'redbone', 'borzoi', 'Irish wolfhound', 'Italian greyhound', 'whippet', 'Ibizan hound',
              'Norwegian elkhound', 'otterhound', 'Saluki', 'Scottish deerhound', 'Weimaraner', 'Staffordshire bullterrier',
              'American Staffordshire terrier', 'Bedlington terrier', 'Border terrier', 'Kerry blue terrier', 'Irish terrier',
              'Norfolk terrier', 'Norwich terrier', 'Yorkshire terrier', 'wire', 'Lakeland terrier', 'Sealyham terrier',
              'Airedale', 'cairn', 'Australian terrier', 'Dandie Dinmont', 'Boston bull', 'miniature schnauzer',
              'giant schnauzer', 'standard schnauzer', 'Scotch terrier', 'Tibetan terrier', 'silky terrier', 'soft',
              'West Highland white terrier', 'Lhasa', 'flat', 'curly', 'golden retriever', 'Labrador retriever',
              'Chesapeake Bay retriever', 'German short', 'vizsla', 'English setter', 'Irish setter', 'Gordon setter',
              'Brittany spaniel', 'clumber', 'English springer', 'Welsh springer spaniel', 'cocker spaniel', 'Sussex spaniel',
              'Irish water spaniel', 'kuvasz', 'schipperke', 'groenendael', 'malinois', 'briard', 'kelpie', 'komondor',
              'Old English sheepdog', 'Shetland sheepdog', 'collie', 'Border collie', 'Bouvier des Flandres', 'Rottweiler',
              'German shepherd', 'Doberman', 'miniature pinscher', 'Greater Swiss Mountain dog', 'Bernese mountain dog',
              'Appenzeller', 'EntleBucher', 'boxer', 'bull mastiff', 'Tibetan mastiff', 'French bulldog', 'Great Dane',
              'Saint Bernard', 'Eskimo dog', 'malamute', 'Siberian husky', 'affenpinscher', 'basenji', 'pug', 'Leonberg',
              'Newfoundland', 'Great Pyrenees', 'Samoyed', 'Pomeranian', 'chow', 'keeshond', 'Brabancon griffon',
              'Pembroke', 'Cardigan', 'toy poodle', 'miniature poodle', 'standard poodle', 'Mexican hairless', 'dingo',
              'dhole', 'African hunting dog']

def load_and_preprocess_image(img_path):
    """Load and preprocess image for model prediction"""
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0  # Normalize to [0,1]
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    return img_array

def predict_breed(img_array, model, dog_breeds):
    """Predict dog breed using TFLite model"""
    try:
        # Get input and output details
        input_details = model.get_input_details()
        output_details = model.get_output_details()
        
        # Convert to the input type expected by the model
        input_dtype = input_details[0]['dtype']
        img_array = img_array.astype(input_dtype)
        
        # Set input tensor
        model.set_tensor(input_details[0]['index'], img_array)
        
        # Run inference
        model.invoke()
        
        # Get output tensor
        output_data = model.get_tensor(output_details[0]['index'])
        predicted_class_index = np.argmax(output_data)
        confidence = float(np.max(output_data))
        predicted_class_label = dog_breeds[predicted_class_index]
        
        return predicted_class_label, confidence
    except Exception as e:
        st.error(f"Error during prediction: {str(e)}")
        return None, None

def main():
    # Header
    st.markdown('<h1 class="main-header">🐕 Dog Breed Classification</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Upload an image of a dog and discover its breed using AI!</p>', unsafe_allow_html=True)
    
    # Load model
    model = load_model()
    if model is None:
        st.error("Failed to load the TFLite model. Please ensure 'dog_breed_model.tflite' is in the current directory.")
        return
    
    # Create two columns for layout
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📸 Upload Image")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose a dog image...",
            type=['jpg', 'jpeg', 'png', 'bmp'],
            help="Upload an image of a dog to classify its breed"
        )
        
        # Alternative: Select from directory
        st.subheader("Or select from directory:")
        
        # List available images in current directory
        image_files = []
        for file in os.listdir('.'):
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                image_files.append(file)
        
        if image_files:
            selected_file = st.selectbox(
                "Select an image from directory:",
                options=['None'] + image_files,
                help="Choose an image file from the current directory"
            )
        else:
            selected_file = 'None'
            st.info("No image files found in the current directory.")
    
    with col2:
        st.header("🖼️ Image Preview")
        
        # Determine which image to use
        image_to_process = None
        image_source = None
        
        if uploaded_file is not None:
            image_to_process = uploaded_file
            image_source = "uploaded"
        elif selected_file != 'None':
            image_to_process = selected_file
            image_source = "directory"
        
        if image_to_process is not None:
            try:
                # Display the image
                if image_source == "uploaded":
                    img = Image.open(image_to_process)
                    st.image(img, caption="Uploaded Image", use_container_width=True)
                else:  # directory
                    img = Image.open(image_to_process)
                    st.image(img, caption=f"Selected Image: {image_to_process}", use_column_width=True)
                
                # Prediction section
                st.header("🔮 Prediction")
                
                if st.button("🎯 PREDICT BREED", type="primary", use_container_width=True):
                    with st.spinner("Analyzing the image... 🤔"):
                        # Save uploaded file temporarily if needed
                        if image_source == "uploaded":
                            temp_path = f"temp_{uploaded_file.name}"
                            with open(temp_path, "wb") as f:
                                f.write(uploaded_file.getbuffer())
                            img_path = temp_path
                        else:
                            img_path = image_to_process
                        
                        # Preprocess image
                        img_array = load_and_preprocess_image(img_path)
                        
                        # Make prediction
                        predicted_breed, confidence = predict_breed(img_array, model, dog_breeds)
                        
                        # Clean up temporary file
                        if image_source == "uploaded" and os.path.exists(temp_path):
                            os.remove(temp_path)
                        
                        if predicted_breed:
                            st.markdown(
                                f'<div class="prediction-result">🐕 Predicted Breed: {predicted_breed}</div>',
                                unsafe_allow_html=True
                            )
                            st.success(f"Confidence: {confidence:.2%}")
                            
                            # Fun facts section
                            st.balloons()
                            st.info(f"🎉 Great! This looks like a **{predicted_breed}**!")
                        else:
                            st.error("Failed to make prediction. Please try again.")
            
            except Exception as e:
                st.error(f"Error processing image: {str(e)}")
        else:
            st.info("👆 Please upload an image or select one from the directory to get started!")
    
    # Information section
    st.markdown("---")
    st.header("ℹ️ About This App")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **🤖 AI Model**
        - TensorFlow Lite model
        - Trained on 120 dog breeds
        - Optimized for mobile deployment
        """)
    
    with col2:
        st.markdown("""
        **📊 Features**
        - Real-time breed classification
        - Image upload & preview
        - Confidence scoring
        - Mobile-friendly interface
        """)
    
    with col3:
        st.markdown("""
        **🎯 Supported Breeds**
        - 120+ different dog breeds
        - From Chihuahua to Great Dane
        - High accuracy predictions
        """)
    
    # Credits section
    st.markdown("---")
    st.markdown("""
    <div class="credits-section">
        <div class="credits-header">👨‍💻 Credits</div>
        <p><strong>Created by: Ankush Kukde</strong></p>
        <p style="color: black;">Connect with the creator and explore more projects:</p>
        <div>
            <a href="https://github.com/ankush-kukde" class="link-button" target="_blank">
                🐙 GitHub Profile
            </a>
            <a href="https://www.linkedin.com/in/ankush-kukde-420b4825a" class="link-button" target="_blank">
                💼 LinkedIn Profile
            </a>
            <a href="https://github.com/ankush-kukde/Streamlit_App_for-_DBC" class="link-button" target="_blank">
                📁 Project Repository
            </a>
        </div>
        <p style="margin-top: 1rem; font-style: italic; color: black;">
            Please note that this app is for educational purposes only.
            The model is not trained on all the breeds and may not always predict the correct breed.
            <br>Thank you for using the Dog Breed Classification App! 🐾</br>
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar with additional information
    with st.sidebar:
        st.header("🐕 Supported Breeds")
        st.markdown("**Total: 120 breeds**")
        
        # Show some popular breeds
        popular_breeds = ['Golden retriever', 'Labrador retriever', 'German shepherd', 'French bulldog', 
                         'pug', 'beagle', 'Rottweiler', 'Yorkshire terrier', 'Siberian husky', 'Chihuahua']
        
        st.markdown("**Popular breeds include:**")
        for breed in popular_breeds:
            if breed in dog_breeds:
                st.markdown(f"• {breed}")
        
        st.markdown("**And many more!**")
        
        # Instructions
        st.markdown("---")
        st.header("📋 How to Use")
        st.markdown("""
        1. **Upload** an image or select from directory
        2. **Preview** the image
        3. **Click** the PREDICT button
        4. **View** the predicted breed and confidence
        """)
        
        st.markdown("---")
        st.markdown("**💡 Tips:**")
        st.markdown("• Use clear, well-lit images")
        st.markdown("• Ensure the dog is the main subject")
        st.markdown("• JPG, PNG, BMP formats supported")

if __name__ == "__main__":
    main()
