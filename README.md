# OncoSkin AI

## Project Overview
This project is a Deep Learning based system that detects skin diseases from images using a Convolutional Neural Network (CNN). The main goal of this project is early detection of skin diseases, so that a patient can consult a doctor on time and get better treatment.

## Problem Statement
Skin diseases, especially skin cancer like Melanoma, are dangerous if they are not detected early. Visiting a dermatologist for every small spot is difficult and expensive. This project uses Deep Learning to automatically predict the type of skin disease from a photo of the affected area.

## Dataset
The dataset used in this project is the HAM10000 Skin Lesion Dataset. It contains 10,015 dermatoscopic images of skin lesions with the following 7 classes:

- Actinic Keratoses
- Basal Cell Carcinoma
- Benign Keratosis
- Dermatofibroma
- Melanocytic Nevi
- Melanoma
- Vascular Lesions

Dataset Source: https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000

## Technologies Used
- Python
- TensorFlow and Keras for Deep Learning
- NumPy for image handling
- Google Colab for model training
- Kaggle for dataset
- Gradio for model deployment
- Hugging Face Spaces for live hosting
- GitHub for project hosting

## Project Workflow
1. Data Loading: The HAM10000 dataset was loaded in Google Colab.
2. Data Preprocessing: Images were resized to 224 x 224 and pixel values were normalized.
3. Model Building: A Convolutional Neural Network (CNN) was built for image classification.
4. Model Training: The data was divided into training and testing sets, and the CNN model was trained on skin lesion images.
5. Model Evaluation: The model was evaluated on test data and achieved 77.93% accuracy.
6. Model Saving: The trained model was saved as best_skin_model.h5.
7. Deployment: The trained model was deployed as a live web application using Gradio on Hugging Face Spaces.

## Model Used
A Convolutional Neural Network (CNN) was used in this project because CNNs work best on image data. The convolutional layers automatically learn features like color, edges, shape and texture of the skin lesion, which helps in classifying the disease correctly.

## Deployment

The model was deployed as a live web application using Gradio on Hugging Face Spaces.

**Live App Link:** [Click here to try the app](https://huggingface.co/spaces/Nida-Perveen/OncoSkin-AI)

The app has five tabs:

**1. Predict**
The user uploads a photo of the skin lesion. After clicking the Analyze button, the app instantly predicts the disease name with a confidence percentage, risk level, and the top 4 predictions.

**2. Gallery**
The gallery shows all the scanned images with their predicted disease and confidence score.

**3. Dashboard**
The dashboard shows total scans, average confidence, high risk cases, and model accuracy.

**4. Results**
The results tab shows the history of all predictions with date, time and risk level.

**5. About**
The about tab gives information about the model, its accuracy, and the diseases it can detect.

## Results
The model successfully learned patterns from skin lesion images and achieved 77.93% accuracy on test data. The app predicts the disease along with a confidence score and risk level, for example High Risk for Melanoma and Basal Cell Carcinoma, and Low Risk for benign conditions.

## Conclusion
This project demonstrates how Deep Learning can help in early detection of skin diseases. A deployed model like this can support patients and doctors by giving a quick first opinion, so that serious cases can be treated on time.

## Future Work
- Train the model on a larger dataset to improve accuracy
- Try transfer learning models like EfficientNet and ResNet
- Add Urdu language support in the app
- Add doctor recommendation based on risk level

## Disclaimer
This project is for educational purposes only and is not a medical diagnosis. Please consult a dermatologist for confirmation.

## Author
  Nida Perveen
