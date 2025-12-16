#  Brain Tumor Detection using Deep Learning

An end-to-end **Brain Tumor Detection system** built using **Convolutional Neural Networks (CNNs)** to classify MRI images into different tumor types. The project includes model training, evaluation, and a **Streamlit web application** for real-time predictions.

---

##  Problem Statement
Manual analysis of brain MRI scans is time-consuming and error-prone. This project aims to **automate brain tumor classification** using deep learning to assist medical professionals in faster and more accurate diagnosis.

---

##  Tumor Classes
- Glioma
- Meningioma
- Pituitary Tumor
- No Tumor

---

##  Tech Stack
- **Python**
- **TensorFlow / Keras**
- **NumPy**
- **OpenCV**
- **Streamlit**
- **Git & GitHub**

---

##  Project Structure
Brain-Tumor-Detection/
│
├── app.py # Streamlit web app
├── train.py # Model training script
├── model.py # CNN architecture
├── utils.py # Helper functions
├── requirements.txt # Dependencies
├── README.md
└── dataset/ # (Ignored in Git)


##  Dataset
**Brain Tumor MRI Dataset** from Kaggle  
🔗 https://www.kaggle.com/datasets/bilalakgz/brain-tumor-mri-dataset

> The dataset is **not included** in this repository due to size limitations.  
> Download it manually and place it inside the `dataset/` folder.

---

##  How to Run the Project

###  Clone the Repository

git clone https://github.com/raniamula/Brain-Tumor-Detection.git
cd Brain-Tumor-Detection

pip install -r requirements.txt
 Train the Model

python train.py
This will generate:


brain_tumor_model.h5
 Run the Web App
bash
Copy code
python -m streamlit run app.py
Open the browser at:

arduino
Copy code
http://localhost:8501
 Model Performance
Training Accuracy: ~93%

CNN trained on 224×224 MRI images

Data augmentation applied to reduce overfitting

 Features
Upload MRI image

Real-time tumor classification

Confidence score for prediction

Clean UI using Streamlit

 Disclaimer
This project is for educational purposes only and should not be used as a medical diagnostic tool.

 Author
Rani Amula
 Aspiring Data Analyst / Data Scientist
🔗 GitHub: https://github.com/raniamula
 If you like this project
Give it a star ⭐ and feel free to fork!

