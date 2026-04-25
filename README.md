# Face Mask Detection using CNN Models and Live Camera

This project applies three CNN-based transfer learning models for face mask classification using a public Kaggle dataset.

## Models Used
- MobileNetV2
- ResNet50
- InceptionV3

## Dataset
Face Mask Dataset from Kaggle:
https://www.kaggle.com/datasets/omkargurav/face-mask-dataset

## Results

| Model | Validation Accuracy |
|------|----------------------|
| MobileNetV2 | 99.14% |
| ResNet50 | 66.95% |
| InceptionV3 | 99.40% |

The best-performing model was **InceptionV3**, which was used for live camera prediction.

## Live Camera Prediction

The file `livecamera.py` opens the webcam and predicts:

- With Mask
- Without Mask

Press **q** to close the camera window.

## Model File Note

The trained model file (`inception_mask_model.h5`) was not uploaded to GitHub because it exceeds the standard file upload size limit.

To use the project, download or retrain the model using the provided notebook.

## Files Included

- `livecamera.py` → live webcam prediction script  
- `Farah Khaled Ibrahim Assigment.ipynb` → training notebook  
- `README.md` → project documentation

## How to Run

Install required libraries:

```bash
py -m pip install tensorflow opencv-python numpy
