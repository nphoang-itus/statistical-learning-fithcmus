# Statistical Learning Assignments (FITHCMUS)

This repository contains course assignments and exercises for the Statistical Learning course at the Faculty of Information Technology, Ho Chi Minh University of Science (FITHCMUS). The projects cover fundamental concepts in machine learning and deep learning, including practical implementations and experiments.

## Tech Stack

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&amp;logo=python&amp;logoColor=white">
  <img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&amp;logo=jupyter&amp;logoColor=white">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&amp;logo=numpy&amp;logoColor=white">
  <br>
  <img alt="TensorFlow" src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&amp;logo=tensorflow&amp;logoColor=white">
  <img alt="Keras" src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&amp;logo=keras&amp;logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&amp;logo=scikitlearn&amp;logoColor=white">
</p>

## Repository Structure

- **LA1-LogisticRegression/**  
  Implementation of logistic regression for binary classification.  
  - Includes configuration, training data, model parameters, and evaluation results.
  - Example metrics: Accuracy (0.83), Precision (0.78), Recall (0.91), F1-score (0.84).

- **LA2-MNIST/**  
  Handwritten digit classification on the MNIST dataset using TensorFlow/Keras.  
  - Implements both Logistic Regression and a simple Neural Network (two hidden layers).
  - Contains code, trained models, and result summaries.
  - **Note:** The MNIST data file (`data/mnist.npz`) is not included in this repository due to GitHub's file size limits. To run this lab, download the MNIST dataset file manually:
    1. Download `mnist.npz`: read [https://stackoverflow.com](https://stackoverflow.com/questions/40690203/how-can-i-import-the-mnist-dataset-that-has-been-manually-downloaded#:~:text=1%2018%2029-,Comments,another%20location%20to%20Your%20liking.)
    2. Place the file in the `LA2-MNIST/data/` directory.
  - Example results:  
    | Model    | Accuracy | Precision | Recall | F1-score |
    |----------|----------|-----------|--------|----------|
    | Logistic | 0.9127   | 0.9126    | 0.9127 | 0.9124   |
    | NN       | 0.9773   | 0.9775    | 0.9773 | 0.9773   |

- **LA3-Cifar/**  
  Convolutional Neural Networks for CIFAR-10 image classification.  
  - Implements baseline MLP, CNN, and CNN with data augmentation.
  - Includes learning curves, confusion matrices, and class-wise error analysis.
  - Models trained on 32x32 RGB images across 10 object classes.
  - Example results:  
    | Model      | Accuracy | Precision | Recall | F1-score | Parameters |
    |------------|----------|-----------|--------|----------|-----------|
    | MLP        | 0.5086   | 0.5171    | 0.5086 | 0.5024   | 1,707,274 |
    | CNN        | 0.8407   | 0.8397    | 0.8407 | 0.8393   | 816,938   |
    | CNN + Aug  | 0.8481   | 0.8499    | 0.8481 | 0.8462   | 816,938   |

- **SP1-LinearRegression/**  
  Linear regression assignment, including a Jupyter notebook for data analysis and model training.