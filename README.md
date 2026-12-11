# Statistical Learning Assignments

A collection of FIT@HCMUS experiments for classification and regression. It includes handwritten-digit classification, CIFAR-10 image classification, and a decision tree for text-based file formats.

![Normalized confusion matrix for the CIFAR-10 CNN with data augmentation](LA3-Cifar/figures/cnn_aug_normalized_confusion_matrix.png)

[CIFAR-10 result tables](LA3-Cifar/results/) · [MNIST result tables](LA2-MNIST/results/) · [Decision tree report](SP2-DecisionTreeClassifier/README.md)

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

## Experiments

| Project | What it covers | Start here |
| --- | --- | --- |
| LA1 | Binary logistic regression with feature mapping | [Implementation and metrics](LA1-LogisticRegression/23120264/) |
| LA2 | Logistic regression and a small neural network on MNIST | [Assignment](LA2-MNIST/assignment.md) |
| LA3 | MLP, CNN, and CNN with augmentation on CIFAR-10 | [Assignment](LA3-Cifar/assignment.md) and [figures](LA3-Cifar/figures/) |
| SP1 | Linear regression and exploratory analysis | [Jupyter notebook](SP1-LinearRegression/LinearRegression.ipynb) |
| SP2 | Decision tree for text-based file format classification | [Pipeline and results](SP2-DecisionTreeClassifier/README.md) |

## Reproduce the CIFAR-10 experiment

Use Python 3.11 or 3.12 with TensorFlow 2.18. The following installs the common packages for a CPU run. See [lab requirements](LA3-Cifar/requirements.txt) for the Metal configuration.

~~~sh
cd LA3-Cifar
python -m venv .venv
source .venv/bin/activate
python -m pip install tensorflow==2.18.0 numpy scikit-learn matplotlib
python main.py configure --dataset cifar10
python main.py train --model cnn_aug --cpu
python main.py test --model cnn_aug --cpu
~~~

The figure and results linked above are checked-in coursework results. The dataset preparation step fetches CIFAR-10 before training.
