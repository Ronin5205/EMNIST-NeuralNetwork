# Handwritten Character Recognition Neural Network (C++)

A handwritten character recognition neural network built completely from scratch in C++, trained using the MNIST and EMNIST datasets.

This project was created to better understand how neural networks work internally instead of relying entirely on high-level machine learning frameworks. The implementation covers the full pipeline, from forward propagation and backpropagation to live browser-based predictions through a custom UI.

Inspired by Sebastian Lague’s neural network series:
https://www.youtube.com/watch?v=hfMk-kjRv4c

---

# Training and Testing Instructions

To train or test a model on a dataset, place the required CSV files inside the model trainer build directory.

The CSV files must use the correct filenames and format expected by the trainer. The current setup expects strict dataset naming and structure, so make sure the files are placed correctly before running the trainer.

## Supported Datasets

The trainer is currently set up for:

- MNIST
- EMNIST

## Using the Pre-Trained Model

If you do not want to train a model yourself, you can directly use the application with the pre-trained model included in the repository.

## Training a Different Model

If you want to train a model other than the included MNIST or EMNIST setup, you will need to:

1. Update the model/dataset configuration in `main_threaded.cpp`
2. Change the model name/output filename where required
3. Rebuild the trainer using CMake
4. Place the new dataset CSV files in the trainer build directory using the expected format
5. Run the trainer again to generate the new model

This project currently uses a simple fixed training setup rather than a fully configurable training system.

---

# Features

* Neural network implementation written entirely in C++
* Forward propagation and backpropagation
* Custom activation functions
* Gradient descent training
* MNIST digit recognition
* EMNIST handwritten letter recognition
* Model save/load system
* Multithreaded training
* Real-time browser-based drawing interface
* Live prediction confidence scores
* Native C++ backend connected with WebView and JavaScript UI

---

# Tech Stack

## Backend

* C++
* STL threading
* Custom neural network architecture

## Frontend / UI

* HTML
* CSS
* JavaScript
* WebView

## Datasets

* MNIST
* EMNIST

---

# Project Goal

The primary goal of this project was educational.

Instead of treating machine learning as a black box, the objective was to understand:

* How weights and biases affect predictions
* How forward propagation works
* How gradients are calculated
* How backpropagation updates the network
* How preprocessing impacts accuracy
* Why neural networks become extremely confident about incorrect predictions when something breaks 😭

---

# How It Works

## Training Pipeline

1. The dataset is loaded from MNIST/EMNIST CSV files
2. Input values are normalized
3. Data passes through multiple neural network layers
4. Forward propagation generates predictions
5. Backpropagation computes gradients
6. Weights and biases are updated using gradient descent
7. The trained model is saved for future inference

---

# Live Prediction System

The application includes a browser-based drawing interface where users can draw digits or handwritten characters in real time.

### Flow

1. The user draws on the canvas
2. Pixel data is extracted in JavaScript
3. Data is sent to the C++ backend
4. The neural network performs inference
5. Top predictions and confidence scores are returned live

---

# Performance Notes

* Training is significantly faster in Release builds
* Multithreading was added to improve training speed
* Prediction latency is low enough for real-time interaction
* UI updates are slightly throttled to avoid flooding the backend with requests

---

# Challenges

Some of the biggest challenges during development included:

* Incorrect preprocessing causing poor predictions
* Dataset formatting mismatches
* Overconfident incorrect predictions
* EMNIST label mapping issues
* Real-time UI synchronization
* Training instability during early experiments

One of the funniest debugging moments was when the network became emotionally attached to predicting everything as `"1"`. Truly groundbreaking artificial intelligence behavior.