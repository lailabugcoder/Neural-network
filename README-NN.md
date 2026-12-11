# Neural-network: Lailabugcoder

A minimal neural network built from scratch in Python using only `NumPy` to solve the classic **XOR logic gate** problem.

## Overview

Because XOR is not linearly separable, a single-layer perceptron cannot learn it, so this script implements a 2-layer multi-layer perceptron trained via gradient descent and backpropagation to learn the non-linear decision boundary.

### Architecture & Hyperparameters

* **Input Layer:** 2 neurons (binary inputs `0` or `1`)
* **Hidden Layer:** 8 neurons with Sigmoid activation
* **Output Layer:** 1 neuron with Sigmoid activation
* **Loss Function:** Mean Squared Error 
* **Learning Rate:** `0.5`
* **Epochs:** `10,000`

## Prerequisites

* A version of Python 3
* NumPy

