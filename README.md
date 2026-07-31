# 🛒 CS50AI Project 5: Shopping Predictor

An Artificial Intelligence project that predicts whether online shopping customers will complete a purchase using a **k-Nearest Neighbors (k-NN) classifier** and **scikit-learn**. Built as part of [CS50's Introduction to Artificial Intelligence with Python](https://cs50.harvard.edu/ai/).


## 📌 Overview

When users shop online, only a small percentage ultimately complete a purchase during their session. Being able to predict purchasing intent allows e-commerce websites to intervene—for example, by offering a discount code to a visitor who appears unlikely to check out.

This project builds a **nearest-neighbor classifier** (`k = 1`) trained on approximately 12,000 user sessions from an online retail dataset. Because purchase completions are a minority class (around 15% of sessions), standard accuracy is misleading: an "always guess no" model would achieve 85% accuracy while being completely useless. Therefore, the classifier is evaluated using **Sensitivity (True Positive Rate)** and **Specificity (True Negative Rate)**.


## 📁 Project Structure

~~~text
📦 shopping-predictor
┣ 📜 shopping.csv      # Dataset containing ~12,000 online shopping sessions.
┣ 📜 shopping.py       # Data parser, k-NN training model, and evaluation metrics.
┣ 📜 LICENSE
┗ 📜 README.md
~~~


## 🧠 AI & Machine Learning Concepts

### Nearest-Neighbor Classification (k-NN)
The model uses `scikit-learn`'s **`KNeighborsClassifier`** with `n_neighbors = 1`. Given a test session, the classifier plots its 17 evidence features in multi-dimensional space, identifies the single closest historical training session by Euclidean distance, and assigns that neighbor's label (`1` for purchase, `0` otherwise).

### Sensitivity vs. Specificity
To meaningfully evaluate performance across imbalanced classes, two primary metrics are calculated:

$$\text{Sensitivity} = \frac{\text{True Positives}}{\text{True Positives} + \text{False Negatives}}$$

$$\text{Specificity} = \frac{\text{True Negatives}}{\text{True Negatives} + \text{False Positives}}$$

* **Sensitivity (True Positive Rate):** The proportion of customers who *did* make a purchase that were correctly identified by the model.
* **Specificity (True Negative Rate):** The proportion of customers who *did not* make a purchase that were correctly identified by the model.

### Core Implementation (`shopping.py`)
* **`load_data(filename)`:** 
  Parses `shopping.csv` and converts raw spreadsheet rows into a tuple of `(evidence, labels)`:
  * Encodes categorical data into standardized numerical formats required by distance algorithms:
    * **Months:** Mapped from `Jan`–`Dec` to integers `0`–`11`.
    * **VisitorType:** Mapped to `1` for `Returning_Visitor` and `0` for non-returning visitors.
    * **Boolean attributes (Weekend / Revenue):** Converted to integer `1` (`True`) or `0` (`False`).
  * Ensures correct numeric typing across all 17 evidence features (`int` for page counts/OS/browser/region, `float` for duration/bounce/exit rates and page values).
* **`train_model(evidence, labels)`:** 
  Instantiates and fits a 1-nearest-neighbor `KNeighborsClassifier` on the normalized training data.
* **`evaluate(labels, predictions)`:** 
  Compares predicted labels against ground-truth test labels to compute floating-point values for **sensitivity** and **specificity**.


## 🚀 Getting Started

### Prerequisites
* **Python 3.10+**
* **pip** (Python package manager)

### Installation

1. Clone the repository:
~~~bash
git clone https://github.com/fresnicoff/shopping-predictor.git
cd shopping-predictor
~~~

2. (Optional) Create and activate a virtual environment:
~~~bash
python3 -m venv .venv
source .venv/bin/activate
~~~

3. Install dependencies:
~~~bash
pip3 install scikit-learn
~~~


## 🎮 Usage

Run `shopping.py` by passing the CSV dataset as a command-line argument:

~~~bash
python shopping.py shopping.csv
~~~

### Example Output

~~~text
Correct: 4088
Incorrect: 844
True Positive Rate: 39.32%
True Negative Rate: 90.86%
~~~


## 📜 Acknowledgments

* Online shopping session dataset provided by [Sakar, C.O., Polat, S.O., Katircioglu, M. et al. *Neural Computing and Applications* (2018)](https://link.springer.com/article/10.1007/s00521-018-3523-0)