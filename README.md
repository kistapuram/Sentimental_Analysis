# Sentiment Analysis of Restaurant Reviews

![python](https://img.shields.io/badge/python-3.11-3776AB?style=flat-square&logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit-learn-7 classifiers-F7931E?style=flat-square&logo=scikitlearn&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-neural net-FF6F00?style=flat-square&logo=tensorflow&logoColor=white) ![NLTK](https://img.shields.io/badge/NLTK-text cleaning-154F5B?style=flat-square&logo=&logoColor=white)

A notebook that classifies restaurant reviews as **positive or negative** and compares several machine-learning approaches on the same data.

## Data

1,000 short reviews, each labelled liked (1) or not liked (0). The data file (`Restaurant_Reviews 1.tsv`) is **not included** in this repository.

## Method

1. **Clean the text.** Keep only letters, lower-case, drop stop words and reduce words to stems (NLTK Porter stemmer).
2. **Vectorise.** Bag-of-words counts (`CountVectorizer`); TF-IDF for the neural network.
3. **Split** 80/20 with a fixed seed (104), so every model is tested on the same 200 reviews.
4. **Train and compare** eight models.

## Results

| Model | Accuracy |
|---|---|
| Multinomial Naive Bayes | **78.5%** |
| Bernoulli Naive Bayes | **78.5%** |
| Logistic Regression | 77.0% |
| Neural network (128-64 dense layers, dropout) | 76.0% |
| XGBoost | 75.0% |
| SVM | 74.5% |
| Random Forest | 74.0% |
| Gaussian Naive Bayes | 66.5% |

The simple Naive Bayes models did as well as anything else here. On only 200 test reviews one review is worth half a percentage point, so differences of a point or two between the middle models are not meaningful. The neural network reached 99% training accuracy but only 76% on the test reviews, a clear sign of overfitting on such a small dataset.

## Run it

```bash
pip install pandas scikit-learn nltk xgboost tensorflow jupyter
jupyter notebook "NLP_PROJECT (2).ipynb"
```

Put the reviews file next to the notebook and update the path in the loading cell (it currently points to `/content/`, the Google Colab folder it was written in). `learning plan.pdf` is also included.
