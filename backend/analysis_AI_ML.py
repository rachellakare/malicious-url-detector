import pandas as pd
import numpy as np
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# splits URL input by '/', '-', and '.' and returns unique tokens
def getTokens(input):
    tokensBySlash = str(input.split('/'))
    allTokens = []
    for _ in tokensBySlash:
        tokensByDash = str(_).split('-')
        tokensByDot = []
        for __ in range(len(tokensByDash)):
            tokensTemp = str(tokensByDash[__]).split('.')
            tokensByDot = tokensByDot + tokensTemp
        allTokens = allTokens + tokensByDash + tokensByDot
    # removes duplicates
    allTokens = list(set(allTokens))
    # removes 'com' since it's not a reliable indicator of malice
    if 'com' in allTokens:
        allTokens.remove('com')
    return allTokens

def TL():
    # reads malicious urls csv (got from Kaggle)
    allurlscsv = pd.read_csv('./dataset/malicious_phish.csv')
    # converts to data table
    allurlsdata = pd.DataFrame(allurlscsv)
    # converts to array
    allurlsdata = np.array(allurlsdata)
    # shuffles data so ML model learns from actual patterns instead of the order
    random.shuffle(allurlsdata)
    # splits data into x (features[url]) and y (labels[type])
    y = [data[1] for data in allurlsdata]
    corpus = [data[0] for data in allurlsdata]
    vectorizer = TfidfVectorizer(tokenizer=getTokens)
    x = vectorizer.fit_transform(corpus)
    # split into training and testing set (80% train, 20% test)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    # ML model
    logreg = LogisticRegression()
    logreg.fit(x_train, y_train)
    print(logreg.score(x_test, y_test))
    
