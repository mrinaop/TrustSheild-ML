# Tridib khute
from flask import Flask,render_template,request,jsonify
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer 
from sklearn.linear_model import LogisticRegression
import re
import string
import joblib
from urllib.parse import urlparse
import inputScript
import regex
import numpy as np
from collections import namedtuple
from tldextract import extract
import tldextract
import CGinputScript
from scipy.sparse import csr_matrix
from newspaper import Article
import nltk
from urllib.request import Request,urlopen
from joblib import load


app = Flask(__name__)

model = load('LR.joblib')
vector = load('vectorizer.joblib')
DS = load('Ds.joblib')
RF = load('Rf.joblib')

dataframe = pd.read_csv('Updated_Fake_and_Real_news.csv')

def wordopt(news):
              news = news.lower()
              news = re.sub(r'\[.*?\]', '', news)
              news = re.sub(r"\W"," ",news) 
              news = re.sub(r'https?://\S+|www\.\S+', '', news)
              news = re.sub(r'<.*?>+', '', news)
              news = re.sub('[%s]' % re.escape(string.punctuation), '', news)
              news = re.sub(r'\n', '', news)
              news = re.sub(r'\w*\d\w*', '', news)
              return news
dataframe['text']=dataframe['text'].apply(wordopt)
x=dataframe['text']
y=dataframe['class']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2, random_state=0)


def fake_news_det(text):
    input_data = [text]
    vectorized_input_data = vector.transform(input_data)
    prediction1 = model.predict(vectorized_input_data)
    prediction2 = DS.predict(vectorized_input_data)
    prediction3 = RF.predict(vectorized_input_data)
    return prediction1 and prediction2 and prediction3



@app.route('/')
def home():
    return render_template('index.html')

@app.route('/news.html')
def news():
    return render_template('news.html')

@app.route('/credit2.html')
def credit2():
    return render_template('credit2.html')

@app.route('/email.html')
def email():
    return render_template('email.html')

@app.route('/web.html')
def web():
    return render_template('web.html')

@app.route('/about.html')
def about():
    return render_template('about.html')

@app.route('/contact.html')
def contact():
    return render_template('contact.html')





@app.route('/predict', methods=['POST'])
def predict():
        url = request.form['message']
        # article = Article(url)
        result1 = None
        result2 = None
        result3 = None
        summary = None 
        try:
            article = Article(url)
            article.download()
            article.parse()
            nltk.download('punkt')
            article.nlp()
            news = article.text
            print(article.text)
            summary=article.summary
            news = wordopt(news)
            vectorization1 = vector.transform([news])
            prediction1 = model.predict(vectorization1)
            prediction2 = RF.predict(vectorization1)
            prediction3 = DS.predict(vectorization1)
            print(prediction1)
            print(prediction2)
            print(prediction3)

            # if ((prediction1 == 1) or (prediction2 == 1) or (prediction3 == 1)):
            #   result = "Real"
            # else:
            #   result = "Fake"

            # if 0 in [prediction1, prediction2, prediction3]:
            #   result = "Fake"
            # else:
            #   result = "Real"

            if (prediction1 == 1 or prediction2 ==1 or prediction3 ==1) :
                result1 = 1
            else:
                result1 = 0

            
            print(result1)
        except KeyError:
          result2 = "URL not provided in the request."
        except Exception as e:
          print("Error:", e)
        result3 = "Error processing article. Please try again."

        print("Rendering template with summary:", summary)

        return render_template('news.html', result1=result1,result2=result2,result3=result3,summary=summary)



# prediction='Fake' if model.predict(news_vect)==0 else 'REAL'
#               print(prediction)
# tridib khute








##########################################################################################
# Web phishing
#################################################################################

@app.route('/web_phishing', methods=['POST'] )
def web_phishing():
    classifier = joblib.load('RF_phishing_web.joblib')
    if request.method=='POST':
        url = request.form['URL']
        if not url:
            return render_template('web.html', label = 'Please input url')
        elif(not(regex.search(r'^(http|ftp)s?://', url))):
            return render_template('web.html', label = 'Please input full url, for exp- https://facebook.com')
        
        
        checkprediction = CGinputScript.fun(url)
        print(checkprediction)
        checkprediction_array = np.array([checkprediction])
        # checkprediction_reshaped = checkprediction_array.reshape(1, -1)
        # print(checkprediction_reshaped)
        checkprediction_reshaped = checkprediction_array.reshape(1, -1).tolist()
        print(checkprediction_reshaped)
        prediction = classifier.predict(checkprediction_array)
        print(prediction)
        if prediction == [1] :
            label = 1
        elif prediction == [-1]:
            label = -1
        print(label)
        
        return render_template('web.html', label=label)

# Tridib khute

############################################################################################################
###########################################################################################################


###
###Credit Card Fraud####
@app.route('/credit_card', methods=['POST'] )
def credit_card():
     fraud = joblib.load('RF_Credit_card.joblib')
     card_type=request.form.get('card_type')
     transaction_type=request.form.get('transaction_type')
     transition_year=request.form.get('transition_year')
     transition_month=request.form.get('transition_month')
     transition_amount=request.form.get('transition_amount')
     pincode=request.form.get('pincode')
     mccNo=request.form.get('mccNo')
     fraud_prediction=fraud.predict([[card_type,transaction_type,transition_year,transition_month,transition_amount,pincode,mccNo]])
     print(fraud_prediction)
     if fraud_prediction == [1]:
        label1 = [1]
     elif fraud_prediction == [0]:
        label1 = [0]
     print(label1)
        
     return render_template('credit2.html', label1=label1)



# tridib khute


if __name__ == '__main__':
    app.run(debug=True)

# tridib khute