import streamlit as st
import pickle

# Load model + vectorizer
model, vectorizer = pickle.load(open("spam_model.pkl", "rb"))

st.title("📧 Spam Email Classifier")

st.write("Enter an email text below to check if it's Spam or Ham:")

# Input box
email_text = st.text_area("Email Content")

# Prediction button
if st.button("Classify"):
    # Preprocess using your dofilter function
    def dofilter(text):
        text = text.lower()
        words = text.split(" ")
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        stop_words = set(stopwords.words('english'))
        words = [word for word in words if word not in stop_words]
        lemmatizer = WordNetLemmatizer()
        words = [lemmatizer.lemmatize(word) for word in words]
        return " ".join(words)

    clean_email = dofilter(email_text)
    email_vector = vectorizer.transform([clean_email])
    prediction = model.predict(email_vector)[0]

    if prediction == 1:   # assuming 1 = spam
        st.error("🚨 This email is classified as **SPAM**")
    else:
        st.success("✅ This email is classified as **HAM (Not Spam)**")
