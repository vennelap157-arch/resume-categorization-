import streamlit as st
import pickle
import re
from nltk.corpus import stopwords

# Page config
st.set_page_config(
    page_title="Resume Category Classifier",
    page_icon="🎯",
    layout="wide"
)

# Load models
@st.cache_resource
def load_models():
    with open('models/random_forest.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/tfidf_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    with open('models/label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    return model, vectorizer, le

model, vectorizer, le = load_models()

# Clean function
def clean_resume(text):
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower()
    text = ' '.join(text.split())
    stop_words = set(stopwords.words('english'))
    words = text.split()
    words = [word for word in words if word not in stop_words and len(word) > 2]
    return ' '.join(words)

# UI
st.title("🎯 Resume Category Classifier")
st.subheader("Paste your resume below to find the best job category!")
st.markdown("---")

# Two columns
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("### 📝 Enter Resume Text")
    resume_text = st.text_area(
        "Paste your resume here:",
        height=400,
        placeholder="Paste your resume text here..."
    )
    
    classify_btn = st.button("🔍 Classify Resume", use_container_width=True)

with col2:
    st.markdown("### 📊 Prediction Results")
    
    if classify_btn:
        if resume_text.strip():
            with st.spinner("Analyzing resume..."):
                # Clean and predict
                cleaned = clean_resume(resume_text)
                vectorized = vectorizer.transform([cleaned])
                prediction = model.predict(vectorized)[0]
                predicted_category = le.inverse_transform([prediction])[0]
                probabilities = model.predict_proba(vectorized)[0]
                
                # Top 5 categories
                top5_indices = probabilities.argsort()[-5:][::-1]
                
                # Show result
                st.success(f"✅ Predicted Category:")
                st.markdown(f"# {predicted_category}")
                
                st.markdown("---")
                st.markdown("### 🏆 Top 5 Matching Categories:")
                
                for idx in top5_indices:
                    category = le.inverse_transform([idx])[0]
                    prob = probabilities[idx]
                    st.progress(prob)
                    st.write(f"**{category}**: {prob:.2%}")
                    
        else:
            st.warning("⚠️ Please enter resume text first!")

st.markdown("---")

# Info section
st.markdown("### ℹ️ About This App")
col3, col4, col5 = st.columns(3)

with col3:
    st.info("📁 **Dataset**\n\n2484 resumes across 24 job categories")

with col4:
    st.info("🤖 **Model**\n\nRandom Forest Classifier with TF-IDF features")

with col5:
    st.info("🎯 **Accuracy**\n\n74% accuracy on test data")

st.markdown("---")
st.markdown("Made with ❤️ by Venni | Resume Category Classifier Project")