## Email-Spam-Classifier-using-Naive-Bayes

# Spam Shield: NLP-Based Email Classifier 🛡️
A production-ready email spam detection system built using Python, Scikit-learn, and Streamlit. This project transforms raw email text into actionable classification insights using probabilistic machine learning.

# 🚀 About the Project
This project solves the problem of unwanted email clutter by implementing an NLP pipeline to classify messages as "Spam" or "Safe" (Ham). Designed with a focus on efficiency and explainability, the system uses a Multinomial Naive Bayes model to achieve high-accuracy results while maintaining low computational overhead.
🛠️ Tech StackLanguage: Python 3.11+Machine Learning: Scikit-learn (TF-IDF, Naive Bayes)Interface: StreamlitDeployment: Local development with environment management

# 🔑 Key Features
Advanced NLP Pipeline: Utilizes TF-IDF Vectorization with custom tokenization to preserve vital spam indicators (like currency symbols and exclamation points).
Contextual Awareness: Implemented N-grams (1, 2) to move beyond single-word frequency and capture phrase-level phishing patterns (e.g., "Account Locked").

Interactive UI: A custom Streamlit dashboard allows real-time inference, providing users with instant spam/safe classification and confidence probability scores.Evaluation Metrics: Includes a visual confusion matrix to rigorously evaluate model recall, specifically tuned to reduce false negatives inphishing detection.

# 🧠 Why Naive Bayes?
In technical interviews, this project serves as a showcase of fundamental ML knowledge. My choice of Multinomial Naive Bayes was driven by:Computational Efficiency: It provides $O(n)$ classification complexity, perfect for real-time filtering without heavy hardware requirements.Explainability: Unlike "black-box" deep learning models, Naive Bayes allows us to mathematically trace the probability of spam back to specific features (words), providing transparency into classification decisions.

Baseline Performance: It acts as a robust, standard baseline for text classification tasks, demonstrating that simple, well-engineered models often outperform complex ones on small-to-medium datasets.
# 💻 How to Run
Clone the repository

Install dependencies:Bash
pip install -r requirements.txt

Train/Retrain the Model:Bash
python main.py

Launch the Interface:Bash
python -m streamlit run app.py
