# 🧠 Dynamic Next Word Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-FF6F00)
![License](https://img.shields.io/badge/License-MIT-green)

A sophisticated Natural Language Processing (NLP) application that leverages Long Short-Term Memory (LSTM) neural networks to predict future text sequences. This application allows users to upload custom corpora, trains a model on-the-fly, and provides real-time, context-aware word predictions.

---

## 🚀 Key Features

- **Dynamic Model Training**: Upload any `.txt` document, and the system automatically preprocesses the text and trains a custom LSTM model tailored to your data.
- **Real-Time Inference**: Instantaneously predicts the next `N` words based on user input.
- **Probabilistic Insights**: Displays the top 5 most likely next-word candidates with their associated confidence scores.
- **Interactive Dashboard**: A modern, responsive Streamlit user interface with real-time training progress visualization.
- **Corpus Analytics**: Provides detailed statistics about the uploaded document, including vocabulary size, word count, and sequence metrics.

## 🛠️ Technical Architecture

The core of this application is a Deep Learning model built using **TensorFlow/Keras**:

1.  **Text Preprocessing**:
    - Cleaning: Lowercasing, punctuation removal, and whitespace normalization.
    - Tokenization: Converting words to integer indices.
    - Sequence Generation: Creating N-gram sequences for supervised learning.

2.  **Model Architecture**:
    - **Embedding Layer**: Transforms sparse word indices into dense vector representations.
    - **LSTM Layer**: Captures long-term dependencies and sequential patterns in the text.
    - **Dense Output Layer**: Uses a Softmax activation function to output a probability distribution over the entire vocabulary.

## 📦 Installation

### Prerequisites
- Python 3.10 or higher
- pip (Python Package Manager)

### Steps

1.  **Clone the Repository**
    ```bash
    git clone https://github.com/Sindhujagoud12/NEXT_WORD_PREDICTION.git
    cd next-word-prediction
    ```

2.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

## 🖥️ Usage

1.  **Launch the Application**
    ```bash
    streamlit run app.py
    ```

2.  **Access the Interface**
    Open your web browser and navigate to `http://localhost:8501`.

3.  **Train Your Model**
    - Upload a text file via the sidebar OR select "Use Sample Text".
    - Adjust training hyperparameters (Epochs, Batch Size) if desired.
    - Click **🚀 Train Model**.

4.  **Generate Predictions**
    - Enter a starting phrase in the text box.
    - Select the number of words to generate.
    - Click **🔮 Predict** to see the AI's continuation.

## 📂 Project Structure

```text
nlp_project/
├── app.py                 # Main Streamlit application entry point
├── model_trainer.py       # LSTM model definition and training logic
├── text_processor.py      # Data cleaning and sequence preparation
├── predictor.py           # Inference and text generation utilities
├── requirements.txt       # Project dependencies
├── sample_corpus.txt      # Default dataset for testing
└── README.md              # Project documentation
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1.  Fork the project
2.  Create your feature branch (`git checkout -b feature/AmazingFeature`)
3.  Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4.  Push to the branch (`git push origin feature/AmazingFeature`)
5.  Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

