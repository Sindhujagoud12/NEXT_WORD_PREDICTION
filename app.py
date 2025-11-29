import streamlit as st
import numpy as np
import time
from text_processor import prepare_training_data, get_corpus_stats
from model_trainer import create_model, train_model, TrainingProgressCallback
from predictor import predict_multiple_words, get_top_predictions

# Page configuration
st.set_page_config(
    page_title="Next Word Prediction",
    page_icon="🔮",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(120deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .stats-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 0.5rem;
        font-size: 1.2rem;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="main-header">🔮 Next Word Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Upload a document and let AI predict the next words!</div>', unsafe_allow_html=True)

# Initialize session state
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'model' not in st.session_state:
    st.session_state.model = None
if 'tokenizer' not in st.session_state:
    st.session_state.tokenizer = None
if 'max_sequence_len' not in st.session_state:
    st.session_state.max_sequence_len = None
if 'corpus_stats' not in st.session_state:
    st.session_state.corpus_stats = None

# Sidebar for document upload and training
with st.sidebar:
    st.header("📄 Document Upload")
    
    uploaded_file = st.file_uploader(
        "Upload a text file (.txt)",
        type=['txt'],
        help="Upload a text document to train the model"
    )
    
    if uploaded_file is not None:
        # Read the file
        corpus_text = uploaded_file.read().decode('utf-8')
        
        # Show corpus statistics
        stats = get_corpus_stats(corpus_text)
        st.session_state.corpus_stats = stats
        
        st.markdown("### 📊 Document Statistics")
        st.markdown(f"""
        - **Total Characters:** {stats['total_characters']:,}
        - **Total Words:** {stats['total_words']:,}
        - **Unique Words:** {stats['unique_words']:,}
        - **Lines:** {stats['total_lines']:,}
        """)
        
        # Training parameters
        st.markdown("### ⚙️ Training Settings")
        epochs = st.slider("Training Epochs", 10, 100, 50, 5)
        batch_size = st.selectbox("Batch Size", [32, 64, 128], index=1)
        
        # Train button
        if st.button("🚀 Train Model", type="primary", use_container_width=True):
            with st.spinner("Preparing training data..."):
                try:
                    # Prepare data
                    X, y, tokenizer, max_sequence_len, total_words = prepare_training_data(corpus_text)
                    
                    st.success(f"✅ Data prepared! Vocabulary size: {total_words}")
                    
                    # Create model
                    model = create_model(total_words, max_sequence_len)
                    
                    st.info("🏗️ Model created. Starting training...")
                    
                    # Training progress
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    # Create callback
                    callback = TrainingProgressCallback(progress_bar, status_text)
                    
                    # Train model
                    start_time = time.time()
                    history = train_model(model, X, y, epochs=epochs, batch_size=batch_size, progress_callback=callback)
                    training_time = time.time() - start_time
                    
                    # Save to session state
                    st.session_state.model = model
                    st.session_state.tokenizer = tokenizer
                    st.session_state.max_sequence_len = max_sequence_len
                    st.session_state.model_trained = True
                    
                    # Show success
                    st.success(f"✅ Training completed in {training_time:.2f} seconds!")
                    st.balloons()
                    
                except Exception as e:
                    st.error(f"❌ Error during training: {str(e)}")
    
    else:
        st.info("👆 Upload a text file to get started!")
        
        # Option to use sample text
        if st.button("📝 Use Sample Text"):
            sample_text = """
            Artificial intelligence is transforming the world. Machine learning algorithms can learn from data.
            Deep learning uses neural networks with multiple layers. Natural language processing helps computers understand human language.
            Computer vision enables machines to interpret visual information. Reinforcement learning trains agents through rewards.
            Data science combines statistics and programming. Big data analytics processes massive datasets.
            Cloud computing provides scalable infrastructure. The internet of things connects physical devices.
            Cybersecurity protects digital systems from threats. Blockchain technology enables secure transactions.
            Quantum computing promises exponential speedups. Virtual reality creates immersive experiences.
            Augmented reality overlays digital content on the real world. Robotics automates physical tasks.
            """
            
            # Save sample text to a temporary file
            import tempfile
            with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
                f.write(sample_text)
                temp_path = f.name
            
            st.info("Sample text loaded! Click 'Train Model' to continue.")

# Main content area
if st.session_state.model_trained:
    st.markdown("---")
    st.header("🎯 Make Predictions")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        user_input = st.text_input(
            "Enter a sentence:",
            placeholder="Type your sentence here...",
            help="Enter the beginning of a sentence"
        )
    
    with col2:
        num_words = st.number_input(
            "Words to predict:",
            min_value=1,
            max_value=50,
            value=10,
            step=1
        )
    
    if st.button("🔮 Predict", type="primary", use_container_width=True):
        if user_input.strip():
            with st.spinner("Generating predictions..."):
                # Get prediction
                result = predict_multiple_words(
                    st.session_state.model,
                    st.session_state.tokenizer,
                    user_input,
                    st.session_state.max_sequence_len,
                    num_words
                )
                
                # Display result
                st.markdown("### 📝 Predicted Text")
                st.markdown(f'<div class="prediction-box">{result}</div>', unsafe_allow_html=True)
                
                # Show top predictions for next word
                st.markdown("### 🎲 Top 5 Next Word Predictions")
                top_preds = get_top_predictions(
                    st.session_state.model,
                    st.session_state.tokenizer,
                    user_input,
                    st.session_state.max_sequence_len,
                    top_k=5
                )
                
                cols = st.columns(5)
                for i, (word, prob) in enumerate(top_preds):
                    with cols[i]:
                        st.metric(
                            label=f"#{i+1}",
                            value=word,
                            delta=f"{prob*100:.1f}%"
                        )
        else:
            st.warning("⚠️ Please enter a sentence first!")
    
    # Model info
    with st.expander("ℹ️ Model Information"):
        if st.session_state.corpus_stats:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Vocabulary Size", st.session_state.corpus_stats['unique_words'])
            with col2:
                st.metric("Max Sequence Length", st.session_state.max_sequence_len)
            with col3:
                st.metric("Training Words", st.session_state.corpus_stats['total_words'])

else:
    # Show instructions when no model is trained
    st.markdown("---")
    st.info("👈 Please upload a document and train the model to start making predictions!")
    
    st.markdown("""
    ### 📖 How to Use:
    
    1. **Upload a Document**: Click on the file uploader in the sidebar and select a `.txt` file
    2. **Review Statistics**: Check the document statistics to ensure it's suitable for training
    3. **Configure Training**: Adjust epochs and batch size if needed (defaults work well)
    4. **Train Model**: Click the "Train Model" button and wait for training to complete
    5. **Make Predictions**: Enter a sentence and specify how many words to predict
    6. **View Results**: See the predicted continuation and top word suggestions
    
    ### 💡 Tips:
    
    - Larger documents (1000+ words) produce better results
    - More epochs improve accuracy but take longer to train
    - The model learns the writing style of your document
    - Try different starting sentences to see varied predictions
    """)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666;'>Built with ❤️ using Streamlit and TensorFlow</div>",
    unsafe_allow_html=True
)
