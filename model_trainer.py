"""
Model Training Module for Next Word Prediction
Handles LSTM model creation and training
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.callbacks import Callback


class TrainingProgressCallback(Callback):
    """Custom callback to track training progress"""
    
    def __init__(self, progress_bar, status_text):
        super().__init__()
        self.progress_bar = progress_bar
        self.status_text = status_text
        
    def on_epoch_end(self, epoch, logs=None):
        # Update progress
        progress = (epoch + 1) / self.params['epochs']
        self.progress_bar.progress(progress)
        
        # Update status text
        acc = logs.get('accuracy', 0)
        loss = logs.get('loss', 0)
        self.status_text.text(f"Epoch {epoch + 1}/{self.params['epochs']} - Loss: {loss:.4f} - Accuracy: {acc:.4f}")


def create_model(total_words, max_sequence_len, embedding_dim=100, lstm_units=150):
    """
    Create LSTM model for next word prediction
    
    Args:
        total_words (int): Total vocabulary size
        max_sequence_len (int): Maximum sequence length
        embedding_dim (int): Embedding layer dimension
        lstm_units (int): Number of LSTM units
        
    Returns:
        Sequential: Compiled Keras model
    """
    model = Sequential()
    
    # Embedding layer
    model.add(Embedding(total_words, embedding_dim, input_length=max_sequence_len - 1))
    
    # LSTM layer
    model.add(LSTM(lstm_units))
    
    # Output layer
    model.add(Dense(total_words, activation='softmax'))
    
    # Compile model
    model.compile(
        loss='categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )
    
    return model


def train_model(model, X, y, epochs=50, batch_size=64, progress_callback=None):
    """
    Train the model
    
    Args:
        model: Keras model
        X: Input sequences
        y: Output labels
        epochs (int): Number of training epochs
        batch_size (int): Batch size for training
        progress_callback: Optional callback for progress tracking
        
    Returns:
        History: Training history
    """
    callbacks = []
    if progress_callback:
        callbacks.append(progress_callback)
    
    history = model.fit(
        X, y,
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,  # Suppress default output
        callbacks=callbacks
    )
    
    return history


def get_model_summary(model):
    """
    Get model architecture summary as string
    
    Args:
        model: Keras model
        
    Returns:
        str: Model summary
    """
    import io
    stream = io.StringIO()
    model.summary(print_fn=lambda x: stream.write(x + '\n'))
    return stream.getvalue()
