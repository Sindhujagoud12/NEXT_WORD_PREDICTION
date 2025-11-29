"""
Prediction Module for Next Word Prediction
Handles word prediction and text generation
"""

import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences


def predict_next_word(model, tokenizer, text, max_sequence_len):
    """
    Predict the next word given input text
    
    Args:
        model: Trained Keras model
        tokenizer: Fitted tokenizer
        text (str): Input text
        max_sequence_len (int): Maximum sequence length
        
    Returns:
        str: Predicted next word
    """
    # Clean and convert to lowercase
    text = text.lower()
    
    # Convert to sequence
    token_list = tokenizer.texts_to_sequences([text])[0]
    
    # Pad sequence
    token_list = pad_sequences([token_list], maxlen=max_sequence_len - 1, padding='pre')
    
    # Predict
    predicted = model.predict(token_list, verbose=0)
    predicted_index = np.argmax(predicted)
    
    # Find the word corresponding to the index
    for word, index in tokenizer.word_index.items():
        if index == predicted_index:
            return word
    
    return ""


def predict_multiple_words(model, tokenizer, text, max_sequence_len, num_words=10):
    """
    Predict multiple next words
    
    Args:
        model: Trained Keras model
        tokenizer: Fitted tokenizer
        text (str): Input text
        max_sequence_len (int): Maximum sequence length
        num_words (int): Number of words to predict
        
    Returns:
        str: Text with predicted words appended
    """
    result_text = text
    
    for _ in range(num_words):
        # Predict next word
        next_word = predict_next_word(model, tokenizer, result_text, max_sequence_len)
        
        if next_word:
            result_text += " " + next_word
        else:
            break
    
    return result_text


def get_top_predictions(model, tokenizer, text, max_sequence_len, top_k=5):
    """
    Get top K predictions for next word
    
    Args:
        model: Trained Keras model
        tokenizer: Fitted tokenizer
        text (str): Input text
        max_sequence_len (int): Maximum sequence length
        top_k (int): Number of top predictions to return
        
    Returns:
        list: List of tuples (word, probability)
    """
    # Clean and convert to lowercase
    text = text.lower()
    
    # Convert to sequence
    token_list = tokenizer.texts_to_sequences([text])[0]
    
    # Pad sequence
    token_list = pad_sequences([token_list], maxlen=max_sequence_len - 1, padding='pre')
    
    # Predict
    predicted = model.predict(token_list, verbose=0)[0]
    
    # Get top K indices
    top_indices = np.argsort(predicted)[-top_k:][::-1]
    
    # Create reverse index mapping
    index_to_word = {index: word for word, index in tokenizer.word_index.items()}
    
    # Get words and probabilities
    predictions = []
    for idx in top_indices:
        if idx in index_to_word:
            word = index_to_word[idx]
            probability = predicted[idx]
            predictions.append((word, probability))
    
    return predictions
