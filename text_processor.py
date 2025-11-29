"""
Text Processing Module for Next Word Prediction
Handles text cleaning, tokenization, and sequence generation
"""

import re
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


def clean_text(text):
    """
    Clean and preprocess text data
    
    Args:
        text (str): Raw text input
        
    Returns:
        str: Cleaned text
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters and punctuation, keep only alphanumeric and spaces
    text = re.sub(r'[^a-z0-9\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()


def create_sequences(text):
    """
    Create training sequences from text
    
    Args:
        text (str): Cleaned text
        
    Returns:
        list: List of text sequences
    """
    sequences = []
    
    # Split by newlines and process each line
    for line in text.split('\n'):
        line = line.strip()
        if line:
            words = line.split()
            # Create n-gram sequences
            for i in range(1, len(words)):
                sequence = words[:i+1]
                sequences.append(' '.join(sequence))
    
    return sequences


def prepare_training_data(corpus_text):
    """
    Prepare complete training data from corpus
    
    Args:
        corpus_text (str): Raw corpus text
        
    Returns:
        tuple: (X, y, tokenizer, max_sequence_len, total_words)
            - X: Input sequences (padded)
            - y: Output labels (one-hot encoded)
            - tokenizer: Fitted tokenizer object
            - max_sequence_len: Maximum sequence length
            - total_words: Total vocabulary size
    """
    # Clean the text
    cleaned_text = clean_text(corpus_text)
    
    # Create sequences
    sequences = create_sequences(cleaned_text)
    
    if len(sequences) == 0:
        raise ValueError("No sequences generated from the text. Please provide a longer document.")
    
    # Create and fit tokenizer
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(sequences)
    total_words = len(tokenizer.word_index) + 1
    
    # Convert sequences to numerical format
    input_sequences = []
    for seq in sequences:
        token_list = tokenizer.texts_to_sequences([seq])[0]
        input_sequences.append(token_list)
    
    # Get max sequence length
    max_sequence_len = max([len(x) for x in input_sequences])
    
    # Pad sequences
    padded_sequences = pad_sequences(input_sequences, maxlen=max_sequence_len, padding='pre')
    
    # Create predictors (X) and labels (y)
    X = padded_sequences[:, :-1]
    y = padded_sequences[:, -1]
    
    # Convert y to categorical (one-hot encoding)
    from tensorflow.keras.utils import to_categorical
    y = to_categorical(y, num_classes=total_words)
    
    return X, y, tokenizer, max_sequence_len, total_words


def get_corpus_stats(corpus_text):
    """
    Get statistics about the corpus
    
    Args:
        corpus_text (str): Raw corpus text
        
    Returns:
        dict: Statistics including word count, unique words, etc.
    """
    cleaned_text = clean_text(corpus_text)
    words = cleaned_text.split()
    
    stats = {
        'total_characters': len(corpus_text),
        'total_words': len(words),
        'unique_words': len(set(words)),
        'total_lines': len([line for line in corpus_text.split('\n') if line.strip()])
    }
    
    return stats
