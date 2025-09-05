"""Text processing utilities for summarization."""

import re
from typing import List, Optional, Dict, Any
from transformers import AutoTokenizer


def clean_text(text: str) -> str:
    """
    Clean and normalize text input.
    
    Args:
        text: Raw text input
    
    Returns:
        Cleaned text
    """
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s.,!?;:\-()]', '', text)
    
    # Strip leading/trailing whitespace
    text = text.strip()
    
    return text


def validate_text_length(text: str, max_length: int = 10000, min_length: int = 10) -> bool:
    """
    Validate text length constraints.
    
    Args:
        text: Input text
        max_length: Maximum allowed length
        min_length: Minimum required length
    
    Returns:
        True if valid, False otherwise
    """
    return min_length <= len(text) <= max_length


def count_tokens(text: str, tokenizer_name: str = "facebook/bart-base") -> int:
    """
    Count tokens in text using a tokenizer.
    
    Args:
        text: Input text
        tokenizer_name: Name of tokenizer to use
    
    Returns:
        Number of tokens
    """
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        tokens = tokenizer.encode(text, add_special_tokens=True)
        return len(tokens)
    except Exception:
        # Fallback to word count estimation
        return len(text.split())


def truncate_text(text: str, max_tokens: int, tokenizer_name: str = "facebook/bart-base") -> str:
    """
    Truncate text to fit within token limit.
    
    Args:
        text: Input text
        max_tokens: Maximum number of tokens
        tokenizer_name: Name of tokenizer to use
    
    Returns:
        Truncated text
    """
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        tokens = tokenizer.encode(text, add_special_tokens=False)
        
        if len(tokens) <= max_tokens:
            return text
        
        # Truncate and decode back
        truncated_tokens = tokens[:max_tokens]
        truncated_text = tokenizer.decode(truncated_tokens, skip_special_tokens=True)
        
        return truncated_text
    
    except Exception:
        # Fallback to character-based truncation
        words = text.split()
        if len(words) <= max_tokens:
            return text
        
        truncated_words = words[:max_tokens]
        return ' '.join(truncated_words)


def extract_key_phrases(text: str, max_phrases: int = 5) -> List[str]:
    """
    Extract key phrases from text (simple implementation).
    
    Args:
        text: Input text
        max_phrases: Maximum number of phrases to extract
    
    Returns:
        List of key phrases
    """
    # Simple keyword extraction based on word frequency
    words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
    
    # Remove common stop words
    stop_words = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have',
        'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
        'may', 'might', 'can', 'this', 'that', 'these', 'those', 'i', 'you',
        'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them'
    }
    
    filtered_words = [word for word in words if word not in stop_words]
    
    # Count frequency
    word_freq = {}
    for word in filtered_words:
        word_freq[word] = word_freq.get(word, 0) + 1
    
    # Sort by frequency and return top phrases
    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
    key_phrases = [word for word, freq in sorted_words[:max_phrases]]
    
    return key_phrases


def compute_text_metrics(text: str) -> Dict[str, Any]:
    """
    Compute basic text metrics.
    
    Args:
        text: Input text
    
    Returns:
        Dictionary of text metrics
    """
    words = text.split()
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    return {
        'char_count': len(text),
        'word_count': len(words),
        'sentence_count': len(sentences),
        'avg_words_per_sentence': len(words) / len(sentences) if sentences else 0,
        'avg_chars_per_word': len(text) / len(words) if words else 0,
        'readability_score': estimate_readability(text)
    }


def estimate_readability(text: str) -> float:
    """
    Estimate text readability using Flesch Reading Ease formula.
    
    Args:
        text: Input text
    
    Returns:
        Readability score (0-100, higher is easier)
    """
    words = text.split()
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if not words or not sentences:
        return 0.0
    
    # Count syllables (rough estimation)
    syllables = 0
    for word in words:
        # Simple syllable counting
        word = word.lower()
        vowels = 'aeiouy'
        syllable_count = 0
        prev_was_vowel = False
        
        for char in word:
            if char in vowels:
                if not prev_was_vowel:
                    syllable_count += 1
                prev_was_vowel = True
            else:
                prev_was_vowel = False
        
        # Handle silent 'e'
        if word.endswith('e') and syllable_count > 1:
            syllable_count -= 1
        
        syllables += max(1, syllable_count)
    
    # Flesch Reading Ease formula
    avg_sentence_length = len(words) / len(sentences)
    avg_syllables_per_word = syllables / len(words)
    
    score = 206.835 - (1.015 * avg_sentence_length) - (84.6 * avg_syllables_per_word)
    
    return max(0, min(100, score))


def prepare_text_for_summarization(
    text: str,
    max_length: int = 512,
    min_length: int = 50
) -> str:
    """
    Prepare text for summarization by cleaning and validating.
    
    Args:
        text: Input text
        max_length: Maximum length for input
        min_length: Minimum length required
    
    Returns:
        Prepared text
    
    Raises:
        ValueError: If text doesn't meet requirements
    """
    # Clean text
    cleaned_text = clean_text(text)
    
    # Validate length
    if not validate_text_length(cleaned_text, max_length, min_length):
        raise ValueError(
            f"Text length must be between {min_length} and {max_length} characters"
        )
    
    return cleaned_text
