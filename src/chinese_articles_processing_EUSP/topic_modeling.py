from contextualized_topic_models.models.ctm import CombinedTM
from contextualized_topic_models.utils.data_preparation import TopicModelDataPreparation
from contextualized_topic_models.utils.preprocessing import WhiteSpacePreprocessing

tp = TopicModelDataPreparation("uer/sbert-base-chinese-nli")

from IPython.utils import io
from transformers import set_seed
import pandas as pd # data processing
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
import re
import jieba
import jieba.posseg as pseg
import warnings
import logging
import urllib.request
from sklearn.feature_extraction.text import CountVectorizer
from sentence_transformers import SentenceTransformer


url = "https://raw.githubusercontent.com/goto456/stopwords/refs/heads/master/hit_stopwords.txt" # Replace with your actual URL

with urllib.request.urlopen(url) as response:
    # Read the content and decode it (e.g., using utf-8)
    CHINESE_STOP_WORDS_HIT = response.read().decode("utf-8").splitlines()

print(CHINESE_STOP_WORDS_HIT[:20])

def clean_chinese_text(text: str) -> str:
    """
    Clean Chinese text by removing punctuation and extra spaces

    Args:
        text: Raw Chinese text

    Returns:
        Cleaned text
    """
    if not isinstance(text, str):
        text = str(text)

    # revming common Chinese punctuation one by one
    punctuation = '，。、：；？！“”‘’《》【】（）—…'
    for p in punctuation:
        text = text.replace(p, ' ')

    # removing English punctuation
    english_punct = '!\"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'
    for p in english_punct:
        text = text.replace(p, ' ')

    # English letters — use re.sub, not a character loop
    text = re.sub(r'[a-zA-Z]+', ' ', text)

    # Remove digits
    text = re.sub(r'\d+', '', text)

    # removing extra whitespace if any
    text = ' '.join(text.split())

    return text

def tokenize_zh_advanced(text: str, min_word_length: int = 2, remove_stopwords: bool = True) -> list:
    """
    Advanced Chinese tokenization with part-of-speech filtering

    Args:
        text: Chinese text string
        min_word_length: Minimum character length for words to keep
        remove_stopwords: Whether to remove stop words

    Returns:
        List of meaningful tokens
    """
    # cleaning the text
    text = clean_chinese_text(text)

    # using jieba with POS tagging to filter meaningful words
    words = jieba.cut(text)

    # keeping only meaningful parts of speech (nouns, verbs, adjectives)
    # meaningful_pos = ['n', 'v', 'a', 'an', 'i', 'l', 'j', 'nr', 'ns', 'nt', 'nz']

    tokens = []
    for word in words:
        word = word.strip()
        # Filter conditions
        if len(word) < min_word_length:
            continue
        if remove_stopwords and word in CHINESE_STOP_WORDS_HIT:
            continue
        # Optionally filter by part of speech
        # if flag not in meaningful_pos:
        #     continue
        tokens.append(word)

    return tokens

def tokenize_zh_only(text: str, min_word_length: int = 2, remove_stopwords: bool = True) -> list:
    """
    Advanced Chinese tokenization with part-of-speech filtering

    Args:
        text: Chinese text string
        min_word_length: Minimum character length for words to keep
        remove_stopwords: Whether to remove stop words

    Returns:
        List of meaningful tokens
    """
    # cleaning the text
    text = clean_chinese_text(text)

    # using jieba with POS tagging to filter meaningful words
    words = jieba.cut(text)

    # keeping only meaningful parts of speech (nouns, verbs, adjectives)
    # meaningful_pos = ['n', 'v', 'a', 'an', 'i', 'l', 'j', 'nr', 'ns', 'nt', 'nz']

    tokens = []
    for word in words:
        word = word.strip()
        tokens.append(word)

    return " ".join(tokens)

def ctm_run(trained_dataset, topics_num: int, epochs_num: int, batch_size_n: int):
    """
    
    
    Returns:
        ctm model: an object  
        list of clustered words: a list 

    """
    set_seed(10)
    specs = CombinedTM(
        bow_size= trained_dataset.X_bow.shape[1],
        contextual_size=768,
        n_components=topics_num,
        num_epochs=epochs_num,
        batch_size=batch_size_n
        )
    specs.fit(trained_dataset)
    
    return specs, specs.get_topic_lists(topics_num)


def tokenization(df: pd.DataFrame, text_col: str = "plain_text"):
    """
    Returns:
        dataset: trained dataset with embeddings and BoW
    """
    
    tp = TopicModelDataPreparation("uer/sbert-base-chinese-nli")
    
    docs_context = [tokenize_zh_only(doc) for doc in df[text_col]]
    docs_bow = [" ".join(tokenize_zh_advanced(doc)) for doc in df[text_col]]
    docs_bow[0]

    with io.capture_output():
        training_dataset = tp.fit(
            text_for_contextual=docs_context,
            text_for_bow=docs_bow
        )

    return training_dataset

