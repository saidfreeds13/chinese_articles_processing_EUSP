from contextualized_topic_models.models.ctm import CombinedTM
from contextualized_topic_models.utils.data_preparation import TopicModelDataPreparation
from contextualized_topic_models.utils.preprocessing import WhiteSpacePreprocessing

tp = TopicModelDataPreparation("uer/sbert-base-chinese-nli")
from mplfonts import use_font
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
import pickle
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
        batch_size=batch_size_n,
        num_data_loader_workers=0
        )
    specs.fit(trained_dataset)
    
    return specs, specs.get_topic_lists(topics_num)


def tokenization_training(df: pd.DataFrame, text_col: str = "plain_text"):
    """
    Perfoms tokenization and training with chinese embeddings and BoW
    
    Args:
        df: dataframe with articles
        text_col: a column inside a df with plain text
    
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

def ranked_topics(topics_multilingua: pd.DataFrame, topic_labels: list ):
    """

    Args:
        topics_multilingua: translated dataframe with topics
        topic_labels: a list of strings with titles for each cluster of words (ctm results)   

    Returns: 
        A plot of ranked words inside each topic

    Examples:
        ```
            topic_labels = [
                "REnov",    # T0  ← key
                "Harbin",    # T1  ← key
                ]
        ```
    """
    warnings.filterwarnings("ignore", category=UserWarning)
    prop = fm.FontProperties(family='Noto Sans CJK SC')
    font_name = 'Noto Sans CJK SC'

    plt.rcParams['font.sans-serif'] = [font_name, 'Noto Sans CJK SC', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False


    topic_words_zh = [item.split(",") for item in topics_multilingua['Original']]
    topic_words_en = [item.split(",") for item in topics_multilingua['English']]
    russian_topics = [item.split(",") for item in topics_multilingua['Russian']]

    colors = [
    '#2ECC71',  # T0  CER light green
    '#378ADD',  # T1  HIT blue
    '#E74C3C',  # T2  construction red
    '#D4537E',  # T3  HIT pink
    '#E67E22',  # T4  construction amber
    '#D85A30', 
    '#1D9E75',  # T6  heritage green
    '#BBBBBB',  # T7  noise
    '#BBBBBB',  # T8  noise
    '#BBBBBB', # T5  campus orange
    ]   
    prop = fm.FontProperties()

    multilingual = [
    [f"{en}\n{zh}\n{ru}" for zh, en, ru in zip(zw, ew, ru)]
    for zw, ew, ru in zip(topic_words_zh, topic_words_en, russian_topics)
]

    fig, axes = plt.subplots(2, 3, figsize=(20, 20))
    axes = axes.flatten()

    for i, (words, label) in enumerate(zip(multilingual, topic_labels)):
        scores = list(range(5, 0, -1))
        df_w   = pd.DataFrame({'word': words, 'score': scores})
        alpha  = 0.35 #if i in NOISE else 0.88
        sns.barplot(data=df_w, y='word', x='score',
                    ax=axes[i], color=colors[i], alpha=alpha)
        axes[i].set_title(f"T{i}: {label}", fontsize=8.5, fontweight='bold',
                        color='#999999') #if i in NOISE else 'black', pad=8)
        axes[i].set_xlabel("Rank", fontsize=8)
        axes[i].set_ylabel("")
        axes[i].tick_params(axis='y', labelsize=8)
        for lbl in axes[i].get_yticklabels():
            lbl.set_fontproperties(prop)
        #if i in NOISE:
            #axes[i].set_facecolor('#F6F6F6')
        sns.despine(ax=axes[i])

    plt.suptitle(f"Top 5 words per topic — CTM ({len(topic_words_zh)} topics)\nHarbin CER Quarter Renovation · WeChat corpus",
                fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig("topic_words.png", dpi=150, bbox_inches='tight')
    plt.show()


def heatmap_topics(dataset_articles: pd.DataFrame, training_d, topic_labels, ctm): 
    
    """
    Constructs a heatmap plot of topics intensity across time. 

    **!Note** that the initial dataset_articles must contain a column named "year_publish" 
    which is automatically created when applying cleaning function from the descriptive module

    
    Args:
        dataset_articles: the initial dataset with articles
        training_d: training dataset (tokenized embeddings with BoW), resulting from *tokenization_training* function
        ctm: ctm-object from *ctm_run* function
        topic_labels: topic titles for a specific ctm run

    Returns:
        A temporal heatmap of topic intensity through years

    """
    predictions = ctm.get_thetas(training_d)
    df1 = pd.DataFrame(predictions, columns=topic_labels)
    df1["year"] = dataset_articles["year_publish"]
    yearly = df1.groupby("year")[topic_labels].mean()

    fig, ax = plt.subplots(figsize=(14, 5))
    sns.heatmap(
        yearly.T,
        cmap="YlOrRd",
        ax=ax,
        linewidths=0.5,
        linecolor='white',
        annot=True,
        fmt=".2f",
        annot_kws={"size": 8},
        yticklabels=[f"T{i}: {topic_labels[i]}" for i in range(len(topic_labels))]
    )
