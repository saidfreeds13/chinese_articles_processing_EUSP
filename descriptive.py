import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import geopandas as gpd
from bs4 import BeautifulSoup
import re
import jieba
import openpyxl
import seaborn as sns

# data cleaning 

def clean(data):
    df = data[data["is_duplicate_aid"]==False]
    df["publish_time"] = pd.to_datetime(df["publish_time"], unit ="s")
    df["year_publish"] = df["publish_time"].dt.year

    province_en = {
    '黑龙江': 'Heilongjiang',
    '北京': 'Beijing',
    '广东': 'Guangdong',
    '山东': 'Shandong',
    '陕西': 'Shaanxi',
    '河南': 'Henan',
    '浙江': 'Zhejiang',
    '湖北': 'Hubei',
    '江苏': 'Jiangsu',
    '上海': 'Shanghai',
    '四川': 'Sichuan',
    '海南': 'Hainan',
    '河北': 'Hebei',
    '吉林': 'Jilin',
    '重庆': 'Chongqing'
}
    df["province_en"] = df['location_province'].map(province_en)
    df = df[['aid', "url", 'year_publish','province_en', 'location_province','matched_keyword','title', 'content_html','channel_category',
              'image_count', 'total_item_num', "content_fetched_at"]]

    return df


# to plain text
def html_to_clean_text(html: str) -> str:
    """
    Strip all HTML and return only readable text — no \\n, \\xa0,
    zero-width spaces, or any other whitespace noise.
    """
    if not html or not isinstance(html, str):
        return ""

    # parsing and dropping non-text tags
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "head",
                     "meta", "link", "img", "figure", "iframe"]):
        tag.decompose()

    # getting raw text
    text = soup.get_text(separator=" ")

    # removing every whitespace variant:
    #    \xa0  non-breaking space
    #    \u200b zero-width space
    #    \u200c/\u200d zero-width non-joiners
    #    \u3000 ideographic (CJK) space
    #    \ufeff BOM
    #    \n \r \t and plain spaces
    text = re.sub(r"[\s\xa0\u200b\u200c\u200d\u3000\ufeff]+", " ", text)

    # dropping stray HTML entities
    text = re.sub(r"&[a-zA-Z]{2,6};", " ", text)
    text = re.sub(r"&#?\w+;",         " ", text)

    # collapsing multiple spaces to one
    text = re.sub(r" {2,}", " ", text)

    return text.strip()


def safe_str(val) -> str:
    """Return empty string for None, NaN, or pandas NA — real text otherwise."""
    if val is None:
        return ""
    if isinstance(val, float) and pd.isna(val):
        return ""
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    return str(val).strip()
 
 
def build_full_text(html) -> str:
    #title = safe_str(row.get("content_title")) or safe_str(row.get("title"))
    #title  = html_to_clean_text(safe_str(row.get("title")))
    body  =  html_to_clean_text(safe_str(html)) #html_to_clean_text(safe_str(row.get("content_html"))) # поменял для гибкости

    return body

# count chars
def count_words_sentences(text: str):
    if not text:
        return 0, 0, 0

    char_count = len([c for c in text if not c.isspace()])

    phrases = list(jieba.cut(text))
    phrases = [w for w in phrases if w.strip() and not re.fullmatch(r"[^\w]+", w)]
    phrase_count = len(phrases)

    parts = re.split(r"[。！？.!?]+", text)
    sentences = [p for p in parts if p.strip()]
    sentence_count = len(sentences)

    return phrase_count, sentence_count, char_count

def add_counts(df, text_c:str):
    
    texts = df[text_c].apply(build_full_text)
    counts = texts.apply(count_words_sentences)

    df["chars_count"] = counts.str[2]
    df["phrase_count"] = counts.str[0]
    df["sentence_count"] = counts.str[1]
    df["plain_text"] = texts  
    print(f"Rows with text : {(df['plain_text'].str.len() > 0).sum()} / {len(df)}"),
    print(f"Avg length     : {df['plain_text'].str.len().mean():.0f} chars")
    return df


def stats(data, type: str = ["table", "hist"], column: str | None = None):
    if type == "table":
        if not column:
           res = data.describe(include="number")
        else:
           res = data[column].describe()
    if type == "hist":
        if not column:
            res = data.hist(figsize=(15, 15))
            plt.tight_layout()
            plt.show()
        else:
           res = data[column].hist()
           plt.tight_layout()
           plt.show()
    return res

def counts_hists(data):
    columns = ["chars_count", "phrase_count", "sentence_count"]

    fig, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(10, 14)
    )

    for ax, column in zip(axes, columns):
        sns.histplot(
            data=data,
            x=column,
            bins=70,
            ax=ax
        )
        ax.set_title(column)
        ax.set_xlabel(column)
        ax.set_ylabel("Frequency")

    plt.tight_layout()
    plt.show()