import deepl
import pandas as pd

def translate(text):
    api = input("Input API:")
    client = deepl.DeepLClient(api)
    
    formatted_topics = [
        ", ".join(t) if isinstance(t, (list, tuple)) else str(t)
        for t in text
    ]
    
    results_en = client.translate_text(formatted_topics, target_lang="EN-US")
    results_ru = client.translate_text(formatted_topics, target_lang="RU")
    
    return pd.DataFrame({
        "Topic": range(len(formatted_topics)),
        "Original": formatted_topics,
        "English": [r.text for r in results_en],
        "Russian": [r.text for r in results_ru],
        })

