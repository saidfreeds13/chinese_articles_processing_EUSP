import deepl


def translate(text):
    api = input("Input API:")
    client = deepl.DeepLClient(api)
    #translator = deepl.Translator(api)
    results_en = client.translate_text(text, target_lang="EN-US")
    results_ru = client.translate_text(text, target_lang="RU")
    
    if isinstance(results_en, list):
        return [r.text for r in results_en], [r.text for r in results_ru]
    return results_en.text, results_ru.text

