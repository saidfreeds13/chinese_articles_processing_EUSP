import deepl


def translate(text):
    api = input("Input API:")
    client = deepl.DeepLClient(api)
    #translator = deepl.Translator(api)
    results_en = client.translate_text(text, target_lang="EN-US")
    results_ru = client.translate_text(text, target_lang="RU")
    
    return [result.text for result in results_en],  [result.text for result in results_ru]
