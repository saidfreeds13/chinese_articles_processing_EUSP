import deepl


def translate(text):
    api = input("Input API:")
    translator = deepl.Translator(api)
    results_en = translator.translate_text(text, target_lang="EN-US")
    results_ru = translator.translate_text(text, target_lang="RU")
    
    return [result.text for result in results_en],  [result.text for result in results_ru]
