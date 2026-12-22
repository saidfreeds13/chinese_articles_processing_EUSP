import deepl

translator = deepl.Translator("1ac52d15-5f74-494c-8795-66da3c660e98:fx")

def translate(text):
    results_en = translator.translate_text(text, target_lang="EN-US")
    results_ru = translator.translate_text(text, target_lang="RU")
    
    return [result.text for result in results_en],  [result.text for result in results_ru]
