import nltk
import re
import ssl
from collections import Counter

try:
    ssl._create_default_https_context = ssl._create_unverified_context
except:
    pass

try:
    nltk.download('punkt', quiet=True)
except:
    nltk.download('punkt', quiet=True, raise_on_error=False)

try:
    nltk.download('stopwords', quiet=True)
except:
    pass

class LingAgent:
    def __init__(self):
        self.stopwords = []
        try:
            self.stopwords = set(nltk.corpus.stopwords.words('russian'))
        except:
            self.stopwords = set()

    def clean_text(self, text):
        sentences = []
        try:
            sentences = nltk.sent_tokenize(text, language='russian')
        except:
            for sep in ['.', '!', '?']:
                text = text.replace(sep, '.')
            sentences = [s.strip() for s in text.split('.') if len(s.strip()) > 0]
        words = re.findall(r'[а-яА-ЯёЁ]+', text)
        words = [w.lower() for w in words]
        return sentences, words

    def ttr(self, words):
        if len(words) == 0:
            return 0
        return len(set(words)) / len(words)

    def avg_sent_len(self, sentences, words):
        if len(sentences) == 0:
            return 0
        return len(words) / len(sentences)

    def freq_words(self, words, n=10):
        words_filtered = [w for w in words if w not in self.stopwords]
        return Counter(words_filtered).most_common(n)

    def cefr_level(self, avg_len, ttr):
        if avg_len < 10 and ttr > 0.6:
            return "A1"
        elif avg_len < 15 and ttr > 0.5:
            return "A2"
        elif avg_len < 20 and ttr > 0.4:
            return "B1"
        elif avg_len < 25 and ttr > 0.35:
            return "B2"
        else:
            return "C1/C2"

    def analyze(self, text):
        sentences, words = self.clean_text(text)
        ttr_val = self.ttr(words)
        avg_len = self.avg_sent_len(sentences, words)
        freq = self.freq_words(words)
        level = self.cefr_level(avg_len, ttr_val)
        return {
            'sentences': len(sentences),
            'words': len(words),
            'ttr': round(ttr_val, 3),
            'avg_len': round(avg_len, 1),
            'freq': freq,
            'level': level
        }

if __name__ == "__main__":
    agent = LingAgent()

    text_main = """
    Привет! Меня зовут Анна. Я учусь на втором курсе факультета физико-математических наук. 
    Мне нравится программировать на Python и анализировать данные. Сегодня я пишу прототип 
    лингвистического агента, который умеет оценивать сложность текста и его лексическое разнообразие. 
    Это очень интересная задача, потому что русский язык сложный и богатый. Надеюсь, что мой проект 
    поможет студентам изучать русский язык более эффективно. В будущем я хочу добавить модуль 
    исправления грамматических ошибок. Пока что это только начало, но уже работает базовая функциональность.
    """

    print("Результаты анализа основного текста")
    print("-" * 50)
    res = agent.analyze(text_main)
    print(f"Предложений: {res['sentences']}")
    print(f"Слов: {res['words']}")
    print(f"TTR (лексическое разнообразие): {res['ttr']}")
    print(f"Средняя длина предложения: {res['avg_len']}")
    print(f"Уровень CEFR: {res['level']}")
    print("\nТоп-10 частотных слов:")
    for i, (w, c) in enumerate(res['freq'], 1):
        print(f"  {i}. {w} - {c} раз")

    texts_compare = {
        "Простой": "Меня зовут Саша. Я учусь в школе. Люблю читать книги и играть с друзьями. У меня есть кот. Его зовут Барсик.",
        "Средний": "Вчера я посмотрел интересный фильм. Он рассказывает о путешествиях и приключениях. Главный герой преодолевает трудности и находит новых друзей. Мне очень понравилась музыка и игра актёров.",
        "Сложный": "Несмотря на значительные успехи в области обработки естественного языка, многие проблемы остаются нерешёнными. Флективность русского языка создаёт дополнительные трудности для морфологического анализа. Тем не менее, современные библиотеки демонстрируют высокую точность при условии достаточного объёма обучающей выборки."
    }

    print("\nСравнение трёх текстов")
    print("-" * 50)
    print(f"{'Текст':<10} {'Слов':<6} {'TTR':<6} {'Ср.длина':<8} {'CEFR'}")
    results_compare = []
    for name, txt in texts_compare.items():
        r = agent.analyze(txt)
        results_compare.append((name, r))
        print(f"{name:<10} {r['words']:<6} {r['ttr']:<6} {r['avg_len']:<8} {r['level']}")

    print("\nДиаграмма лексического разнообразия (TTR)")
    print("-" * 50)
    for name, r in results_compare:
        bar = "#" * int(r['ttr'] * 30)
        print(f"{name:8} {r['ttr']:.3f} {bar}")

    print("\nДиаграмма средней длины предложения")
    print("-" * 50)
    for name, r in results_compare:
        bar = "#" * int(r['avg_len'] * 2)
        print(f"{name:8} {r['avg_len']:.1f} слов {bar}")