from flask import Flask, render_template, request, jsonify
import requests
import os
import json
import time
from datetime import datetime
from dotenv import load_dotenv
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

#загрузка конфигураций
load_dotenv()
app = Flask(__name__)

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise ValueError("Ключ не найден")

# инициализация Гардрейл-классификатора
print("Загрузка гардрейл-классификатора (rubert-tiny2)...")
try:
    guardrail_tokenizer = AutoTokenizer.from_pretrained("./guardrail_model_final")
    guardrail_model = AutoModelForSequenceClassification.from_pretrained("./guardrail_model_final")
    guardrail_model.eval() 
    print("Гардрейл загружен")
except Exception as e:
    print(f"Гардрейл не работает: {e}")
    guardrail_model = None

def check_relevance(text):
    #проверка текста
    if guardrail_model is None:
        return True  
    
    inputs = guardrail_tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        outputs = guardrail_model(**inputs)
    
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    relevance_score = probs[0][1].item()  #смотрим вероятность класса музейный текст или нет
    
    return relevance_score > 0.5  # Порог 0.5

# инициализация RAG
print("Инициализация RAG-поиска...")
MUSEUM_KB = [
    {"text": "Полихромная роспись скифских пекторалей IV века до н.э.", "simple": "На золотых украшениях скифов возрастом 2400 лет есть яркие разноцветные рисунки."},
    {"text": "Золотая бляшка в форме оленя из кургана Солоха", "simple": "Золотая фигурка оленя, найденная в древнем скифском захоронении."},
    {"text": "Экспозиция посвящена эпохе Петра I", "simple": "Выставка рассказывает о времени правления царя Петра Великого и его реформах."},
    {"text": "Древнеримская мозаика с изображением гладиаторов", "simple": "Картинка из маленьких цветных камешков, показывающая бой гладиаторов в Древнем Риме."},
    {"text": "Икона написана в стиле московской школы XV века", "simple": "Религиозная картина, созданная художниками Москвы в 1400-х годах."}
]

vectorizer = TfidfVectorizer()
kb_texts = [item["text"] for item in MUSEUM_KB]
kb_matrix = vectorizer.fit_transform(kb_texts)

def get_rag_context(query, top_k=2):
    #Поиск примера в базе текстов
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, kb_matrix).flatten()
    top_idx = scores.argsort()[-top_k:][::-1]
    
    context = []
    for i in top_idx:
        if scores[i] > 0.15:  # Минимальный порог схожести
            context.append(f"Пример упрощения: '{MUSEUM_KB[i]['text']}' -> '{MUSEUM_KB[i]['simple']}'")
    return "\n".join(context)

#Логирование
def log_request(input_text, guardrail_passed, model_used, output_text, latency, status):
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "input_length": len(input_text),
        "guardrail_passed": guardrail_passed,
        "model": model_used,
        "output_length": len(output_text) if output_text else 0,
        "latency_sec": round(latency, 3),
        "status": status
    }
    with open("requests.log", "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

#Flask
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/simplify', methods=['POST'])
def simplify_text():
    start_time = time.time()
    data = request.get_json()
    text = data.get('text', '').strip()

    if not text:
        return jsonify({"error": "Текст пуст"}), 400

    if len(text) > 4000:
        return jsonify({"error": "Текст слишком длинный. Максимум 4000 символов."}), 400

    # ШАГ 1: Гардрейл
    is_relevant = check_relevance(text)
    if not is_relevant:
        latency = time.time() - start_time
        log_request(text, False, "none", None, latency, "BLOCKED_BY_GUARDRAIL")
        return jsonify({"error": "Текст не распознан как музейный или исторический. Пожалуйста, введите описание экспоната."}), 400

    # ШАГ 2: RAG-поиск
    rag_context = get_rag_context(text)
    
    # ШАГ 3: Промпт
    system_prompt = """Ты — дружелюбный музейный гид. Твоя задача — переписать сложный музейный текст так, чтобы его понял школьник 7-8 класса.
Правила:
1. Используй простые слова вместо научных терминов.
2. Если термин необходим — кратко объясни его в скобках.
3. Сохраняй все ключевые факты (даты, имена, названия).
4. Отвечай на запрос на русском языке.
5. Выводи только упрощённый текст, без вступлений."""

    if rag_context:
        system_prompt += f"\n\nВот примеры того, как нужно упрощать:\n{rag_context}"

    # ШАГ 4: Вызов LLM
    model_name = "nvidia/nemotron-3.5-lightning:free" # Стабильная бесплатная модель
    
    try:
        response = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
                "HTTP-Referer": "http://localhost:5000",
                "X-Title": "Museum Text Simplifier"
            },
            json={
                "model": model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Упрости этот музейный текст:\n\n{text}"}
                ],
                "temperature": 0.5,
                "max_tokens": 800
            },
            timeout=30
        )

        latency = time.time() - start_time

        if response.status_code != 200:
            log_request(text, True, model_name, None, latency, f"API_ERROR_{response.status_code}")
            return jsonify({"error": f"Ошибка API: {response.status_code}"}), 500

        result = response.json()
        simplified_text = result['choices'][0]['message']['content'].strip()

        # Логирование итерации
        log_request(text, True, model_name, simplified_text, latency, "SUCCESS")

        return jsonify({"simplified_text": simplified_text})

    except requests.exceptions.Timeout:
        latency = time.time() - start_time
        log_request(text, True, model_name, None, latency, "TIMEOUT")
        return jsonify({"error": "Модель думает слишком долго. Попробуйте текст короче."}), 504
    except Exception as e:
        latency = time.time() - start_time
        log_request(text, True, model_name, None, latency, "EXCEPTION")
        return jsonify({"error": f"Ошибка: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(debug=True)