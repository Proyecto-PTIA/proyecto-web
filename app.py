from flask import Flask, request, jsonify
import joblib
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import ast
import os
from deep_translator import GoogleTranslator

app = Flask(__name__)

# --- CONFIGURACIÓN DE RUTAS ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ruta_csv = os.path.join(BASE_DIR, "data", "recipes_processed.csv.gz")
ruta_tfidf = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl")
ruta_matrix = os.path.join(BASE_DIR, "models", "tfidf_matrix.pkl")

# --- CARGA DE MODELOS (Se hace una sola vez al iniciar) ---
print("Cargando motores de recomendación y datos...")
tfidf = joblib.load(ruta_tfidf)
tfidf_matrix = joblib.load(ruta_matrix)
recipes = pd.read_csv(ruta_csv)

def to_list(x):
    try:
        return ast.literal_eval(x)
    except:
        return x

# Pre-procesamos las listas para que las respuestas sean rápidas
recipes["ingredients_list"] = recipes["ingredients_list"].apply(to_list)
recipes["steps_list"] = recipes["steps_list"].apply(to_list)
recipes["tags_list"] = recipes["tags_list"].apply(to_list)

COLUMNAS = ["name", "ingredients_list", "steps_list", "tags_list", 
            "calories", "minutes", "num_reviews", "avg_rating", "popularity_score"]

# --- UTILS DE TRADUCCIÓN ---
def traducir_lista(items, src="en", dest="es"):
    if not items: return items
    translator = GoogleTranslator(source=src, target=dest)
    try:
        joined = " ||| ".join(items)
        translated = translator.translate(joined)
        parts = [p.strip() for p in translated.split("|||")]
        if len(parts) != len(items):
            return [translator.translate(i) for i in items]
        return parts
    except Exception as e:
        print(f"Error traduciendo lista: {e}")
        return items

def traducir_texto(texto, src="en", dest="es"):
    if not texto: return texto
    try:
        return GoogleTranslator(source=src, target=dest).translate(texto)
    except Exception as e:
        print(f"Error traduciendo texto: {e}")
        return texto

def traducir_receta(receta):
    # Traducimos los campos clave antes de enviar la respuesta
    receta["name"] = traducir_texto(receta.get("name", ""))
    receta["ingredients_list"] = traducir_lista(receta.get("ingredients_list", []))
    receta["steps_list"] = traducir_lista(receta.get("steps_list", []))
    receta["tags_list"] = traducir_lista(receta.get("tags_list", []))
    return receta

# --- ENDPOINTS ---
@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "online", "service": "S.I.R.I. Search Engine"})

@app.route("/recommend", methods=["POST"])
def recommend():
    try:
        data = request.get_json()
        # El microservicio principal enviará ingredientes en español
        ingredientes_es = data.get('ingredientes', []) 
        n = data.get('n', 12)
        alpha = data.get('alpha', 0.7)
        
        # 1. Traducir ingredientes de entrada al inglés para el modelo TF-IDF
        ingredientes_en = traducir_lista(ingredientes_es, src="es", dest="en")
        
        # 2. Lógica de recomendación por similitud de cosenos
        query = " ".join(ingredientes_en)
        query_vec = tfidf.transform([query])
        sim_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
        pop = recipes["popularity_score"].fillna(0).values

        # Ajuste de dimensiones por si acaso
        min_len = min(len(sim_scores), len(pop))
        sim_scores = sim_scores[:min_len]
        pop = pop[:min_len]

        # Normalización de popularidad
        pop_min, pop_max = pop.min(), pop.max()
        pop_norm = (pop - pop_min) / (pop_max - pop_min) if pop_max > pop_min else pop * 0

        # Score final combinado
        final_scores = alpha * sim_scores + (1 - alpha) * pop_norm
        indices = final_scores.argsort()[::-1][:n]

        resultados = recipes.iloc[indices][COLUMNAS].to_dict(orient="records")

        # 3. Traducir las recetas encontradas al español
        recetas_finales = [traducir_receta(r) for r in resultados]

        return jsonify({"recetas": recetas_finales})

    except Exception as e:
        print(f"Error en recomendación: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # Hugging Face Spaces usa el puerto 7860
    app.run(host="0.0.0.0", port=7860)