import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# 1. Cargar datos
df = pd.read_csv('datos_gym.csv')

# 2. Convertir texto a números
vectorizador = TfidfVectorizer()
X = vectorizador.fit_transform(df['cuerpo_correo'])
y = df['es_spam']

# 3. Entrenar la IA
modelo = MultinomialNB()
modelo.fit(X, y)

# 4. Guardar los archivos (El cerebro)
joblib.dump(modelo, 'modelo_entrenado.pkl')
joblib.dump(vectorizador, 'vectorizador.pkl')

print("✅ IA entrenada. Se han creado los archivos .pkl")