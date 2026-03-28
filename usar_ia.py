import joblib
import tkinter as tk

try:
    # Cargar el cerebro de la IA
    modelo = joblib.load('modelo_entrenado.pkl')
    vectorizador = joblib.load('vectorizador.pkl')
except FileNotFoundError:
    print("Error: No se encontraron los archivos del modelo. Asegúrate de haber entrenado la IA primero.")
    exit()

def clasificar_correo_gui():
    """
    Clasifica un correo electrónico como spam o seguro y muestra el resultado en la GUI.
    """
    texto = text_input.get("1.0", tk.END).strip() # Obtener el texto del widget Text
    
    if not texto:
        result_label.config(text="Por favor, pega el texto del correo para analizar.", fg="orange")
        return

    try:
        # Transformar el texto al formato que entiende la IA
        vectorizado = vectorizador.transform([texto])
        prediccion = modelo.predict(vectorizado)

        if prediccion[0] == 1:
            result_label.config(text="Resultado: 🚨 ¡ESTO ES SPAM!", fg="red")
        else:
            result_label.config(text="Resultado: ✅ Correo SEGURO", fg="green")
    except Exception as e:
        result_label.config(text=f"Error al clasificar: {e}", fg="red")

if __name__ == "__main__":
    # Configuración de la ventana principal
    root = tk.Tk()
    root.title("Clasificador de Correos Pro")
    root.geometry("600x400") # Tamaño inicial de la ventana

    # Etiqueta de instrucción
    instruction_label = tk.Label(root, text="Pega el texto del correo para analizar:", font=("Arial", 12))
    instruction_label.pack(pady=10)

    # Campo de texto para el correo
    text_input = tk.Text(root, height=10, width=70, font=("Arial", 10))
    text_input.pack(pady=5)

    # Botón para clasificar
    classify_button = tk.Button(root, text="Clasificar Correo", command=clasificar_correo_gui, font=("Arial", 12), bg="lightblue")
    classify_button.pack(pady=10)

    # Etiqueta para mostrar el resultado
    result_label = tk.Label(root, text="Esperando correo...", font=("Arial", 14, "bold"))
    result_label.pack(pady=10)

    # Iniciar el bucle principal de la aplicación
    root.mainloop()
