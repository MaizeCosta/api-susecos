from flask import Flask, request, jsonify
from ultralytics import YOLO
import os
import uuid

# Inicializa o Flask
app = Flask(__name__)

# Carrega o modelo YOLOv8
modelo = YOLO("modelo/modelo.pt") 

@app.route('/detectar', methods=['POST'])
def detectar_objeto():
    if 'imagem' not in request.files:
        return jsonify({"erro": "Nenhuma imagem enviada"}), 400

    imagem = request.files['imagem']

    # Salvar a imagem temporariamente
    nome_arquivo = f"temp_{uuid.uuid4()}.jpg"
    caminho_imagem = os.path.join("modelo", nome_arquivo)
    imagem.save(caminho_imagem)

    try:
        # Executar detecção
        resultados = modelo(caminho_imagem)

        # Pegar a label da detecção
        nomes = resultados[0].names
        classes_detectadas = resultados[0].boxes.cls.tolist()

        if not classes_detectadas:
            return jsonify({"resultado": "Nada detectado"})

        # Retorna o nome da primeira classe detectada
        classe_index = int(classes_detectadas[0])
        nome_detectado = nomes[classe_index]

        return jsonify({"resultado": nome_detectado})
    
    except Exception as e:
        return jsonify({"erro": str(e)}), 500

    finally:
        # Apagar imagem temporária
        if os.path.exists(caminho_imagem):
            os.remove(caminho_imagem)

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=True)
