import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog

def carregar_imagem():
    root = tk.Tk()
    root.withdraw()

    caminho_imagem = filedialog.askopenfilename(
        title="Selecione uma imagem",
        filetypes=[("Arquivos de Imagem", "*.jpg *.jpeg *.png *.bmp *.webp")]
    )
    return caminho_imagem

def processar_imagem():
    caminho = carregar_imagem()
    
    if not caminho:
        print("Nenhuma imagem foi selecionada.")
        return

    # Leitura com suporte a caminhos com acentos/caracteres especiais
    stream = np.fromfile(caminho, dtype=np.uint8)
    imagem = cv2.imdecode(stream, cv2.IMREAD_COLOR)
    
    if imagem is None:
        print("Erro ao carregar a imagem. Verifique o arquivo.")
        return

    # Converte para escala de cinza
    cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)

    # Detecção de bordas
    bordas = cv2.Canny(cinza, 50, 150)

    # Transformada de Hough Probabilística (HoughLinesP)
    linhas = cv2.HoughLinesP(
        bordas, 
        rho=1, 
        theta=np.pi/180, 
        threshold=50, 
        minLineLength=30, 
        maxLineGap=10
    )

    imagem_resultado = imagem.copy()

    # Desenho seguro das linhas
    if linhas is not None:
        for linha in linhas:
            # np.reshape garante 4 elementos [x1, y1, x2, y2]
            coords = np.array(linha).flatten()
            if len(coords) == 4:
                x1, y1, x2, y2 = coords
                cv2.line(imagem_resultado, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            else:
                print("Formato de linha inesperado:", linha)

    # Exibição dos resultados
    cv2.imshow("Imagem Original", imagem)
    cv2.imshow("Bordas (Canny)", bordas)
    cv2.imshow("Linhas Detectadas (Hough)", imagem_resultado)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    processar_imagem()