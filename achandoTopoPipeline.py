import cv2
import numpy as np

def obter_cantos_documento(pontos):
    pts = pontos.reshape(-1, 2)
    soma = pts.sum(axis=1)
    dif = np.diff(pts, axis=1)

    sup_esq = tuple(map(int, pts[np.argmin(soma)]))
    inf_dir = tuple(map(int, pts[np.argmax(soma)]))
    sup_dir = tuple(map(int, pts[np.argmin(dif)]))
    inf_esq = tuple(map(int, pts[np.argmax(dif)]))

    return sup_esq, sup_dir, inf_dir, inf_esq

def verificar_topo_imagem(caminho_imagem):
    """
    Processa uma única imagem e retorna True se achou o topo via Hough e 
    passou por todas as validações geométricas (centroide, proporção e fitLine), 
    ou False caso não tenha encontrado/validado.
    """
    stream = np.fromfile(caminho_imagem, dtype=np.uint8)
    imagem = cv2.imdecode(stream, cv2.IMREAD_COLOR)
    
    if imagem is None:
        return False

    # PASSO 1: Redimensionamento Dinâmico (sem o copyMakeBorder ainda)
    baixa_res_color = cv2.resize(imagem, (largura_reduzida, altura_reduzida), interpolation=cv2.INTER_AREA)
    del imagem

    # PASSO 2 e 3: Cinza + Blur + Otsu na imagem original redimensionada
    cinza = cv2.cvtColor(baixa_res_color, cv2.COLOR_BGR2GRAY)
    desfocada = cv2.GaussianBlur(cinza, (5, 5), 0)
    _, binaria = cv2.threshold(desfocada, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Agora adiciona o padding na imagem binária (valor 0 = preto)
    pad = 30
    binaria = cv2.copyMakeBorder(
        binaria,
        top=pad, bottom=pad, left=pad, right=pad,
        borderType=cv2.BORDER_CONSTANT,
        value=0
    )
    alt_pad, larg_pad = binaria.shape[:2]

    kernel_fechamento = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    binaria_limpa = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, kernel_fechamento)

    # PASSO 4 e 5: Bordas e Dilatação
    bordas = cv2.Canny(binaria_limpa, 50, 150)
    kernel_dilat = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    bordas_dilatadas = cv2.dilate(bordas, kernel_dilat, iterations=1)

    # PASSO 6: Contorno principal e Validações de Geometria
    contornos, _ = cv2.findContours(binaria_limpa, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return False

    contornos = sorted(contornos, key=cv2.contourArea, reverse=True)
    maior_contorno = contornos[0]
    
    # VALIDAÇÃO 1: Proporção (Alongamento)
    _, _, w, h = cv2.boundingRect(maior_contorno)
    aspect_ratio = max(w, h) / min(w, h) if min(w, h) > 0 else 1
    if aspect_ratio < 1.3: # Rejeita contornos que sejam quase quadrados perfeitos
        return False

    # VALIDAÇÃO 2: Centroide (Centralidade na Imagem)
    M = cv2.moments(maior_contorno)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
    else:
        cx, cy = 0, 0
    
    centro_img_x = larg_pad // 2
    centro_img_y = alt_pad // 2
    distancia_centro = np.sqrt((cx - centro_img_x)**2 + (cy - centro_img_y)**2)
    
    # Tolerância de 35% da largura. Se estiver no canto da tela, ignora.
    if distancia_centro > (larg_pad * 0.35):
        return False

    casca_convexa = cv2.convexHull(maior_contorno)
    sup_esq_baixa, sup_dir_baixa, _, _ = obter_cantos_documento(casca_convexa)

    # PASSO 7: Transformada de Hough
    linhas = cv2.HoughLinesP(
        bordas_dilatadas, 
        rho=1, 
        theta=np.pi / 180, 
        threshold=20, 
        minLineLength=15, 
        maxLineGap=30
    )

    pontos_topo = []
    margem_moldura = pad + 3 

    if linhas is not None:
        x_se, y_se = sup_esq_baixa
        x_sd, y_sd = sup_dir_baixa
        dx_top = x_sd - x_se if x_sd != x_se else 1

        for linha in linhas:
            x1, y1, x2, y2 = map(int, linha.ravel())

            if (y1 <= margem_moldura and y2 <= margem_moldura) or \
               (y1 >= alt_pad - margem_moldura and y2 >= alt_pad - margem_moldura) or \
               (x1 <= margem_moldura and x2 <= margem_moldura) or \
               (x1 >= larg_pad - margem_moldura and x2 >= larg_pad - margem_moldura):
                continue

            angulo = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180.0 / np.pi)
            if angulo > 35 and angulo < 145:
                continue

            ponto_medio = (int((x1 + x2) / 2), int((y1 + y2) / 2))
            y_esperado_topo = y_se + (ponto_medio[0] - x_se) * (y_sd - y_se) / dx_top
            distancia_do_topo = abs(ponto_medio[1] - y_esperado_topo)

            if distancia_do_topo <= 15:
                pontos_topo.append((x1, y1))
                pontos_topo.append((x2, y2))

    # PASSO 8: Validações usando fitLine
    topo_encontrado_hough = False

    if len(pontos_topo) >= 2:
        pts_array = np.array(pontos_topo, dtype=np.int32)
        
        # VALIDAÇÃO 3: Comprimento da Linha Horizontal
        x_min = np.min(pts_array[:, 0])
        x_max = np.max(pts_array[:, 0])
        comprimento_linha = x_max - x_min
        
        # A reta encontrada precisa cobrir pelo menos 40% da largura do documento encontrado
        if comprimento_linha >= (w * 0.4):
            [vx, vy, x0, y0] = cv2.fitLine(pts_array, cv2.DIST_L2, 0, 0.01, 0.01)
            
            # VALIDAÇÃO 4: Concordância da reta ajustada com a estimativa do polígono
            x_esq_estimado = sup_esq_baixa[0]
            y_esq_estimado = sup_esq_baixa[1]
            
            if abs(vx[0]) > 1e-5:
                # Projeta a coordenada Y da reta na posição X da ponta esquerda
                y_calculado_reta = int(y0[0] + (x_esq_estimado - x0[0]) * (vy[0] / vx[0]))
                desvio_y = abs(y_calculado_reta - y_esq_estimado)
                
                # Aceita se a linha final não desviar mais de 30 pixels do canto projetado
                if desvio_y <= 30:
                    topo_encontrado_hough = True

    return topo_encontrado_hough


