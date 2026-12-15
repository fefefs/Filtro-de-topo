import os
import gc
import cv2
import glob
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# --- CONFIGURAÇÃO DOS SUFIXOS PARA A MATRIZ DE CONFUSÃO ---
SUFIXO_TOPO = "t"               # Sufixo para imagens COM topo
SUFIXOS_NAO_TOPO = ("n", "b")   # Sufixos para imagens SEM topo (nenhum ou base)
NOME_ARQUIVO_MATRIZ = "matriz_confusao.png"


def obter_cantos_documento(pontos):
    pts = pontos.reshape(-1, 2)
    soma = pts.sum(axis=1)
    dif = np.diff(pts, axis=1)

    sup_esq = tuple(map(int, pts[np.argmin(soma)]))
    inf_dir = tuple(map(int, pts[np.argmax(soma)]))
    sup_dir = tuple(map(int, pts[np.argmin(dif)]))
    inf_esq = tuple(map(int, pts[np.argmax(dif)]))

    return sup_esq, sup_dir, inf_dir, inf_esq


def classificar_nome_arquivo(caminho):
    """
    Analisa o nome do arquivo (sem extensão) para determinar o valor real (ground truth):
      - True: imagem COM topo
      - False: imagem SEM topo
      - None: nome não segue o padrão de sufixo configurado
    """
    nome_base = os.path.splitext(os.path.basename(caminho))[0].strip().lower()
    if nome_base.endswith(SUFIXO_TOPO.lower()):
        return True
    if nome_base.endswith(tuple(s.lower() for s in SUFIXOS_NAO_TOPO)):
        return False
    return None


def processar_imagem_individual(caminho):
    """
    Processa uma única imagem usando Otsu, dilate/erode, isolamento do maior contorno
    e validações geométricas baseadas no retângulo mínimo (minAreaRect).
    """
    stream = np.fromfile(caminho, dtype=np.uint8)
    imagem = cv2.imdecode(stream, cv2.IMREAD_COLOR)
    if imagem is None:
        return None

    # PASSO 1: Redimensionamento padronizado (amplia menores e reduz maiores)
    largura_padrao = 800
    alt_orig, larg_orig = imagem.shape[:2]
    fator_escala = largura_padrao / float(larg_orig)

    largura_nova = largura_padrao
    altura_nova = int(alt_orig * fator_escala)

    interpolacao = cv2.INTER_AREA if fator_escala < 1.0 else cv2.INTER_CUBIC
    baixa_res_color = cv2.resize(imagem, (largura_nova, altura_nova), interpolation=interpolacao)
    del imagem

    # PASSO 2 e 3: Cinza + GaussianBlur + Binarização Otsu
    cinza = cv2.cvtColor(baixa_res_color, cv2.COLOR_BGR2GRAY)
    desfocada = cv2.GaussianBlur(cinza, (7, 7), 0)
    _, binaria_sem_pad = cv2.threshold(desfocada, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Adiciona o padding após o Otsu
    pad = 30
    binaria = cv2.copyMakeBorder(
        binaria_sem_pad,
        top=pad, bottom=pad, left=pad, right=pad,
        borderType=cv2.BORDER_CONSTANT,
        value=0
    )
    baixa_res_color_pad = cv2.copyMakeBorder(
        baixa_res_color,
        top=pad, bottom=pad, left=pad, right=pad,
        borderType=cv2.BORDER_CONSTANT,
        value=[0, 0, 0]
    )
    alt_pad, larg_pad = binaria.shape[:2]

    # Limpeza com dilate e erode (substituindo morphologyEx)
    kernel_limpeza = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    binaria_dilatada = cv2.dilate(binaria, kernel_limpeza, iterations=1)
    binaria_limpa = cv2.erode(binaria_dilatada, kernel_limpeza, iterations=1)

    img_hough_baixa = baixa_res_color_pad.copy()
    img_topo_baixa = baixa_res_color_pad.copy()
    bordas = np.zeros_like(binaria_limpa)
    bordas_dilatadas = np.zeros_like(binaria_limpa)
    topo_encontrado_hough = False
    motivo_rejeicao = None

    # PASSO 6: Contorno principal, retângulo e isolamento para Canny/Hough
    contornos, _ = cv2.findContours(binaria_limpa, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contornos:
        motivo_rejeicao = "Sem contorno"
    else:
        maior_contorno = max(contornos, key=cv2.contourArea)

        # Cria máscara contendo APENAS o maior contorno
        mascara_maior = np.zeros_like(binaria_limpa)
        cv2.drawContours(mascara_maior, [maior_contorno], -1, 255, thickness=cv2.FILLED)

        # PASSO 4 e 5: Canny e Dilatação aplicados apenas no maior contorno
        bordas = cv2.Canny(mascara_maior, 50, 150)
        kernel_dilat = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        bordas_dilatadas = cv2.dilate(bordas, kernel_dilat, iterations=1)

        # Retângulo mínimo rotacionado do maior contorno
        retangulo = cv2.minAreaRect(maior_contorno)
        (cx, cy), (w_rect, h_rect), _ = retangulo
        cx, cy = int(cx), int(cy)
        box = np.int32(cv2.boxPoints(retangulo))

        # Cantos extraídos apenas do retângulo
        sup_esq_baixa, sup_dir_baixa, _, _ = obter_cantos_documento(box)
        largura_doc = np.linalg.norm(np.array(sup_dir_baixa) - np.array(sup_esq_baixa))

        # VALIDAÇÃO 1: Proporção (usando as dimensões do retângulo)
        menor_lado = min(w_rect, h_rect)
        aspect_ratio = (max(w_rect, h_rect) / menor_lado) if menor_lado > 0 else 1.0

        # VALIDAÇÃO 2: Centroide (usando o centro do retângulo)
        centro_img_x = larg_pad // 2
        centro_img_y = alt_pad // 2
        distancia_centro = np.sqrt((cx - centro_img_x) ** 2 + (cy - centro_img_y) ** 2)

        if aspect_ratio < 1.3:
            motivo_rejeicao = f"Proporção ({aspect_ratio:.2f})"
            cv2.drawContours(img_topo_baixa, [box], 0, (0, 0, 255), 2)
        elif distancia_centro > (larg_pad * 0.35):
            motivo_rejeicao = "Fora do centro"
            cv2.drawContours(img_topo_baixa, [box], 0, (0, 0, 255), 2)
            cv2.circle(img_topo_baixa, (cx, cy), 8, (0, 0, 255), -1)
        else:
            # PASSO 7: Transformada de Hough (aplicada somente nas bordas do maior contorno)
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

                    # Desconsidera linhas coladas na moldura
                    if (y1 <= margem_moldura and y2 <= margem_moldura) or \
                       (y1 >= alt_pad - margem_moldura and y2 >= alt_pad - margem_moldura) or \
                       (x1 <= margem_moldura and x2 <= margem_moldura) or \
                       (x1 >= larg_pad - margem_moldura and x2 >= larg_pad - margem_moldura):
                        continue

                    cv2.line(img_hough_baixa, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    angulo = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180.0 / np.pi)
                    if 35 < angulo < 145:
                        continue

                    ponto_medio = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                    y_esperado_topo = y_se + (ponto_medio[0] - x_se) * (y_sd - y_se) / dx_top
                    distancia_do_topo = abs(ponto_medio[1] - y_esperado_topo)

                    if distancia_do_topo <= 15:
                        pontos_topo.append((x1, y1))
                        pontos_topo.append((x2, y2))

            # PASSO 8: Validações usando fitLine
            cv2.drawContours(img_topo_baixa, [box], 0, (0, 255, 255), 2)
            linha_topo_valida = None

            if len(pontos_topo) >= 2:
                pts_array = np.array(pontos_topo, dtype=np.int32)

                # VALIDAÇÃO 3: Comprimento da Linha Horizontal (>= 40% da largura do retângulo)
                x_min = np.min(pts_array[:, 0])
                x_max = np.max(pts_array[:, 0])
                comprimento_linha = x_max - x_min

                if comprimento_linha >= (largura_doc * 0.4):
                    [vx, vy, x0, y0] = cv2.fitLine(pts_array, cv2.DIST_L2, 0, 0.01, 0.01)

                    # VALIDAÇÃO 4: Concordância da reta ajustada com o canto superior esquerdo do retângulo
                    x_esq_estimado = sup_esq_baixa[0]
                    y_esq_estimado = sup_esq_baixa[1]
                    x_dir_estimado = sup_dir_baixa[0]

                    if abs(vx[0]) > 1e-5:
                        y_left = int(y0[0] + (x_esq_estimado - x0[0]) * (vy[0] / vx[0]))
                        y_right = int(y0[0] + (x_dir_estimado - x0[0]) * (vy[0] / vx[0]))
                        desvio_y = abs(y_left - y_esq_estimado)

                        if desvio_y <= 30:
                            linha_topo_valida = (x_esq_estimado, y_left, x_dir_estimado, y_right)
                            topo_encontrado_hough = True
                            '''# Amostra pontos ao longo da reta encontrada (10 pontos entre esquerda e direita)
                            xs = np.linspace(x_esq_estimado, x_dir_estimado, 10).astype(int)
                            ys = np.linspace(y_left, y_right, 10).astype(int)

                            # Deslocamento de 15 pixels acima (fundo) e 15 pixels abaixo (papel)
                            offset = 15
                            acima_vals = []
                            abaixo_vals = []

                            for x_p, y_p in zip(xs, ys):
                                if 0 <= x_p < larg_pad:
                                    if y_p - offset >= 0:
                                        acima_vals.append(binaria_limpa[y_p - offset, x_p])
                                    if y_p + offset < alt_pad:
                                        abaixo_vals.append(binaria_limpa[y_p + offset, x_p])

                            # Espera-se fundo preto (média baixa) acima e papel branco (média alta) abaixo
                            media_acima = np.mean(acima_vals) if acima_vals else 255
                            media_abaixo = np.mean(abaixo_vals) if abaixo_vals else 0

                            if media_acima < 80 and media_abaixo > 175:
                                linha_topo_valida = (x_esq_estimado, y_left, x_dir_estimado, y_right)
                                topo_encontrado_hough = True
                            else:
                                motivo_rejeicao = f"Contraste topo (acima:{media_acima:.0f}, abaixo:{media_abaixo:.0f})"'''
                        else:
                            motivo_rejeicao = f"Desvio fitLine ({desvio_y}px)"
                    else:
                        motivo_rejeicao = "Reta vertical"
                else:
                    motivo_rejeicao = "Linha curta"
            else:
                motivo_rejeicao = "Sem linhas Hough"

            if linha_topo_valida is not None:
                x1, y1, x2, y2 = linha_topo_valida
                cv2.line(img_topo_baixa, (x1, y1), (x2, y2), (130, 0, 75), 3)
                cv2.circle(img_topo_baixa, (x1, y1), 8, (0, 0, 255), -1)
                cv2.circle(img_topo_baixa, (x2, y2), 8, (255, 0, 0), -1)
            else:
                cv2.line(img_topo_baixa, sup_esq_baixa, sup_dir_baixa, (130, 0, 75), 2)
                cv2.circle(img_topo_baixa, sup_esq_baixa, 6, (0, 0, 255), -1)
                cv2.circle(img_topo_baixa, sup_dir_baixa, 6, (255, 0, 0), -1)

    titulo_final = "8. Topo Validado ✓" if topo_encontrado_hough else f"8. Rejeitado ({motivo_rejeicao})"

    etapas = [
        baixa_res_color,
        desfocada,
        binaria,
        binaria_limpa,
        bordas,
        bordas_dilatadas,
        img_hough_baixa,
        img_topo_baixa
    ]

    titulos = [
        "1. Original (Padronizada)",
        "2. Cinza + GaussianBlur",
        "3. Otsu + Moldura",
        "4. Dilate + Erode",
        "5. Canny (Maior Contorno)",
        "6. Dilatação (Bordas)",
        "7. Linhas Hough",
        titulo_final
    ]

    return {
        "etapas": etapas,
        "titulos": titulos,
        "topo_hough": topo_encontrado_hough,
        "motivo": motivo_rejeicao
    }

def gerar_imagem_matriz_confusao(vp, fp, fn, vn, caminho_saida, ignoradas=0):
    """
    Gera e salva a imagem da matriz de confusão com as 4 contagens:
      - vp: Com topo -> Identificado topo
      - fp: Sem topo -> Identificado topo
      - fn: Com topo -> Não identificado topo
      - vn: Sem topo -> Não identificado topo
    """
    matriz = np.array([
        [vp, fn],  # Real: Com Topo
        [fp, vn]   # Real: Sem Topo
    ])

    rotulos_celulas = [
        ["Com Topo /\nIdentificado Topo\n(VP)", "Com Topo /\nNão Identificado\n(FN)"],
        ["Sem Topo /\nIdentificado Topo\n(FP)", "Sem Topo /\nNão Identificado\n(VN)"]
    ]

    total = vp + fp + fn + vn
    acuracia = ((vp + vn) / total * 100) if total > 0 else 0.0
    precisao = (vp / (vp + fp) * 100) if (vp + fp) > 0 else 0.0
    recall = (vp / (vp + fn) * 100) if (vp + fn) > 0 else 0.0

    fig = Figure(figsize=(7.5, 6.2), dpi=150)
    ax = fig.add_subplot(111)

    im = ax.imshow(matriz, interpolation='nearest', cmap='Blues')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Identificado Topo", "Não Identificado Topo"], fontsize=10, fontweight='bold')
    ax.set_yticklabels(["Com Topo (Real)", "Sem Topo (Real)"], fontsize=10, fontweight='bold')

    ax.set_xlabel("Predição do Algoritmo", fontsize=11, fontweight='bold', labelpad=10)
    ax.set_ylabel("Classificação Real (Nome do Arquivo)", fontsize=11, fontweight='bold', labelpad=10)

    titulo = f"Matriz de Confusão - Detecção de Topo (Total: {total})"
    if ignoradas > 0:
        sufixos_nao = "'/'".join(SUFIXOS_NAO_TOPO)
        titulo += f"\n(Arquivos sem sufixo '{SUFIXO_TOPO}'/'{sufixos_nao}' ignorados: {ignoradas})"
    ax.set_title(titulo, fontsize=12, fontweight='bold', pad=14)

    limite_cor = matriz.max() / 2.0 if matriz.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            valor = matriz[i, j]
            pct = (valor / total * 100) if total > 0 else 0.0
            cor_texto = "white" if valor > limite_cor else "black"
            texto = f"{valor}\n({pct:.1f}%)\n\n{rotulos_celulas[i][j]}"
            ax.text(
                j, i, texto,
                ha="center", va="center",
                color=cor_texto, fontsize=10, fontweight='bold'
            )

    resumo = f"Acurácia: {acuracia:.1f}%   |   Precisão: {precisao:.1f}%   |   Recall: {recall:.1f}%"
    fig.text(0.5, 0.02, resumo, ha="center", fontsize=10, fontweight='bold',
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#f0f0f0", edgecolor="#cccccc"))

    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(caminho_saida, dpi=150, bbox_inches='tight')
    return fig


class AnalisadorNotasApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Analisador em Lote - Detecção de Topo em Notas Fiscais")
        self.root.geometry("1200x750")

        self.metadados = {}
        self.lista_arquivos = []
        self.etapas_atuais = None
        self.ultima_matriz_info = None

        self.criar_interface()

    def criar_interface(self):
        top_frame = ttk.Frame(self.root, padding=10)
        top_frame.pack(side=tk.TOP, fill=tk.X)

        btn_carregar = ttk.Button(top_frame, text="📁 Selecionar Pasta de Imagens", command=self.carregar_pasta)
        btn_carregar.pack(side=tk.LEFT, padx=5)

        self.btn_matriz = ttk.Button(
            top_frame,
            text="📊 Ver Matriz de Confusão",
            command=self.abrir_janela_matriz,
            state=tk.DISABLED
        )
        self.btn_matriz.pack(side=tk.LEFT, padx=5)

        self.lbl_stats = ttk.Label(
            top_frame,
            text="Selecione uma pasta para iniciar a análise.",
            font=("Arial", 10, "bold")
        )
        self.lbl_stats.pack(side=tk.LEFT, padx=15)

        main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        left_frame = ttk.Labelframe(main_pane, text="Imagens Processadas", padding=5)
        main_pane.add(left_frame, weight=1)

        self.listbox = tk.Listbox(left_frame, font=("Consolas", 10), selectmode=tk.SINGLE)
        scrollbar = ttk.Scrollbar(left_frame, orient=tk.VERTICAL, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scrollbar.set)

        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.listbox.bind("<<ListboxSelect>>", self.ao_selecionar_imagem)

        right_frame = ttk.Labelframe(main_pane, text="Etapas de Processamento (Clique para ampliar)", padding=5)
        main_pane.add(right_frame, weight=4)

        self.fig, self.axes = plt.subplots(2, 4, figsize=(10, 6))
        self.fig.tight_layout()

        self.canvas = FigureCanvasTkAgg(self.fig, master=right_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.fig.canvas.mpl_connect('button_press_event', self.ao_clicar_sub_imagem)

    def carregar_pasta(self):
        pasta = filedialog.askdirectory(title="Selecione a pasta com imagens de notas fiscais")

        if not pasta:
            messagebox.showinfo("Aviso", "Nenhuma pasta foi selecionada.")
            return

        extensoes_validas = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp',
                             '*.JPG', '*.JPEG', '*.PNG', '*.BMP', '*.WEBP']
        arquivos_encontrados = set()

        try:
            for ext in extensoes_validas:
                padrao = os.path.join(pasta, "**", ext)
                for arq in glob.glob(padrao, recursive=True):
                    # Ignora a própria imagem da matriz de confusão de execuções anteriores
                    if os.path.basename(arq).lower() == NOME_ARQUIVO_MATRIZ.lower():
                        continue
                    arquivos_encontrados.add(os.path.normpath(arq))
        except Exception as e:
            messagebox.showerror("Erro", f"Erro ao acessar a pasta: {e}")
            return

        arquivos = sorted(arquivos_encontrados)

        if not arquivos:
            messagebox.showwarning("Aviso", "Nenhuma imagem válida foi encontrada na pasta ou nas subpastas selecionadas.")
            return

        self.metadados.clear()
        self.listbox.delete(0, tk.END)
        self.lista_arquivos.clear()
        self.btn_matriz.config(state=tk.DISABLED)

        # Contadores da Matriz de Confusão
        vp = 0  # Com topo -> Identificado topo
        fp = 0  # Sem topo -> Identificado topo
        fn = 0  # Com topo -> Não identificado topo
        vn = 0  # Sem topo -> Não identificado topo
        ignoradas = 0
        topos_hough_count = 0

        for caminho in arquivos:
            nome_arq = os.path.relpath(caminho, pasta).replace('\\', '/')
            res = processar_imagem_individual(caminho)

            if res is not None:
                pred_topo = res["topo_hough"]
                real_topo = classificar_nome_arquivo(caminho)

                self.metadados[nome_arq] = {
                    "caminho": caminho,
                    "topo_hough": pred_topo,
                    "real_topo": real_topo
                }
                self.lista_arquivos.append(nome_arq)

                if pred_topo:
                    topos_hough_count += 1

                # Atualiza a matriz de confusão
                if real_topo is True and pred_topo is True:
                    vp += 1
                    tag_cm = "VP"
                elif real_topo is False and pred_topo is True:
                    fp += 1
                    tag_cm = "FP"
                elif real_topo is True and pred_topo is False:
                    fn += 1
                    tag_cm = "FN"
                elif real_topo is False and pred_topo is False:
                    vn += 1
                    tag_cm = "VN"
                else:
                    ignoradas += 1
                    tag_cm = "??"

                simbolo = "✓" if pred_topo else "✗"
                status_str = f"[{tag_cm} | {simbolo}] {nome_arq}"

                self.listbox.insert(tk.END, status_str)
                self.listbox.see(tk.END)

                total_processadas = len(self.metadados)
                total_avaliadas = vp + fp + fn + vn
                acuracia = ((vp + vn) / total_avaliadas * 100) if total_avaliadas > 0 else 0.0

                stats_texto = (
                    f"Total: {total_processadas} | "
                    f"VP: {vp} | FP: {fp} | FN: {fn} | VN: {vn} | "
                    f"Acurácia: {acuracia:.1f}%"
                )
                self.lbl_stats.config(text=stats_texto)
                self.root.update()

            del res
            gc.collect()

        # Gera e salva a imagem da Matriz de Confusão ao final do lote
        caminho_matriz = os.path.join(pasta, NOME_ARQUIVO_MATRIZ)
        self.ultima_matriz_info = {
            "vp": vp, "fp": fp, "fn": fn, "vn": vn,
            "ignoradas": ignoradas,
            "caminho": caminho_matriz
        }
        gerar_imagem_matriz_confusao(vp, fp, fn, vn, caminho_matriz, ignoradas=ignoradas)
        self.btn_matriz.config(state=tk.NORMAL)

        if self.lista_arquivos:
            self.listbox.selection_set(0)
            self.exibir_imagem(self.lista_arquivos[0])

        self.abrir_janela_matriz()
        messagebox.showinfo(
            "Análise Concluída",
            f"Matriz de confusão salva em:\n{caminho_matriz}\n\n"
            f"Com topo -> Identificado topo (VP): {vp}\n"
            f"Sem topo -> Identificado topo (FP): {fp}\n"
            f"Com topo -> Não identificado (FN): {fn}\n"
            f"Sem topo -> Não identificado (VN): {vn}"
        )

    def abrir_janela_matriz(self):
        if not self.ultima_matriz_info:
            return

        info = self.ultima_matriz_info
        fig_cm = gerar_imagem_matriz_confusao(
            info["vp"], info["fp"], info["fn"], info["vn"],
            info["caminho"], ignoradas=info["ignoradas"]
        )

        janela = tk.Toplevel(self.root)
        janela.title("Matriz de Confusão - Detecção de Topo")
        janela.geometry("760x640")

        canvas_cm = FigureCanvasTkAgg(fig_cm, master=janela)
        canvas_cm.draw()
        canvas_cm.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def exibir_imagem(self, nome_arq):
        if nome_arq not in self.metadados:
            return

        caminho = self.metadados[nome_arq]["caminho"]
        res = processar_imagem_individual(caminho)
        if res is None:
            return

        self.etapas_atuais = res
        axes_flat = self.axes.ravel()

        for idx in range(8):
            ax = axes_flat[idx]
            ax.clear()

            img = res["etapas"][idx]
            title = res["titulos"][idx]

            if len(getattr(img, 'shape', [])) == 2:
                ax.imshow(img, cmap='gray')
            else:
                ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

            ax.set_title(title, fontsize=8)
            ax.axis("off")
            rect = patches.Rectangle((0, 0), 1, 1, transform=ax.transAxes, linewidth=1.5, edgecolor='black', facecolor='none')
            ax.add_patch(rect)

        self.fig.tight_layout()
        self.canvas.draw()
        gc.collect()

    def ao_selecionar_imagem(self, event):
        selecao = self.listbox.curselection()
        if selecao:
            idx = selecao[0]
            nome_arq = self.lista_arquivos[idx]
            self.exibir_imagem(nome_arq)

    def ao_clicar_sub_imagem(self, event):
        if event.inaxes is None or self.etapas_atuais is None:
            return

        selecao = self.listbox.curselection()
        if not selecao:
            return

        nome_arq = self.lista_arquivos[selecao[0]]
        etapas = self.etapas_atuais["etapas"]
        titulos = self.etapas_atuais["titulos"]

        axes_list = self.fig.get_axes()
        for idx, ax in enumerate(axes_list):
            if ax == event.inaxes and idx < len(etapas):
                fig_det, ax_det = plt.subplots(num=f"Detalhe: {nome_arq} - {titulos[idx]}")
                img = etapas[idx]

                if len(getattr(img, 'shape', [])) == 2:
                    ax_det.imshow(img, cmap='gray')
                else:
                    ax_det.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

                ax_det.set_title(f"Ampliado - {nome_arq} ({titulos[idx]})")
                ax_det.axis("off")
                fig_det.canvas.draw()
                plt.show(block=False)
                break


if __name__ == "__main__":
    root = tk.Tk()
    app = AnalisadorNotasApp(root)
    root.mainloop()