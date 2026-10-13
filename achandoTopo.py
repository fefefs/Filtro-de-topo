import os
import gc
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

def obter_cantos_documento(pontos):
    pts = pontos.reshape(-1, 2)
    soma = pts.sum(axis=1)
    dif = np.diff(pts, axis=1)

    sup_esq = tuple(map(int, pts[np.argmin(soma)]))
    inf_dir = tuple(map(int, pts[np.argmax(soma)]))
    sup_dir = tuple(map(int, pts[np.argmin(dif)]))
    inf_esq = tuple(map(int, pts[np.argmax(dif)]))

    return sup_esq, sup_dir, inf_dir, inf_esq

def processar_imagem_individual(caminho):
    """Processa uma única imagem em tempo real (Sob Demanda)."""
    stream = np.fromfile(caminho, dtype=np.uint8)
    imagem = cv2.imdecode(stream, cv2.IMREAD_COLOR)
    if imagem is None:
        return None

    # PASSO 1: Redimensionamento Dinâmico (Baixo uso de RAM)
    max_largura = 800
    alt_orig, larg_orig = imagem.shape[:2]
    fator_escala = max_largura / float(larg_orig) if larg_orig > max_largura else 1.0

    largura_reduzida = int(larg_orig * fator_escala)
    altura_reduzida = int(alt_orig * fator_escala)
    
    baixa_res_color = cv2.resize(imagem, (largura_reduzida, altura_reduzida), interpolation=cv2.INTER_AREA)
    del imagem # Libera a imagem pesada imediatamente

    # PASSO 2: Tons de cinza e Desfoque Gaussiano
    cinza_baixa = cv2.cvtColor(baixa_res_color, cv2.COLOR_BGR2GRAY)
    suavizada = cv2.GaussianBlur(cinza_baixa, (15, 15), 0)

    # PASSO 3: Binarização de Otsu + Fechamento Morfológico
    _, binaria = cv2.threshold(suavizada, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel_fechamento = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    binaria_limpa = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, kernel_fechamento)

    # PASSO 4: Bordas Canny
    bordas = cv2.Canny(binaria_limpa, 50, 150)

    # PASSO 5: Dilatação nas bordas Canny
    kernel_dilat = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    bordas_dilatadas = cv2.dilate(bordas, kernel_dilat, iterations=1)

    # PASSO 6: Identificação do contorno principal
    contornos, _ = cv2.findContours(binaria_limpa, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None

    contornos = sorted(contornos, key=cv2.contourArea, reverse=True)
    maior_contorno = contornos[0]
    casca_convexa = cv2.convexHull(maior_contorno)

    sup_esq_baixa, sup_dir_baixa, _, _ = obter_cantos_documento(casca_convexa)

    # PASSO 7: Transformada de Hough
    img_hough_baixa = baixa_res_color.copy()

    linhas = cv2.HoughLinesP(
        bordas_dilatadas, 
        rho=1, 
        theta=np.pi / 180, 
        threshold=20, 
        minLineLength=15, 
        maxLineGap=30
    )

    pontos_topo = []

    if linhas is not None:
        x_se, y_se = sup_esq_baixa
        x_sd, y_sd = sup_dir_baixa
        dx_top = x_sd - x_se if x_sd != x_se else 1

        for linha in linhas:
            x1, y1, x2, y2 = map(int, linha.ravel())
            cv2.line(img_hough_baixa, (x1, y1), (x2, y2), (0, 255, 0), 2)

            angulo = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180.0 / np.pi)
            if angulo > 35 and angulo < 145:
                continue

            ponto_medio = (int((x1 + x2) / 2), int((y1 + y2) / 2))
            y_esperado_topo = y_se + (ponto_medio[0] - x_se) * (y_sd - y_se) / dx_top
            distancia_do_topo = abs(ponto_medio[1] - y_esperado_topo)

            if distancia_do_topo <= 15:
                pontos_topo.append((x1, y1))
                pontos_topo.append((x2, y2))

    # PASSO 8: Unificação do Topo
    img_topo_baixa = baixa_res_color.copy()
    cv2.drawContours(img_topo_baixa, [casca_convexa], -1, (0, 255, 255), 2)

    linha_topo_valida = None
    topo_encontrado_hough = False

    if len(pontos_topo) >= 2:
        pts_array = np.array(pontos_topo, dtype=np.int32)
        [vx, vy, x0, y0] = cv2.fitLine(pts_array, cv2.DIST_L2, 0, 0.01, 0.01)

        x_left = sup_esq_baixa[0]
        x_right = sup_dir_baixa[0]

        if abs(vx[0]) > 1e-5:
            y_left = int(y0[0] + (x_left - x0[0]) * (vy[0] / vx[0]))
            y_right = int(y0[0] + (x_right - x0[0]) * (vy[0] / vx[0]))
        else:
            y_left = sup_esq_baixa[1]
            y_right = sup_dir_baixa[1]

        linha_topo_valida = (x_left, y_left, x_right, y_right)
        topo_encontrado_hough = True

    if linha_topo_valida is not None:
        x1, y1, x2, y2 = linha_topo_valida
        cv2.line(img_topo_baixa, (x1, y1), (x2, y2), (130, 0, 75), 3)
        cv2.circle(img_topo_baixa, (x1, y1), 5, (0, 0, 255), -1)
        cv2.circle(img_topo_baixa, (x2, y2), 5, (255, 0, 0), -1)
    else:
        cv2.line(img_topo_baixa, sup_esq_baixa, sup_dir_baixa, (130, 0, 75), 3)
        cv2.circle(img_topo_baixa, sup_esq_baixa, 5, (0, 0, 255), -1)
        cv2.circle(img_topo_baixa, sup_dir_baixa, 5, (255, 0, 0), -1)

    etapas = [
        baixa_res_color, 
        suavizada, 
        baixa_res_color, 
        binaria_limpa, 
        bordas, 
        bordas_dilatadas,
        img_hough_baixa, 
        img_topo_baixa
    ]
    
    titulos = [
        "1. Original (Reduzida)", 
        "2. Cinza + Blur", 
        f"3. Reduzida ({int(fator_escala*100)}%)", 
        "4. Binarização", 
        "5. Canny", 
        "6. Dilatação",
        "7. Linhas Hough", 
        "8. Topo Final"
    ]

    return {
        "etapas": etapas,
        "titulos": titulos,
        "topo_hough": topo_encontrado_hough
    }

class AnalisadorNotasApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Analisador em Lote - Detecção de Topo em Notas Fiscais")
        self.root.geometry("1200x750")

        # Armazena apenas caminhos e status (sem carregar imagens pesadas na memória)
        self.metadados = {}
        self.lista_arquivos = []
        self.etapas_atuais = None

        self.criar_interface()

    def criar_interface(self):
        top_frame = ttk.Frame(self.root, padding=10)
        top_frame.pack(side=tk.TOP, fill=tk.X)

        btn_carregar = ttk.Button(top_frame, text="📁 Selecionar Pasta de Imagens", command=self.carregar_pasta)
        btn_carregar.pack(side=tk.LEFT, padx=5)

        self.lbl_stats = ttk.Label(
            top_frame, 
            text="Selecione uma pasta para iniciar a análise.", 
            font=("Arial", 11, "bold")
        )
        self.lbl_stats.pack(side=tk.LEFT, padx=20)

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

        extensoes_validas = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
        arquivos = []

        try:
            for item in os.listdir(pasta):
                caminho_completo = os.path.join(pasta, item)
                if os.path.isfile(caminho_completo) and item.lower().endswith(extensoes_validas):
                    arquivos.append(caminho_completo)
        except Exception as e:
            messagebox.showerror("Erro", f"Erro ao acessar a pasta: {e}")
            return

        if not arquivos:
            messagebox.showwarning("Aviso", "Nenhuma imagem válida foi encontrada na pasta selecionada.")
            return

        self.metadados.clear()
        self.listbox.delete(0, tk.END)
        self.lista_arquivos.clear()

        topos_hough_count = 0

        # Análise rápida item a item liberando memória a cada passo
        for caminho in arquivos:
            nome_arq = os.path.basename(caminho)
            res = processar_imagem_individual(caminho)

            if res is not None:
                topo_hough = res["topo_hough"]
                self.metadados[nome_arq] = {
                    "caminho": caminho,
                    "topo_hough": topo_hough
                }
                self.lista_arquivos.append(nome_arq)

                if topo_hough:
                    topos_hough_count += 1
                    status_str = f"[Hough ✓] {nome_arq}"
                else:
                    status_str = f"[Hull ✗]  {nome_arq}"

                self.listbox.insert(tk.END, status_str)
            
            # Garante liberação de memória RAM acumulada durante a contagem
            del res
            gc.collect()

        total_processadas = len(self.metadados)
        porcentagem = (topos_hough_count / total_processadas * 100) if total_processadas > 0 else 0.0

        stats_texto = (
            f"Total: {total_processadas} | "
            f"Topos via Hough: {topos_hough_count} | "
            f"Taxa de Sucesso: {porcentagem:.1f}%"
        )
        self.lbl_stats.config(text=stats_texto)

        if self.lista_arquivos:
            self.listbox.selection_set(0)
            self.exibir_imagem(self.lista_arquivos[0])

    def exibir_imagem(self, nome_arq):
        if nome_arq not in self.metadados:
            return

        caminho = self.metadados[nome_arq]["caminho"]
        res = processar_imagem_individual(caminho)
        if res is None:
            return

        self.etapas_atuais = res

        self.fig.clf()
        axes_flat = self.fig.subplots(2, 4).ravel()

        for idx in range(8):
            ax = axes_flat[idx]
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