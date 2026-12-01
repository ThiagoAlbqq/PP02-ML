"""
Experimento 2: ResNet-18, VGG-16 (BN) e InceptionV3 com pesos OFICIAIS da ImageNet-1k,
AJUSTE FINO da rede inteira (nenhuma camada congelada) na PlantVillage (color, 38 classes).
A camada final de cada rede é trocada por uma nova com 38 saídas (inicialização aleatória).

Uso: ajuste os "botões" na seção CONFIGURAÇÃO GERAL abaixo e rode:
    python exp2_plantvillage_finetuning.py
O script retoma de onde parou se for interrompido (checkpoints em saida_exp2/checkpoints).
"""
import copy
import hashlib
import json
import math
import os
import queue
import random
import subprocess
import threading
import time
import warnings
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import matplotlib
matplotlib.use('Agg')  # só salva as figuras em arquivo (funciona sem interface gráfica)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torchvision
from PIL import Image, ImageEnhance
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import (accuracy_score, auc, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision import transforms as T
from tqdm import tqdm

import preprocessamento as PP

# Limiar do agrupamento por embeddings, escolhido pela varredura (maior grupo cai de 279 a 0,82 para 10 a 0,87).
LIMIAR_EMBEDDING = 0.87

# =====================================================================
# CONFIGURAÇÃO GERAL: todos os "botões" do experimento ficam aqui
# =====================================================================

# --- Modo de execução -------------------------------------------------
# True roda o pipeline inteiro com ~10% dos dados e 2 épocas, só para conferir
# que nada quebra. Para os resultados oficiais, use False.
MODO_RAPIDO = os.environ.get('EXP2_RAPIDO') == '1'   # no Colab: os.environ['EXP2_RAPIDO']='1' ANTES do import

# Pelo protocolo, o TESTE é usado UMA única vez, com os modelos já congelados.
#   False -> todas as análises usam a VALIDAÇÃO (use enquanto ajusta a LR);
#   True  -> as análises finais usam o TESTE (o modelo final continua escolhido pela validação).
LIBERAR_TESTE = True

# --- Pré-processamento e aumento de dados (afetam os dados: declarar no relatório) ----
REMOVER_SUSPEITAS    = False  # True: descarta imagens escuras/borradas sinalizadas por Image_Verify
USAR_COPIAS_COR      = False  # redundante com o ColorJitter online (±15% contra ±8% da cópia) e dobra o treino
USAR_REMOCAO_FUNDO   = False  # NUNCA ligar: a segmentação por saturação apagava tecido doente (lesões claras)
USAR_TROCA_FUNDO     = True   # aumento: no treino, troca o fundo por um fundo aleatório sem relação com a classe
P_TROCA_FUNDO        = 0.5    # probabilidade da troca (só afeta imagens com máscara, ~95%)
AVALIAR_FUNDO_NEUTRO = True   # diagnóstico: mede também o teste com fundo neutro (dependência do fundo)
DIR_MASCARAS         = Path('mascaras')   # pasta local (rápida); o .tar de backup fica no Drive
# Ablação do aumento de fundo: nome da variante -> probabilidade de troca. Cada rede é treinada nas duas,
# com as MESMAS sementes, para a comparação ser pareada.
VARIANTES_FUNDO = {'sem_troca': 0.0, 'com_troca': P_TROCA_FUNDO} if USAR_TROCA_FUNDO else {'sem_troca': 0.0}
USAR_PESOS_IMAGENET  = True   # False só para testes de código sem internet

# --- Protocolo experimental (IDÊNTICO para todas as redes) -------------
K                  = 38    # número de classes da PlantVillage
SEMENTE_PARTICAO   = 42    # semente fixa da partição 70/15/15
FRACAO_TREINO      = 0.5   # subamostra estratificada fixa do treino (50% permitido pelo enunciado)
TAM_LOTE           = 64
MAX_EPOCAS         = 10
PACIENCIA          = 3     # parada antecipada: épocas sem melhora da F1 macro de validação (ajuste fino converge rápido)
EPOCAS_AQUECIMENTO = 2     # aquecimento linear da taxa de aprendizado

# Otimizador: SGD com momento de Nesterov, o mesmo para todas as redes.
LR                 = 0.001 # ajuste fino pede LR menor que o treino do zero (0.01)
MOMENTO            = 0.9
DECAIMENTO_PESOS   = 5e-4
CLIP_GRAD          = 5.0
PESO_AUX_INCEPTION = 0.4   # peso da perda do classificador auxiliar da InceptionV3

# --- Busca de hiperparâmetros (orçamento DECLARADO) --------------------
BUSCAR_LR    = False                  # True: calibra a LR na ResNet-18 e a transfere para as demais
GRADE_LR     = [0.0003, 0.001, 0.003]
EPOCAS_BUSCA = 5

# --- Experimentos: rede -> lista de sementes ----------------------------
# Redes baratas primeiro, VGG-16 (a mais cara) por último.
EXPERIMENTOS = {
    'exp2': {'resnet18': [42, 43, 44], 'inception_v3': [42], 'vgg16_bn': [42]},
}
SEMENTE_PRINCIPAL = 42

# Resolução de entrada. ATENÇÃO: InceptionV3 em 299 é um FATOR DE CONFUSÃO na comparação.
TAMANHO_ENTRADA = {'resnet18': 224, 'vgg16_bn': 224, 'inception_v3': 299}
NOMES_EXIBICAO = {'resnet18': 'ResNet-18', 'vgg16_bn': 'VGG-16 (BN)', 'inception_v3': 'InceptionV3'}
CORES_REDE = {'resnet18': '#1f77b4', 'vgg16_bn': '#d62728', 'inception_v3': '#2ca02c'}

# Normalização com as estatísticas da ImageNet (exigência do protocolo)
MEDIA_IMAGENET = [0.485, 0.456, 0.406]
DESVIO_IMAGENET = [0.229, 0.224, 0.225]

# --- Avaliação ------------------------------------------------------------
N_BOOTSTRAP      = 1000   # reamostragens do IC 95% da F1 macro
N_IMGS_TEMPO_GPU = 1000   # imagens usadas para medir o tempo de predição em GPU
MEDIR_CPU        = True   # mede também em CPU (cenário mais próximo de um celular)
N_IMGS_TEMPO_CPU = 50     # em CPU medimos 50 imagens (lote 1) e extrapolamos para 1.000

# --- Ajustes automáticos do modo rápido ----------------------------------
FRACAO_RAPIDO = 0.10
if MODO_RAPIDO:
    MAX_EPOCAS, PACIENCIA, EPOCAS_AQUECIMENTO = 2, 2, 1
    EXPERIMENTOS = {e: {r: [SEMENTE_PRINCIPAL] for r in redes} for e, redes in EXPERIMENTOS.items()}
    N_BOOTSTRAP, GRADE_LR, EPOCAS_BUSCA = 100, [0.001], 1
    N_IMGS_TEMPO_GPU, N_IMGS_TEMPO_CPU = 100, 10

assert MODO_RAPIDO or FRACAO_TREINO >= 0.5, 'O enunciado só permite subamostrar até 50% do treino.'

# --- Dispositivo e desempenho ---------------------------------------------
DEVICE    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USAR_AMP  = DEVICE.type == 'cuda'
N_WORKERS = 0 if os.name == 'nt' else min(4, os.cpu_count() or 2)
torch.backends.cudnn.benchmark = True  # mais rápido, com pequena não determinância (declarar no relatório)

# --- Constantes de apresentação ---------------------------------------------
CULTURA_PT = {'Apple': 'Maçã', 'Blueberry': 'Mirtilo', 'Cherry_(including_sour)': 'Cereja',
              'Corn_(maize)': 'Milho', 'Grape': 'Uva', 'Orange': 'Laranja', 'Peach': 'Pêssego',
              'Pepper,_bell': 'Pimentão', 'Potato': 'Batata', 'Raspberry': 'Framboesa',
              'Soybean': 'Soja', 'Squash': 'Abóbora', 'Strawberry': 'Morango', 'Tomato': 'Tomate'}

METRICAS = ['acuracia', 'precisao_macro', 'sensibilidade_macro', 'f1_macro', 'auc_macro']
ROTULOS_MET = {'acuracia': 'Acurácia', 'precisao_macro': 'Precisão', 'sensibilidade_macro': 'Sensibilidade',
               'f1_macro': 'F1 macro', 'auc_macro': 'AUC macro'}


def configurar():
    """Monta pastas e atalhos a partir dos botões da configuração geral."""
    base = Path('saida_exp2_rapido' if MODO_RAPIDO else 'saida_exp2')  # rápido não mistura com o oficial
    cfg = SimpleNamespace(dir_saida=base)
    cfg.dir_tab, cfg.dir_fig, cfg.dir_ckpt, cfg.dir_hist, cfg.dir_pred = (
        base / n for n in ['tabelas', 'figuras', 'checkpoints', 'historicos', 'predicoes'])
    for d in (cfg.dir_tab, cfg.dir_fig, cfg.dir_ckpt, cfg.dir_hist, cfg.dir_pred):
        d.mkdir(parents=True, exist_ok=True)
    cfg.conj = 'teste' if LIBERAR_TESTE else 'val'
    cfg.conjuntos = ['val'] + (['teste'] if LIBERAR_TESTE else [])
    return cfg


def salvar_figura(cfg, fig, nome):
    fig.savefig(cfg.dir_fig / f'{nome}.png', bbox_inches='tight', dpi=150)
    plt.close(fig)


# =====================================================================
# 0. Reprodutibilidade
# =====================================================================
def definir_sementes(semente):
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    torch.cuda.manual_seed_all(semente)


def semear_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


# =====================================================================
# 1. Dados: download, inventário, limpeza
# =====================================================================
DIR_REPO = Path('dados') / 'PlantVillage-Dataset'
DIR_DADOS = DIR_REPO / 'raw' / 'color'
DIR_AUG = DIR_REPO / 'raw' / 'color_aug'   # fora de raw/color, para o inventário não reler as cópias


def baixar_base():
    """Clona só a pasta raw/color do repositório (requer git instalado)."""
    if DIR_DADOS.exists():
        print('Base já disponível em', DIR_DADOS)
        return
    DIR_REPO.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['git', 'clone', '--depth', '1', '--filter=blob:none', '--sparse',
                    'https://github.com/spMohanty/PlantVillage-Dataset.git', str(DIR_REPO)], check=True)
    subprocess.run(['git', '-C', str(DIR_REPO), 'sparse-checkout', 'set', 'raw/color'], check=True)


def separar_classe(nome):
    cultura, condicao = nome.split('___')
    return cultura, condicao


def eh_sadia(nome):
    return 'healthy' in separar_classe(nome)[1].lower()


def nome_curto(nome, n=26):
    cultura, condicao = separar_classe(nome)
    condicao = 'sadia' if eh_sadia(nome) else condicao.replace('_', ' ')
    return f'{CULTURA_PT.get(cultura, cultura)}: {condicao[:n]}'


def md5_arquivo(caminho):
    with open(caminho, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


def dhash(caminho):
    img = Image.open(caminho).convert('L').resize((9, 8), Image.LANCZOS)
    a = np.asarray(img, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int(''.join('1' if b else '0' for b in bits), 2)


def criar_grupos(df, limiar=3):
    """Agrupa quase-duplicatas (dHash, distância de Hamming <= limiar) com bucketing + union-find.
    (Não é mais usada: o agrupamento oficial é por embeddings, ver criar_grupos_embedding.)"""
    with ThreadPoolExecutor(6) as ex:
        hashes = list(tqdm(ex.map(lambda a: dhash(DIR_DADOS / a), df.arquivo),
                           total=len(df), desc='dHash'))
    pai = list(range(len(df)))

    def achar(x):
        while pai[x] != x:
            pai[x] = pai[pai[x]]
            x = pai[x]
        return x

    for bloco in range(4):  # distância <= 3 => pelo menos 1 dos 4 blocos de 16 bits é idêntico
        baldes = defaultdict(list)
        for i, h in enumerate(hashes):
            baldes[(h >> (16 * bloco)) & 0xFFFF].append(i)
        for idxs in baldes.values():
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    i, j = idxs[a], idxs[b]
                    if bin(hashes[i] ^ hashes[j]).count('1') <= limiar:
                        pai[achar(i)] = achar(j)
    return [achar(i) for i in range(len(df))]


def carregar_inventario(cfg):
    """Lista as imagens (arquivo -> classe), remove duplicatas exatas (MD5) e cria os grupos."""
    cache = cfg.dir_saida / 'inventario.csv'
    if not cache.exists() and MODO_RAPIDO and Path('saida_exp2/inventario.csv').exists():
        cache = Path('saida_exp2/inventario.csv')      # rápido não refaz embeddings: usa o inventário oficial
    if cache.exists():
        df = pd.read_csv(cache)
        print(f'Inventário carregado de {cache} ({len(df):,} imagens, {df.grupo.nunique():,} grupos)')
        return df

    part_ref = cfg.dir_saida / 'particao.csv'
    if not part_ref.exists() and Path('particao.csv').exists():
        part_ref = Path('particao.csv')
    if part_ref.exists():
        part = pd.read_csv(part_ref)
        df = part[['arquivo', 'classe']].drop_duplicates('arquivo').sort_values(['classe', 'arquivo']).reset_index(drop=True)
        df['grupo'] = np.arange(len(df))
        df.to_csv(cache, index=False)
        print(f'Inventário alinhado a {part_ref} ({len(df):,} imagens; embeddings pulados)')
        return df

    registros = []
    for pasta in sorted(p for p in DIR_DADOS.iterdir() if p.is_dir()):
        for arq in sorted(pasta.iterdir()):
            if arq.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
                registros.append({'arquivo': f'{pasta.name}/{arq.name}', 'classe': pasta.name})
    df_bruto = pd.DataFrame(registros)
    print(f'Imagens encontradas: {len(df_bruto):,} em {df_bruto.classe.nunique()} classes')

    df_bruto['md5'] = [md5_arquivo(DIR_DADOS / a) for a in tqdm(df_bruto.arquivo, desc='Hashes MD5')]
    classes_por_hash = df_bruto.groupby('md5').classe.nunique()
    ambiguos = set(classes_por_hash[classes_por_hash > 1].index)
    df = (df_bruto[~df_bruto.md5.isin(ambiguos)]
          .drop_duplicates('md5', keep='first').reset_index(drop=True))
    print(f'Duplicatas exatas removidas: {len(df_bruto) - len(df):,} '
          f'(incluindo {df_bruto.md5.isin(ambiguos).sum()} com rótulos conflitantes)')
    print(f'Total após a limpeza: {len(df):,} imagens')

    emb = extrair_embeddings(df, cfg.dir_saida / 'embeddings_8vistas.npy')
    emb = preparar_embeddings(emb, df)
    diagnosticar_limiar(cfg, df, emb)                                 # gera a figura 05
    df['grupo'] = criar_grupos_embedding(df, emb, LIMIAR_EMBEDDING)
    print('Grupos:', df.grupo.nunique(), 'para', len(df), 'imagens')
    df.to_csv(cache, index=False)
    return df


def _medir_qualidade(caminho):
    bgr = cv2.imread(str(caminho))
    if bgr is None:
        return np.nan, np.nan
    bgr = cv2.resize(bgr, (256, 256))                       # escala comparável entre imagens
    nitidez = cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    brilho = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 2].mean()
    return nitidez, brilho


def Image_Verify(cfg, df, perc_borrao=1.0, perc_escuro=1.0, n_mosaico=40, refazer=False):
    """Mede nitidez e brilho, sinaliza os piores percentis e salva CSV + mosaico para revisão visual.
    Reaproveita o CSV salvo (as medidas não mudam) a menos que refazer=True."""
    csv = cfg.dir_tab / 'qualidade_imagens.csv'
    if csv.exists() and not refazer:
        salvo = pd.read_csv(csv)
        if len(salvo) == len(df) and set(salvo.arquivo) == set(df.arquivo):
            print(f'Qualidade carregada de {csv} ({int(salvo.suspeita.sum())} suspeitas)')
            return salvo
    with ThreadPoolExecutor(6) as ex:
        medidas = list(tqdm(ex.map(lambda a: _medir_qualidade(DIR_DADOS / a), df.arquivo),
                            total=len(df), desc='Qualidade'))
    df = df.copy()
    df['nitidez'], df['brilho'] = zip(*medidas)

    lim_borrao = np.nanpercentile(df.nitidez, perc_borrao)
    lim_escuro = np.nanpercentile(df.brilho, perc_escuro)
    df['borrada'] = df.nitidez < lim_borrao
    df['escura'] = df.brilho < lim_escuro
    df['suspeita'] = df.borrada | df.escura | df.nitidez.isna()
    print(f'Limiares: nitidez < {lim_borrao:.1f} | brilho < {lim_escuro:.1f} '
          f'-> {df.suspeita.sum()} imagens suspeitas')
    df.to_csv(cfg.dir_tab / 'qualidade_imagens.csv', index=False)

    pior = df[df.suspeita].sort_values('nitidez').head(n_mosaico)
    if len(pior):
        fig, axes = plt.subplots(5, 8, figsize=(18, 12))
        for ax in axes.flat:
            ax.axis('off')
        for ax, (_, r) in zip(axes.flat, pior.iterrows()):
            ax.imshow(Image.open(DIR_DADOS / r.arquivo))
            ax.set_title(f'{nome_curto(r.classe, 12)}\nnit={r.nitidez:.0f} br={r.brilho:.0f}', fontsize=7)
        salvar_figura(cfg, fig, '00_imagens_suspeitas')
    return df


def _variar_cor(img, rng, mag=0.08):
    """Variação pequena de brilho, contraste, saturação e matiz."""
    img = ImageEnhance.Brightness(img).enhance(1 + rng.uniform(-mag, mag))
    img = ImageEnhance.Contrast(img).enhance(1 + rng.uniform(-mag, mag))
    img = ImageEnhance.Color(img).enhance(1 + rng.uniform(-mag, mag))
    hsv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2HSV)          # matiz do OpenCV vai de 0 a 179
    desloc = int(round(rng.uniform(-mag, mag) * 20))              # no máximo ±2 unidades
    hsv[:, :, 0] = (hsv[:, :, 0].astype(np.int16) + desloc) % 180
    return Image.fromarray(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))


def Cor_Duplicatas(df_treino, n_copias=1, mag=0.08, semente=SEMENTE_PARTICAO):
    """Gera n_copias com cor levemente alterada de cada imagem de TREINO e as acrescenta ao df_treino."""
    rng = random.Random(semente)
    novas = []
    for _, r in tqdm(df_treino.iterrows(), total=len(df_treino), desc='Cópias de cor'):
        origem = DIR_DADOS / r.arquivo
        for k in range(n_copias):
            destino = DIR_AUG / r.classe / f'{Path(r.arquivo).stem}_cor{k}.jpg'
            rel = Path(os.path.relpath(destino, DIR_DADOS))       # ../color_aug/classe/arquivo.jpg
            if not destino.exists():
                destino.parent.mkdir(parents=True, exist_ok=True)
                _variar_cor(Image.open(origem).convert('RGB'), rng, mag).save(destino, quality=95)
            novas.append({**r.to_dict(), 'arquivo': rel.as_posix()})   # herda classe, y e conjunto
    out = pd.concat([df_treino, pd.DataFrame(novas)], ignore_index=True)
    print(f'Treino: {len(df_treino)} -> {len(out)} imagens')
    return out


def remover_fundo(img_pill):
    """[OBSOLETA, mantida só por referência] Fundo preto por saturação+Otsu. Nos testes apagou tecido doente
    (oídio, requeima, sarna). Use preprocessamento.py (U²-Net + troca de fundo)."""
    rgb = np.array(img_pill.convert('RGB'))
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    sat = cv2.GaussianBlur(sat, (5, 5), 0)
    _, mascara = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return img_pill                                      # falhou: devolve a original
    maior = max(contornos, key=cv2.contourArea)
    if cv2.contourArea(maior) < 0.05 * mascara.size:         # região minúscula = segmentação suspeita
        return img_pill
    cheia = np.zeros_like(mascara)
    cv2.drawContours(cheia, [maior], -1, 255, thickness=cv2.FILLED)   # fecha buracos internos

    rgb[cheia == 0] = 0
    return Image.fromarray(rgb)


def visualizar_remocao_fundo(cfg, df, n=12):
    """[OBSOLETA] Original em cima, sem fundo (método antigo) embaixo."""
    amostra = df.groupby('classe').sample(1, random_state=SEMENTE_PARTICAO).sample(n, random_state=1)
    fig, axes = plt.subplots(2, n, figsize=(2 * n, 4.4))
    for j, (_, r) in enumerate(amostra.iterrows()):
        img = Image.open(DIR_DADOS / r.arquivo).convert('RGB')
        axes[0, j].imshow(img)
        axes[0, j].set_title(nome_curto(r.classe, 10), fontsize=6)
        axes[1, j].imshow(remover_fundo(img))
    for ax in axes.flat:
        ax.axis('off')
    salvar_figura(cfg, fig, '04_remocao_fundo')


def extrair_embeddings(df, cache, lote=128):
    """8 vistas por imagem (4 rotações x espelho), features brutas 512-d. Formato (N, 8, 512), float16."""
    if cache.exists():
        return np.load(cache)
    modelo = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    modelo.fc = nn.Identity()
    modelo.eval().to(DEVICE)
    _, tf_aval = criar_transformacoes(224)
    loader = DataLoader(FolhasDataset(df.assign(y=0), tf_aval), batch_size=lote,
                        shuffle=False, num_workers=N_WORKERS)
    saidas = []
    with torch.no_grad():
        for x, _ in tqdm(loader, desc='Embeddings (8 vistas)'):
            x = x.to(DEVICE)
            vistas = []
            for espelho in (False, True):
                xe = torch.flip(x, dims=[3]) if espelho else x
                for k in range(4):
                    vistas.append(modelo(torch.rot90(xe, k, dims=[2, 3])))
            saidas.append(torch.stack(vistas, dim=1).half().cpu())      # (lote, 8, 512)
    emb = torch.cat(saidas).numpy()
    np.save(cache, emb)
    return emb


def preparar_embeddings(emb, df):
    """Subtrai a média de cada classe e normaliza (L2): tira o 'fundo comum' deixado pela ReLU."""
    emb = torch.from_numpy(emb).float()
    for classe, idx in df.groupby('classe').indices.items():
        e = emb[idx]
        e = e - e.mean(dim=(0, 1), keepdim=True)
        emb[idx] = torch.nn.functional.normalize(e, dim=2)
    return emb


def _blocos_similaridade(e, bloco=256):
    """Gera (início, matriz bloco x n): maior similaridade entre a vista original de i e as 8 vistas de j."""
    n = e.shape[0]
    base = e[:, 0, :].to(DEVICE)
    todas = e.reshape(n * 8, -1).to(DEVICE)
    for ini in range(0, n, bloco):
        s = (base[ini:ini + bloco] @ todas.T).view(-1, n, 8).max(dim=2).values
        s[torch.arange(s.shape[0]), torch.arange(ini, ini + s.shape[0])] = -1   # sem auto-par
        yield ini, s


def criar_grupos_embedding(df, emb, limiar):
    """Une imagens da MESMA classe com similaridade >= limiar (componentes conexos)."""
    n = len(df)
    origem, destino = [], []
    for classe, idx in df.groupby('classe').indices.items():
        for ini, s in _blocos_similaridade(emb[idx]):
            a, b = torch.nonzero(s >= limiar, as_tuple=True)
            origem.append(idx[(a + ini).cpu().numpy()])
            destino.append(idx[b.cpu().numpy()])
    o, d = np.concatenate(origem), np.concatenate(destino)
    grafo = coo_matrix((np.ones(len(o), dtype=np.int8), (o, d)), shape=(n, n))
    _, grupos = connected_components(grafo, directed=False)
    tam = pd.Series(grupos).value_counts()
    print(f'Limiar {limiar:.3f}: {len(tam):,} grupos | maior: {tam.iloc[0]} imagens '
          f'({tam.iloc[0] / n:.2%}) | grupos unitários: {(tam == 1).sum():,}')
    return grupos


def diagnosticar_limiar(cfg, df, emb):
    """Figura 05: pares em faixas de PERCENTIL da similaridade (a escala mudou após centralizar)."""
    melhor = np.zeros(len(df), dtype=np.float32)
    par = np.zeros(len(df), dtype=np.int64)
    for classe, idx in df.groupby('classe').indices.items():
        for ini, s in _blocos_similaridade(emb[idx]):
            v, j = s.max(dim=1)
            sl = idx[ini:ini + len(v)]
            melhor[sl] = v.cpu().numpy()
            par[sl] = idx[j.cpu().numpy()]
    cortes = np.percentile(melhor, [0, 25, 50, 75, 90, 100])
    print('Percentis 0/25/50/75/90/100 da similaridade do vizinho mais próximo:', cortes.round(3))
    faixas = list(zip(cortes[:-1], cortes[1:]))

    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(len(faixas), 12, figsize=(24, 2.3 * len(faixas)))
    for r, (lo, hi) in enumerate(faixas):
        cand = np.where((melhor >= lo) & (melhor <= hi))[0]
        escolha = rng.choice(cand, min(6, len(cand)), replace=False)
        for c in range(12):
            axes[r, c].axis('off')
        for k, i in enumerate(escolha):
            axes[r, 2 * k].imshow(Image.open(DIR_DADOS / df.arquivo.iloc[i]))
            axes[r, 2 * k + 1].imshow(Image.open(DIR_DADOS / df.arquivo.iloc[par[i]]))
            axes[r, 2 * k].set_title(f'{lo:.2f}-{hi:.2f}', fontsize=7)
    salvar_figura(cfg, fig, '05_pares_similares')
    return melhor


def varrer_limiares(df, emb, limiares):
    for lim in limiares:
        criar_grupos_embedding(df, emb, lim)


def analise_exploratoria(cfg, df, classes):
    contagem = df.classe.value_counts().rename_axis('classe').reset_index(name='n_imagens')
    contagem['cultura'] = contagem.classe.map(lambda c: CULTURA_PT[separar_classe(c)[0]])
    contagem['rotulo'] = contagem.classe.map(nome_curto)
    contagem.to_csv(cfg.dir_tab / 'contagem_por_classe.csv', index=False)

    fig, ax = plt.subplots(figsize=(10, 11))
    sns.barplot(data=contagem, y='rotulo', x='n_imagens', hue='cultura', dodge=False, ax=ax, palette='tab20')
    ax.set_xlabel('Número de imagens')
    ax.set_ylabel('')
    ax.set_title('PlantVillage (color): imagens por classe')
    ax.legend(title='Cultura', bbox_to_anchor=(1.01, 1), loc='upper left')
    salvar_figura(cfg, fig, '01_contagem_por_classe')
    print(f'Maior classe: {contagem.iloc[0].classe} ({contagem.n_imagens.max()}) | '
          f'menor: {contagem.iloc[-1].classe} ({contagem.n_imagens.min()}) | '
          f'razão: {contagem.n_imagens.max() / contagem.n_imagens.min():.1f}x')

    fig, axes = plt.subplots(5, 8, figsize=(18, 12.5))
    for ax, classe in zip(axes.flat, classes):
        ex = df[df.classe == classe].sample(1, random_state=SEMENTE_PARTICAO).arquivo.iloc[0]
        ax.imshow(Image.open(DIR_DADOS / ex))
        ax.set_title(nome_curto(classe, 20), fontsize=8)
    for ax in axes.flat:
        ax.axis('off')
    fig.suptitle('Um exemplo de cada uma das 38 classes', fontsize=13)
    plt.tight_layout()
    salvar_figura(cfg, fig, '02_mosaico_classes')

    amostra = df.sample(min(500, len(df)), random_state=SEMENTE_PARTICAO)
    print('Dimensões na amostra:', dict(Counter(Image.open(DIR_DADOS / a).size for a in amostra.arquivo)))
    print('Modos de cor na amostra:', dict(Counter(Image.open(DIR_DADOS / a).mode for a in amostra.arquivo)))


# =====================================================================
# 2. Partição estratificada 70/15/15, agrupada por quase-duplicatas
# =====================================================================
def obter_particao(cfg, df, classe_para_idx):
    # Reutiliza a partição oficial (particao.csv) dos Exps. 1, 3 e 4 para comparação pareada (McNemar A2).
    arq = cfg.dir_saida / 'particao.csv'
    if not arq.exists() and Path('particao.csv').exists():
        arq = Path('particao.csv')
    if arq.exists():
        particao = pd.read_csv(arq)
        particao = particao[particao.arquivo.isin(set(df.arquivo))]   # respeita filtros de Image_Verify
        print('Partição existente carregada de', arq)
    else:
        arq = Path('saida') / 'particao_grupos.csv'
        arq.parent.mkdir(exist_ok=True)
        sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEMENTE_PARTICAO)
        folds = [idx for _, idx in sgkf.split(df, df.classe, groups=df.grupo)]
        teste = df.iloc[np.concatenate(folds[0:3])]     # ~15%
        val = df.iloc[np.concatenate(folds[3:6])]       # ~15%
        treino = df.iloc[np.concatenate(folds[6:])]     # ~70%
        particao = pd.concat([treino.assign(conjunto='treino'), val.assign(conjunto='val'),
                              teste.assign(conjunto='teste')])[['arquivo', 'classe', 'conjunto']]
        particao = particao.sort_values(['conjunto', 'classe', 'arquivo']).reset_index(drop=True)
        particao.to_csv(arq, index=False)
        print('Nova partição salva em', arq)

    assert particao.arquivo.is_unique, 'Arquivo repetido entre conjuntos!'
    md5_por_arquivo = dict(zip(df.arquivo, df.md5)) if 'md5' in df else None
    if md5_por_arquivo:
        assert particao.arquivo.map(md5_por_arquivo).is_unique, 'Imagem idêntica em mais de um conjunto!'

    particao['y'] = particao.classe.map(classe_para_idx)
    df_treino = particao[particao.conjunto == 'treino'].reset_index(drop=True)
    df_val = particao[particao.conjunto == 'val'].reset_index(drop=True)
    df_teste = particao[particao.conjunto == 'teste'].reset_index(drop=True)

    if FRACAO_TREINO < 1.0:
        df_treino = (df_treino.groupby('classe', group_keys=False)
                     .sample(frac=FRACAO_TREINO, random_state=SEMENTE_PARTICAO).reset_index(drop=True))
        print(f'Usando subamostra de {FRACAO_TREINO:.0%} do treino (declarar no relatório).')

    if MODO_RAPIDO:  # ~10% de cada conjunto, só para depuração
        def reduzir(d):
            return (d.groupby('classe', group_keys=False)
                    .sample(frac=FRACAO_RAPIDO, random_state=0).reset_index(drop=True))
        df_treino, df_val, df_teste = reduzir(df_treino), reduzir(df_val), reduzir(df_teste)

    resumo = pd.DataFrame({nome: {'imagens': len(d), 'menor classe': d.classe.value_counts().min(),
                                  'maior classe': d.classe.value_counts().max()}
                           for nome, d in [('treino', df_treino), ('validação', df_val), ('teste', df_teste)]}).T
    print(resumo.to_string())
    return df_treino, df_val, df_teste


# =====================================================================
# 3. Transformações, Dataset e DataLoaders
# =====================================================================
def criar_transformacoes(tam):
    normalizar = T.Normalize(MEDIA_IMAGENET, DESVIO_IMAGENET)
    treino = T.Compose([
        T.RandomResizedCrop(tam, scale=(0.75, 1.0), ratio=(0.9, 1.1), antialias=True),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomChoice([T.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
        T.ColorJitter(brightness=0.15, contrast=0.15),
        T.ToTensor(),
        normalizar,
    ])
    avaliacao = T.Compose([T.Resize((tam, tam), antialias=True), T.ToTensor(), normalizar])
    return treino, avaliacao


class FolhasDataset(Dataset):
    """Dataset simples (sem troca de fundo). Usado só em extrair_embeddings (agrupamento).
    Para treino e avaliação use preprocessamento.FolhasDataset, via criar_loader_treino/avaliacao."""
    def __init__(self, dados, transformacao):
        self.caminhos = [str(DIR_DADOS / a) for a in dados.arquivo]
        self.rotulos = dados.y.to_numpy()
        self.transformacao = transformacao

    def __len__(self):
        return len(self.caminhos)

    def __getitem__(self, i):
        imagem = Image.open(self.caminhos[i]).convert('RGB')
        if USAR_REMOCAO_FUNDO:
            imagem = remover_fundo(imagem)
        return self.transformacao(imagem), int(self.rotulos[i])


_POOL_LOADER = ThreadPoolExecutor(max_workers=6)


class ThreadedBatchLoader:
    """Substitui o DataLoader sequencial no Windows usando pool de threads + prefetch,
    evitando deadlock/spawn e reduzindo uso de RAM."""
    def __init__(self, dataset, batch_size, shuffle=False, drop_last=False,
                 pin_memory=True, generator=None, prefetch_batches=4):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.pin_memory = pin_memory and torch.cuda.is_available()
        self.generator = generator
        self.prefetch_batches = prefetch_batches

    def __len__(self):
        n = len(self.dataset)
        return n // self.batch_size if self.drop_last else math.ceil(n / self.batch_size)

    def __iter__(self):
        n = len(self.dataset)
        indices = torch.randperm(n, generator=self.generator).tolist() if self.shuffle else list(range(n))
        if self.drop_last:
            indices = indices[:(n // self.batch_size) * self.batch_size]
        if not indices:
            return

        q = queue.Queue(maxsize=self.prefetch_batches)
        stop = threading.Event()
        win_limit = self.prefetch_batches * self.batch_size

        def produtor():
            try:
                futs = deque()
                it_idx = iter(indices)
                while len(futs) < win_limit:
                    try:
                        futs.append(_POOL_LOADER.submit(self.dataset.__getitem__, next(it_idx)))
                    except StopIteration:
                        break
                while futs and not stop.is_set():
                    batch_items = []
                    for _ in range(self.batch_size):
                        if not futs:
                            break
                        batch_items.append(futs.popleft().result())
                        try:
                            futs.append(_POOL_LOADER.submit(self.dataset.__getitem__, next(it_idx)))
                        except StopIteration:
                            pass
                    xb = torch.stack([it[0] for it in batch_items])
                    yb = torch.tensor([it[1] for it in batch_items], dtype=torch.long)
                    if self.pin_memory:
                        xb = xb.pin_memory()
                        yb = yb.pin_memory()
                    while not stop.is_set():
                        try:
                            q.put((xb, yb), timeout=0.5)
                            break
                        except queue.Full:
                            continue
            except Exception as exc:
                q.put(exc)
            finally:
                q.put(None)

        th = threading.Thread(target=produtor, daemon=True)
        th.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stop.set()


def criar_loader_treino(df_treino, tam, semente, banco=None, p_troca=None, batch_size=TAM_LOTE):
    """Treino com troca de fundo com probabilidade p_troca (padrão: P_TROCA_FUNDO se USAR_TROCA_FUNDO, senão 0).
    `banco` = PP.banco_de_cores(ctrl, df_treino.arquivo)."""
    if p_troca is None:
        p_troca = P_TROCA_FUNDO if USAR_TROCA_FUNDO else 0.0
    tf_treino, _ = criar_transformacoes(tam)
    gerador = torch.Generator()
    gerador.manual_seed(semente)
    ds = PP.FolhasDataset(df_treino, tf_treino, DIR_DADOS, DIR_MASCARAS,
                          p_trocar=p_troca, banco_cores=banco)
    loader = ThreadedBatchLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True,
                                 pin_memory=DEVICE.type == 'cuda', generator=gerador)
    return loader, gerador


def criar_loader_avaliacao(dados, tam, fundo='original'):
    """fundo='original' (métrica principal) ou 'neutro' (diagnóstico; exige máscara de todas as imagens)."""
    _, tf_aval = criar_transformacoes(tam)
    ds = PP.FolhasDataset(dados, tf_aval, DIR_DADOS, DIR_MASCARAS, modo_fundo=fundo)
    return ThreadedBatchLoader(ds, batch_size=TAM_LOTE, shuffle=False, drop_last=False,
                               pin_memory=DEVICE.type == 'cuda')


def desnormalizar(t):
    m = torch.tensor(MEDIA_IMAGENET).view(3, 1, 1)
    s = torch.tensor(DESVIO_IMAGENET).view(3, 1, 1)
    return (t * s + m).clamp(0, 1).permute(1, 2, 0).numpy()


def visualizar_aumento(cfg, df_treino):
    tf_treino, _ = criar_transformacoes(224)
    lin = df_treino[df_treino.classe.str.contains('Late_blight')].iloc[0]
    img = Image.open(DIR_DADOS / lin.arquivo).convert('RGB')
    fig, axes = plt.subplots(1, 8, figsize=(20, 3))
    axes[0].imshow(img)
    axes[0].set_title('original')
    for ax in axes[1:]:
        ax.imshow(desnormalizar(tf_treino(img)))
        ax.set_title('aumentada')
    for ax in axes:
        ax.axis('off')
    fig.suptitle(f'Aumento de dados online: {nome_curto(lin.classe)}')
    salvar_figura(cfg, fig, '03_aumento_de_dados')


# =====================================================================
# 4. Máscaras e troca de fundo (ver preprocessamento.py)
# =====================================================================
def preparar_mascaras(cfg, df_treino, df_teste):
    """Máscaras só de treino+teste. Reaproveita: pasta local > .tar no Drive > gera (~16 min na T4)."""
    csv = DIR_MASCARAS / 'controle_mascaras.csv'
    tar = cfg.dir_saida / 'mascaras.tar'
    if not csv.exists() and tar.exists():
        try:
            subprocess.run(['tar', '-xf', str(tar), '-C', str(DIR_MASCARAS.parent)], check=True)
        except Exception as e:
            print('Aviso ao extrair tar de máscaras:', e)
    precisa = pd.concat([df_treino, df_teste]).drop_duplicates('arquivo')
    feitos = set(pd.read_csv(csv).arquivo) if csv.exists() else set()
    if set(precisa.arquivo) <= feitos:
        return pd.read_csv(csv)
    ctrl = PP.gerar_mascaras(precisa, DIR_DADOS, DIR_MASCARAS)
    try:
        subprocess.run(['tar', '-cf', str(tar), '-C', str(DIR_MASCARAS.parent), DIR_MASCARAS.name], check=True)
    except Exception as e:
        print('Aviso ao compactar tar de máscaras:', e)
    return ctrl


def visualizar_troca_fundo(cfg, df_treino, banco, n=8):
    """Conferência visual: original (cima) e duas trocas de fundo (baixo)."""
    ds = PP.FolhasDataset(df_treino, lambda x: x, DIR_DADOS, DIR_MASCARAS, p_trocar=1.0, banco_cores=banco)
    idx = np.random.RandomState(0).choice(len(ds), n, replace=False)
    fig, axes = plt.subplots(3, n, figsize=(2 * n, 6.4))
    for j, i in enumerate(idx):
        axes[0, j].imshow(Image.open(DIR_DADOS / df_treino.arquivo.iloc[i]).convert('RGB'))
        axes[1, j].imshow(ds[i][0])
        axes[2, j].imshow(ds[i][0])
    for ax in axes.flat:
        ax.axis('off')
    salvar_figura(cfg, fig, '04_troca_de_fundo')


# =====================================================================
# 5. Modelos, treino, avaliação, bootstrap, ROC e tempo
# =====================================================================
def criar_modelo(nome, pretreinado=None):
    """Pesos OFICIAIS da ImageNet-1k; só a camada final é trocada (K saídas, inicialização aleatória).
    Toda a rede é treinada (nenhuma camada congelada)."""
    if pretreinado is None:
        pretreinado = USAR_PESOS_IMAGENET
    if nome == 'resnet18':
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretreinado else None)
        m.fc = nn.Linear(m.fc.in_features, K)
    elif nome == 'vgg16_bn':
        m = models.vgg16_bn(weights=models.VGG16_BN_Weights.IMAGENET1K_V1 if pretreinado else None)
        m.classifier[6] = nn.Linear(m.classifier[6].in_features, K)
    elif nome == 'inception_v3':
        if pretreinado:   # o torchvision liga transform_input=True sozinho para esses pesos
            m = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1)
        else:             # mesma configuração, para o state_dict carregar e o pré-processamento ser igual
            m = models.inception_v3(weights=None, aux_logits=True, init_weights=False, transform_input=True)
        m.fc = nn.Linear(m.fc.in_features, K)
        m.AuxLogits.fc = nn.Linear(m.AuxLogits.fc.in_features, K)
    else:
        raise ValueError(f'Rede desconhecida: {nome}')
    return m.to(DEVICE)


def _perda(ce, saida, y):
    """InceptionV3 em modo treino devolve (logits, aux_logits): perda = principal + 0,4 * auxiliar."""
    if hasattr(saida, 'aux_logits') and saida.aux_logits is not None:
        return ce(saida.logits, y) + PESO_AUX_INCEPTION * ce(saida.aux_logits, y)
    return ce(saida, y)


# ---------- métricas ----------
def _f1_de_cm(cm):
    """F1 macro a partir da matriz de confusão (média sobre as classes que aparecem em y ou em pred,
    igual ao sklearn)."""
    tp = np.diag(cm)
    den = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return float((2 * tp[den > 0] / den[den > 0]).mean())


def f1_macro_rapido(y, pred):
    cm = np.bincount(y * K + pred, minlength=K * K).reshape(K, K).astype(np.float64)
    return _f1_de_cm(cm)


def _softmax(logits):
    z = logits.astype(np.float64)
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def calcular_metricas(y, prob):
    pred = prob.argmax(1)
    return {'acuracia': float(accuracy_score(y, pred)),
            'precisao_macro': float(precision_score(y, pred, average='macro', zero_division=0)),
            'sensibilidade_macro': float(recall_score(y, pred, average='macro', zero_division=0)),
            'f1_macro': float(f1_score(y, pred, average='macro', zero_division=0)),
            'auc_macro': float(roc_auc_score(y, prob, multi_class='ovr', average='macro',
                                             labels=list(range(K))))}


def bootstrap_f1(y, pred, grupos, n_boot=None, semente=0):
    """IC 95% da F1 macro por bootstrap de GRUPOS (fotos da mesma folha não são independentes)."""
    n_boot = n_boot or N_BOOTSTRAP
    rng = np.random.default_rng(semente)
    _, gid = np.unique(np.asarray(grupos), return_inverse=True)
    g = gid.max() + 1
    base = y * K + pred
    fs = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, g, g), minlength=g)[gid]          # quantas vezes cada grupo entra
        cm = np.bincount(base, weights=w, minlength=K * K).reshape(K, K)
        fs[b] = _f1_de_cm(cm)
    return [float(v) for v in np.percentile(fs, [2.5, 97.5])]


@torch.no_grad()
def prever(modelo, loader):
    """Devolve (logits float32, rótulos). Avaliação sempre com o modelo em eval()."""
    modelo.eval()
    logits, ys = [], []
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USAR_AMP):
            out = modelo(x)
        logits.append(out.float().cpu())
        ys.append(y)
    return torch.cat(logits).numpy(), torch.cat(ys).numpy()


# ---------- treino ----------
def _salvar_atomico(obj, caminho):
    tmp = Path(str(caminho) + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, caminho)


def treinar(cfg, prefixo, nome_rede, semente, df_treino, df_val, banco, p_troca, lr=None):
    """Ajuste fino da rede inteira. SGD+Nesterov, aquecimento linear e decaimento cosseno por iteração,
    AMP, clip de gradiente, parada antecipada pela F1 macro de VALIDAÇÃO (fundo original).
    Retomável: 'ultimo.pt' guarda tudo; 'melhor.pt' guarda os pesos da melhor época."""
    lr = LR if lr is None else lr
    tam = TAMANHO_ENTRADA[nome_rede]
    ck_ult, ck_melhor = cfg.dir_ckpt / f'{prefixo}_ultimo.pt', cfg.dir_ckpt / f'{prefixo}_melhor.pt'

    definir_sementes(semente)
    modelo = criar_modelo(nome_rede)
    opt = torch.optim.SGD(modelo.parameters(), lr=lr, momentum=MOMENTO, nesterov=True,
                          weight_decay=DECAIMENTO_PESOS)
    accum_steps = 2 if nome_rede == 'vgg16_bn' else 1
    micro_batch = TAM_LOTE // accum_steps
    loader, gerador = criar_loader_treino(df_treino, tam, semente, banco, p_troca, batch_size=micro_batch)
    loader_val = criar_loader_avaliacao(df_val, tam)

    passos = math.ceil(len(loader) / accum_steps)
    total, aquec = MAX_EPOCAS * passos, max(1, EPOCAS_AQUECIMENTO * passos)

    def fator(it):
        if it < aquec:
            return (it + 1) / aquec
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (it - aquec) / max(1, total - aquec))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, fator)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=USAR_AMP)
    estado = dict(epoca=0, melhor_f1=-1.0, melhor_epoca=0, sem_melhora=0, historico=[],
                  concluido=False, tempo_treino_s=0.0)
    if ck_ult.exists():
        ck = torch.load(ck_ult, map_location=DEVICE, weights_only=False)
        modelo.load_state_dict(ck['modelo'])
        opt.load_state_dict(ck['otimizador'])
        sched.load_state_dict(ck['agendador'])
        scaler.load_state_dict(ck['scaler'])
        estado = ck['estado']
        print(f'Retomando {prefixo} na época {estado["epoca"]} (concluído: {estado["concluido"]})')

    ce = nn.CrossEntropyLoss()
    total_lotes = len(loader)
    while not estado['concluido'] and estado['epoca'] < MAX_EPOCAS:
        ep = estado['epoca']
        gerador.manual_seed(semente * 1000 + ep)       # embaralhamento e aumento determinísticos por época
        modelo.train()
        opt.zero_grad(set_to_none=True)
        t0, soma, n = time.time(), 0.0, 0
        for passo_idx, (x, y) in enumerate(tqdm(loader, desc=f'{prefixo} ép.{ep + 1}/{MAX_EPOCAS}', leave=False), 1):
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USAR_AMP):
                loss = _perda(ce, modelo(x), y)
            scaler.scale(loss / accum_steps).backward()
            if passo_idx % accum_steps == 0 or passo_idx == total_lotes:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(modelo.parameters(), CLIP_GRAD)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            soma += loss.item() * len(y)
            n += len(y)

        logits, yv = prever(modelo, loader_val)
        pred = logits.argmax(1)
        f1 = f1_macro_rapido(yv, pred)
        perda_val = float(nn.functional.cross_entropy(torch.from_numpy(logits), torch.from_numpy(yv)))
        dt = time.time() - t0
        estado['tempo_treino_s'] += dt
        estado['historico'].append(dict(epoca=ep + 1, perda_treino=soma / max(n, 1), perda_val=perda_val,
                                        acuracia_val=float((pred == yv).mean()), f1_val=f1,
                                        lr=float(opt.param_groups[0]['lr']), segundos=dt))
        if f1 > estado['melhor_f1']:
            estado.update(melhor_f1=f1, melhor_epoca=ep + 1, sem_melhora=0)
            _salvar_atomico(modelo.state_dict(), ck_melhor)
        else:
            estado['sem_melhora'] += 1
        estado['epoca'] = ep + 1
        if estado['sem_melhora'] >= PACIENCIA or estado['epoca'] >= MAX_EPOCAS:
            estado['concluido'] = True
        print(f'{prefixo} ép.{ep + 1:2d} | perda {soma / max(n, 1):.4f} | val F1 {f1:.4f} '
              f'acc {(pred == yv).mean():.4f} | {dt:.0f}s' + (' *' if estado['melhor_epoca'] == ep + 1 else ''))
        _salvar_atomico(dict(modelo=modelo.state_dict(), otimizador=opt.state_dict(),
                             agendador=sched.state_dict(), scaler=scaler.state_dict(), estado=estado), ck_ult)

    pd.DataFrame(estado['historico']).to_csv(cfg.dir_hist / f'{prefixo}.csv', index=False)
    return estado, ck_melhor, ck_ult


# ---------- avaliação ----------
def medir_tempo(modelo, tam):
    """Tempo de predição por 1.000 imagens, lote 1, só a passada direta (sem leitura de disco), fp32."""
    modelo.eval()
    x = torch.randn(1, 3, tam, tam)
    res = {}
    if DEVICE.type == 'cuda':
        xg = x.to(DEVICE)
        with torch.no_grad():
            for _ in range(10):
                modelo(xg)
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(N_IMGS_TEMPO_GPU):
                modelo(xg)
            torch.cuda.synchronize()
        res['segundos_por_1000_gpu'] = (time.time() - t) * 1000 / N_IMGS_TEMPO_GPU
    if MEDIR_CPU:
        m = copy.deepcopy(modelo).float().cpu().eval()
        with torch.no_grad():
            for _ in range(3):
                m(x)
            t = time.time()
            for _ in range(N_IMGS_TEMPO_CPU):
                m(x)
        res['segundos_por_1000_cpu'] = (time.time() - t) * 1000 / N_IMGS_TEMPO_CPU   # extrapolado
    return res


def figura_roc(cfg, y, prob, titulo, nome):
    """Curvas ROC por classe (finas) e média macro (grossa)."""
    Y = label_binarize(y, classes=list(range(K)))
    curvas = [roc_curve(Y[:, k], prob[:, k])[:2] for k in range(K)]
    fpr = np.unique(np.concatenate([c[0] for c in curvas]))
    tpr_macro = np.mean([np.interp(fpr, c[0], c[1]) for c in curvas], axis=0)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for f, t in curvas:
        ax.plot(f, t, color='lightgray', lw=0.7)
    ax.plot(fpr, tpr_macro, color='#d62728', lw=2.5, label=f'média macro (AUC = {auc(fpr, tpr_macro):.4f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=0.8)
    ax.set_xlabel('Taxa de falsos positivos')
    ax.set_ylabel('Taxa de verdadeiros positivos')
    ax.set_title(titulo, fontsize=10)
    ax.legend(loc='lower right')
    salvar_figura(cfg, fig, nome)


def avaliar(cfg, prefixo, nome_rede, ck_melhor, df_val, df_teste, grupos, classes, estado, semente):
    """Carrega a MELHOR época (escolhida pela validação) e avalia: validação (fundo original) e, se liberado,
    teste (original) e teste com fundo neutro (diagnóstico de dependência do fundo)."""
    tam = TAMANHO_ENTRADA[nome_rede]
    modelo = criar_modelo(nome_rede, pretreinado=False)       # só a arquitetura; os pesos vêm do checkpoint
    modelo.load_state_dict(torch.load(ck_melhor, map_location=DEVICE))

    conjuntos = [('val', df_val, 'original')]
    if LIBERAR_TESTE:
        conjuntos.append(('teste', df_teste, 'original'))
        if AVALIAR_FUNDO_NEUTRO:
            conjuntos.append(('teste_neutro', df_teste, 'neutro'))

    metricas = {}
    for conj, dados, fundo in conjuntos:
        logits, y = prever(modelo, criar_loader_avaliacao(dados, tam, fundo))
        prob = _softmax(logits)
        pred = prob.argmax(1)
        m = calcular_metricas(y, prob)
        m['f1_ic95'] = bootstrap_f1(y, pred, dados.arquivo.map(grupos).to_numpy(), semente=semente)
        metricas[conj] = m
        np.savez_compressed(cfg.dir_pred / f'{prefixo}_{conj}.npz', y=y, logits=logits.astype(np.float16),
                            arquivo=dados.arquivo.to_numpy())
        pd.DataFrame(classification_report(y, pred, labels=list(range(K)), target_names=classes,
                                           output_dict=True, zero_division=0)).T.to_csv(
            cfg.dir_tab / f'{prefixo}_{conj}_por_classe.csv')
        figura_roc(cfg, y, prob, f'{prefixo} | {conj}', f'roc_{prefixo}_{conj}')
        print(f'  {conj:13s} acc {m["acuracia"]:.4f} | F1 {m["f1_macro"]:.4f} '
              f'[{m["f1_ic95"][0]:.4f}, {m["f1_ic95"][1]:.4f}] | AUC {m["auc_macro"]:.4f}')

    return metricas, medir_tempo(modelo, tam)


def rodar_um(cfg, exp, variante, p_troca, nome_rede, semente, df, df_treino, df_val, df_teste, classes, banco):
    """Treina e avalia uma configuração (rede x semente x variante). Pula o que já foi concluído."""
    prefixo = f'{exp}_{variante}_{nome_rede}_s{semente}'
    saida = cfg.dir_tab / f'resultado_{prefixo}.json'
    if saida.exists():
        print(f'[pulado] {prefixo} (resultado já existe)')
        return json.load(open(saida))
    print(f'\n=== {prefixo} | p_troca={p_troca} ===')
    estado, ck_melhor, ck_ult = treinar(cfg, prefixo, nome_rede, semente, df_treino, df_val, banco, p_troca)
    grupos = dict(zip(df.arquivo, df.grupo))
    metricas, tempo = avaliar(cfg, prefixo, nome_rede, ck_melhor, df_val, df_teste, grupos, classes, estado, semente)
    res = dict(exp=exp, variante=variante, p_troca=p_troca, rede=nome_rede, semente=semente,
               epocas_treinadas=estado['epoca'], melhor_epoca=estado['melhor_epoca'],
               melhor_f1_val=estado['melhor_f1'], tempo_treino_min=estado['tempo_treino_s'] / 60,
               lr=LR, metricas=metricas, tempo_predicao=tempo)
    json.dump(res, open(saida, 'w'), indent=2)
    if ck_ult.exists():
        ck_ult.unlink()        # libera espaço (VGG-16 ocupa ~1,6 GB); o 'melhor.pt' fica
    return res


def resumir_resultados(cfg):
    """Junta os JSON em tabelas (por execução e média/desvio entre sementes)."""
    linhas = []
    for p in sorted(cfg.dir_tab.glob('resultado_*.json')):
        r = json.load(open(p))
        for conj, m in r['metricas'].items():
            linhas.append(dict(variante=r['variante'], rede=r['rede'], semente=r['semente'], conjunto=conj,
                               **{k: m[k] for k in METRICAS}, f1_ic95_inf=m['f1_ic95'][0],
                               f1_ic95_sup=m['f1_ic95'][1], epocas=r['epocas_treinadas'],
                               melhor_epoca=r['melhor_epoca'], tempo_treino_min=r['tempo_treino_min']))
    if not linhas:
        print('Nenhum resultado ainda.')
        return None
    tab = pd.DataFrame(linhas)
    tab.to_csv(cfg.dir_tab / 'resultados_por_execucao.csv', index=False)
    resumo = tab.groupby(['rede', 'variante', 'conjunto'])[METRICAS].agg(['mean', 'std'])
    resumo.to_csv(cfg.dir_tab / 'resultados_resumo.csv')
    print('\nF1 macro (média entre sementes):')
    print(tab.pivot_table(index=['rede', 'variante'], columns='conjunto', values='f1_macro').round(4).to_string())
    return tab


def executar_experimentos(cfg, df, df_treino, df_val, df_teste, classes, banco, exp='exp2'):
    """rede -> semente -> variante: as duas variantes de uma mesma semente ficam em sequência (comparação pareada)."""
    for nome_rede, sementes in EXPERIMENTOS[exp].items():
        for semente in sementes:
            for variante, p_troca in VARIANTES_FUNDO.items():
                rodar_um(cfg, exp, variante, p_troca, nome_rede, semente, df, df_treino, df_val, df_teste,
                         classes, banco)
    return resumir_resultados(cfg)


# =====================================================================
# Execução
# =====================================================================
def main(executar=False):
    """executar=False prepara só os dados (rápido); executar=True também treina e avalia tudo."""
    cfg = configurar()
    definir_sementes(SEMENTE_PRINCIPAL)
    baixar_base()

    df = carregar_inventario(cfg)
    df = Image_Verify(cfg, df)   # olhe saida_exp2/figuras/00_imagens_suspeitas.png antes de ligar REMOVER_SUSPEITAS
    if REMOVER_SUSPEITAS:
        df = df[~df.suspeita].reset_index(drop=True)

    classes = sorted(df.classe.unique())
    assert len(classes) == K, f'Esperava {K} classes, encontrei {len(classes)}'
    classe_para_idx = {c: i for i, c in enumerate(classes)}

    analise_exploratoria(cfg, df, classes)

    df_treino, df_val, df_teste = obter_particao(cfg, df, classe_para_idx)
    visualizar_aumento(cfg, df_treino)

    ctrl, banco = None, None
    if USAR_TROCA_FUNDO or AVALIAR_FUNDO_NEUTRO:
        ctrl = preparar_mascaras(cfg, df_treino, df_teste)
        banco = PP.banco_de_cores(ctrl, df_treino.arquivo)   # só cores do treino
        visualizar_troca_fundo(cfg, df_treino, banco)

    if USAR_COPIAS_COR:
        df_treino = Cor_Duplicatas(df_treino, n_copias=1)

    resultados = None
    if executar:
        resultados = executar_experimentos(cfg, df, df_treino, df_val, df_teste, classes, banco)
    return cfg, df_treino, df_val, df_teste, classes, banco, resultados


if __name__ == '__main__':
    main(executar=True)
