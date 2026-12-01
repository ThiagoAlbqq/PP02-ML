# -*- coding: utf-8 -*-
"""Experimento4.py - PP02 (RUS0310 / Aprendizado de Máquina)

Experimento 4: pré-treino da FolhaNet na Tiny ImageNet (200 classes) seguido de
ajuste fino na PlantVillage (38 classes) para comparar com o Exp. 3 (do zero) e
com o Exp. 2 (transferência de ImageNet-1k).
"""

import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import time
import urllib.request
import zipfile
import warnings
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # salva figuras diretamente em arquivo
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LogNorm
from PIL import Image
from tqdm.auto import tqdm

# PyTorch
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# torchvision
import torchvision
from torchvision import transforms as T

# scikit-learn & statsmodels
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             precision_recall_fscore_support, confusion_matrix,
                             multilabel_confusion_matrix, classification_report,
                             roc_curve, auc)
from sklearn.preprocessing import label_binarize

try:
    from statsmodels.stats.contingency_tables import mcnemar
except ImportError:
    mcnemar = None

# Configurações visuais
sns.set_theme(style='whitegrid', context='notebook')
plt.rcParams['figure.dpi'] = 120
warnings.filterwarnings('ignore', category=UserWarning)

# 0. Configuração geral do Experimento 4

# Modo rápido para testes e depuração de pipeline (~2 épocas, 10% dos dados)
MODO_RAPIDO = os.environ.get('EXP4_RAPIDO') == '1'

# Pelo protocolo (Seção 5), o TESTE é usado UMA única vez com os modelos congelados.
LIBERAR_TESTE = True

# --- Protocolo Experimental PlantVillage (Controlado com Exp. 1, 2 e 3) ---
K_PLANTVILLAGE      = 38
SEMENTE_PARTICAO    = 42
FRACAO_TREINO       = 0.5     # 50% estratificado (permitido pelo enunciado)
TAM_LOTE_PV         = 64
MAX_EPOCAS_PV       = 30
PACIENCIA_PV        = 6       # parada antecipada na F1 macro de validação
EPOCAS_AQUEC_PV     = 2
LR_FINETUNING       = 0.001   # taxa de aprendizado menor para ajuste fino (justificada no relatório)
MOMENTO             = 0.9     # SGD com momento de Nesterov
DECAIMENTO_PESOS    = 5e-4
CLIP_GRAD           = 5.0
SEMENTES_EXP4       = [42, 43, 44]  # 3 sementes obrigatórias para a topologia própria
SEMENTE_PRINCIPAL   = 42
TAMANHO_ENTRADA_PV  = 224

# --- Parâmetros de Pré-treinamento na Tiny ImageNet ---
K_TINY              = 200     # 200 classes gerais
TAMANHO_TINY        = 64      # 64x64 nativo da Tiny ImageNet
TAM_LOTE_TINY       = 128
MAX_EPOCAS_TINY     = 25      # orçamento suficiente para aprender características visuais ricas
PACIENCIA_TINY      = 5
LR_PRETREINO        = 0.01    # treino do zero na base de origem
URL_TINY_IMAGENET   = 'http://cs231n.stanford.edu/tiny-imagenet-200.zip'

# Normalização padrão da ImageNet (obrigatória em todos os experimentos)
MEDIA_IMAGENET  = [0.485, 0.456, 0.406]
DESVIO_IMAGENET = [0.229, 0.224, 0.225]

# Avaliação
N_BOOTSTRAP      = 1000
N_IMGS_TEMPO_GPU = 1000
MEDIR_CPU        = True
N_IMGS_TEMPO_CPU = 50

# Ajustes automáticos se MODO_RAPIDO estiver ativo
if MODO_RAPIDO:
    print('>>> ATENÇÃO: Executando em MODO RÁPIDO para depuração!')
    MAX_EPOCAS_TINY, PACIENCIA_TINY = 2, 2
    MAX_EPOCAS_PV, PACIENCIA_PV = 2, 2
    EPOCAS_AQUEC_PV = 1
    SEMENTES_EXP4 = [SEMENTE_PRINCIPAL]
    N_BOOTSTRAP = 100
    N_IMGS_TEMPO_GPU, N_IMGS_TEMPO_CPU = 100, 10

# Hardware & Dispositivo
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USAR_AMP = DEVICE.type == 'cuda'
N_WORKERS = 0 if os.name == 'nt' else min(4, os.cpu_count() or 2)
torch.backends.cudnn.benchmark = True

print(f'Dispositivo: {DEVICE} | AMP: {USAR_AMP} | Workers: {N_WORKERS} | Modo Rápido: {MODO_RAPIDO}')

# 1. Diretórios e persistência (Colab / local)
def configurar_diretorios():
    base = Path('/content/drive/MyDrive/PP02')
    # Verifica se está no Google Colab
    if Path('/content').exists():
        try:
            from google.colab import drive
            if not Path('/content/drive/MyDrive').exists():
                drive.mount('/content/drive')
            dir_raiz = base
        except Exception:
            dir_raiz = Path('/content/PP02')
    else:
        # Ambiente local
        dir_raiz = Path('.')

    if MODO_RAPIDO:
        dir_raiz = dir_raiz / 'saida_exp4_rapido'
    else:
        dir_raiz = dir_raiz / 'saida_exp4'

    dirs = {
        'raiz': dir_raiz,
        'ckpt': dir_raiz / 'checkpoints',
        'hist': dir_raiz / 'historicos',
        'fig': dir_raiz / 'figuras',
        'tab': dir_raiz / 'tabelas',
        'pred': dir_raiz / 'predicoes',
        'pretreino': dir_raiz / 'pretreino_tiny',
        'dados': Path('/content/dados') if Path('/content').exists() else Path('dados')
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs

DIRS = configurar_diretorios()

def salvar_figura(fig, nome):
    caminho = DIRS['fig'] / f'{nome}.png'
    fig.savefig(caminho, dpi=150, bbox_inches='tight')
    plt.close(fig)

def salvar_atomico(objeto, caminho):
    caminho = Path(caminho)
    tmp = caminho.with_suffix('.tmp')
    torch.save(objeto, tmp)
    os.replace(tmp, caminho)

def definir_sementes(semente):
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    torch.cuda.manual_seed_all(semente)

def semear_worker(worker_id):
    s = torch.initial_seed() % (2**32)
    np.random.seed(s)
    random.seed(s)

# 2. Arquitetura própria: FolhaNet
# A mesma rede projetada para o Experimento 3 (< 5M parâmetros, termina em
# AdaptiveAvgPool2d(1) para aceitar qualquer resolução de entrada).
class ConvBNReLU(nn.Sequential):
    def __init__(self, c_in, c_out, k=3, passo=1, grupos=1, ativacao=True):
        camadas = [
            nn.Conv2d(c_in, c_out, k, passo, padding=k // 2, groups=grupos, bias=False),
            nn.BatchNorm2d(c_out)
        ]
        if ativacao:
            camadas.append(nn.ReLU(inplace=True))
        super().__init__(*camadas)

class BlocoResidualSeparavel(nn.Module):
    def __init__(self, c_in, c_out, k, passo):
        super().__init__()
        self.ramo = nn.Sequential(
            ConvBNReLU(c_in, c_in, k, passo, grupos=c_in),
            ConvBNReLU(c_in, c_out, 1),
            ConvBNReLU(c_out, c_out, k, 1, grupos=c_out),
            ConvBNReLU(c_out, c_out, 1, ativacao=False)
        )
        if passo != 1 or c_in != c_out:
            self.atalho = nn.Sequential(
                nn.AvgPool2d(passo, ceil_mode=True) if passo > 1 else nn.Identity(),
                nn.Conv2d(c_in, c_out, 1, bias=False),
                nn.BatchNorm2d(c_out)
            )
        else:
            self.atalho = nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.ramo(x) + self.atalho(x))

class FolhaNet(nn.Module):
    """
    CNN leve (< 1.8 M parâmetros) para diagnóstico foliar em dispositivos móveis.
    Termina em pooling global médio (AdaptiveAvgPool2d), permitindo aceitar
    imagens 64x64 (Tiny ImageNet) e 224x224 (PlantVillage) sem alterar o tronco.
    """
    ESTAGIOS = [(64, 2, 3), (128, 3, 3), (256, 4, 5), (512, 2, 5)]

    def __init__(self, n_classes=K_PLANTVILLAGE, canais_tronco=32, p_dropout=0.2):
        super().__init__()
        self.n_classes = n_classes
        # Tronco convolucional inicial
        self.tronco = nn.Sequential(
            ConvBNReLU(3, canais_tronco, 3, passo=2),
            ConvBNReLU(canais_tronco, canais_tronco, 3)
        )
        # 4 estágios residuais separáveis
        estagios, c_in = [], canais_tronco
        for c_out, n_blocos, k in self.ESTAGIOS:
            blocos = [
                BlocoResidualSeparavel(c_in if i == 0 else c_out, c_out, k, 2 if i == 0 else 1)
                for i in range(n_blocos)
            ]
            estagios.append(nn.Sequential(*blocos))
            c_in = c_out
        self.estagios = nn.Sequential(*estagios)
        
        # Cabeça de classificação: Pooling Global Médio -> Dropout -> Linear
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p_dropout)
        self.classificador = nn.Linear(c_in, n_classes)
        self._inicializar_pesos()

    def _inicializar_pesos(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)
        # Inicializa a última BN residual com gama = 0 (bloco começa como identidade)
        for m in self.modules():
            if isinstance(m, BlocoResidualSeparavel):
                nn.init.zeros_(m.ramo[-1][1].weight)

    def forward(self, x):
        x = self.tronco(x)
        x = self.estagios(x)
        x = self.pool(x).flatten(1)
        return self.classificador(self.dropout(x))

def contar_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)

# 3. Tiny ImageNet (pré-treino)
class TinyImageNetDataset(Dataset):
    """Carregador robusto para a Tiny ImageNet (train ou val)."""
    def __init__(self, raiz_tiny, split='train', transform=None, fracao=1.0):
        self.raiz = Path(raiz_tiny)
        self.split = split
        self.transform = transform
        
        # Lê wnids.txt para mapear as 200 classes para 0..199
        wnids_path = self.raiz / 'wnids.txt'
        if not wnids_path.exists():
            raise FileNotFoundError(f'Não encontrou wnids.txt em {self.raiz}')
        with open(wnids_path, 'r') as f:
            self.classes = [line.strip() for line in f if line.strip()]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        
        self.amostras = [] # lista de (caminho_imagem, rotulo_idx)
        if split == 'train':
            for c in self.classes:
                dir_c = self.raiz / 'train' / c / 'images'
                if dir_c.exists():
                    for img_p in dir_c.glob('*.JPEG'):
                        self.amostras.append((img_p, self.class_to_idx[c]))
        else: # val
            val_ann = self.raiz / 'val' / 'val_annotations.txt'
            val_img_dir = self.raiz / 'val' / 'images'
            with open(val_ann, 'r') as f:
                for line in f:
                    partes = line.strip().split('\t')
                    if len(partes) >= 2:
                        arq, c = partes[0], partes[1]
                        if c in self.class_to_idx:
                            self.amostras.append((val_img_dir / arq, self.class_to_idx[c]))

        if fracao < 1.0:
            random.seed(SEMENTE_PARTICAO)
            n_sel = max(10, int(len(self.amostras) * fracao))
            self.amostras = random.sample(self.amostras, n_sel)

    def __len__(self):
        return len(self.amostras)

    def __getitem__(self, i):
        caminho, rotulo = self.amostras[i]
        img = Image.open(caminho).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, rotulo

def baixar_tiny_imagenet(dir_destino):
    dir_destino = Path(dir_destino)
    dir_tiny = dir_destino / 'tiny-imagenet-200'
    if (dir_tiny / 'wnids.txt').exists() and (dir_tiny / 'train').exists():
        print(f'[OK] Tiny ImageNet já disponível em: {dir_tiny}')
        return dir_tiny

    dir_destino.mkdir(parents=True, exist_ok=True)
    zip_path = dir_destino / 'tiny-imagenet-200.zip'
    if not zip_path.exists():
        print(f'Baixando Tiny ImageNet de {URL_TINY_IMAGENET} (~237 MB)...')
        urllib.request.urlretrieve(URL_TINY_IMAGENET, zip_path)
        print('[OK] Download concluído.')

    print(f'Extraindo {zip_path.name}...')
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(dir_destino)
    print(f'[OK] Tiny ImageNet extraída em: {dir_tiny}')
    return dir_tiny

def executar_pretreinamento():
    """
    Executa o pré-treinamento da FolhaNet na Tiny ImageNet.
    Salva o melhor modelo, histórico de épocas e relatório com tempo de GPU.
    """
    arq_ckpt_melhor = DIRS['pretreino'] / 'folhanet_tiny_melhor.pt'
    arq_resumo = DIRS['pretreino'] / 'pretreino_resumo.json'
    arq_hist = DIRS['pretreino'] / 'pretreino_historico.csv'

    if arq_resumo.exists() and arq_ckpt_melhor.exists():
        print('[OK] Pré-treinamento da FolhaNet na Tiny ImageNet já concluído.')
        resumo = json.loads(arq_resumo.read_text())
        print(f'  Épocas: {resumo["epocas_treinadas"]} | Melhor Acc Val: {resumo["melhor_acc_val"]:.4f} '
              f'| Tempo de GPU: {resumo["tempo_total_min"]:.1f} min')
        return arq_ckpt_melhor, resumo

    print('\n--- Fase 1: Pré-treinamento da FolhaNet (Tiny ImageNet) ---')

    dir_tiny = baixar_tiny_imagenet(DIRS['dados'])
    definir_sementes(SEMENTE_PRINCIPAL)

    # Transformações para 64x64
    tf_treino = T.Compose([
        T.RandomResizedCrop(TAMANHO_TINY, scale=(0.8, 1.0), antialias=True),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.1, contrast=0.1),
        T.ToTensor(),
        T.Normalize(MEDIA_IMAGENET, DESVIO_IMAGENET)
    ])
    tf_val = T.Compose([
        T.Resize((TAMANHO_TINY, TAMANHO_TINY), antialias=True),
        T.ToTensor(),
        T.Normalize(MEDIA_IMAGENET, DESVIO_IMAGENET)
    ])

    fracao = 0.10 if MODO_RAPIDO else 1.0
    ds_treino = TinyImageNetDataset(dir_tiny, split='train', transform=tf_treino, fracao=fracao)
    ds_val = TinyImageNetDataset(dir_tiny, split='val', transform=tf_val, fracao=fracao)

    loader_treino = DataLoader(ds_treino, batch_size=TAM_LOTE_TINY, shuffle=True,
                               num_workers=N_WORKERS, pin_memory=True, drop_last=True,
                               worker_init_fn=semear_worker)
    loader_val = DataLoader(ds_val, batch_size=TAM_LOTE_TINY * 2, shuffle=False,
                            num_workers=N_WORKERS, pin_memory=True)

    print(f'Tiny ImageNet: {len(ds_treino):,} treino | {len(ds_val):,} validação | 200 classes')

    # Inicializa FolhaNet com 200 classes de saída
    modelo = FolhaNet(n_classes=K_TINY).to(DEVICE, memory_format=torch.channels_last)
    criterio = nn.CrossEntropyLoss()
    otimizador = torch.optim.SGD(modelo.parameters(), lr=LR_PRETREINO, momentum=MOMENTO,
                                 nesterov=True, weight_decay=DECAIMENTO_PESOS)
    
    passos_totais = MAX_EPOCAS_TINY * len(loader_treino)
    passos_aquec = max(1, 2 * len(loader_treino))
    def fator_lr(p):
        if p < passos_aquec:
            return (p + 1) / passos_aquec
        prog = (p - passos_aquec) / max(1, passos_totais - passos_aquec)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    escalonador = torch.optim.lr_scheduler.LambdaLR(otimizador, fator_lr)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=USAR_AMP)

    melhor_acc_val = -1.0
    melhor_epoca = 0
    sem_melhora = 0
    historico = []
    t_inicio_total = time.time()

    for epoca in range(1, MAX_EPOCAS_TINY + 1):
        modelo.train()
        soma_perda_tr, acertos_tr, n_tr = 0.0, 0, 0
        t0 = time.time()

        for x, y in tqdm(loader_treino, desc=f'Tiny Epoch {epoca}/{MAX_EPOCAS_TINY} [tr]', leave=False):
            x = x.to(DEVICE, non_blocking=True, memory_format=torch.channels_last)
            y = y.to(DEVICE, non_blocking=True)
            otimizador.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USAR_AMP):
                out = modelo(x)
                perda = criterio(out, y)
            scaler.scale(perda).backward()
            scaler.unscale_(otimizador)
            nn.utils.clip_grad_norm_(modelo.parameters(), CLIP_GRAD)
            scaler.step(otimizador)
            scaler.update()
            escalonador.step()

            soma_perda_tr += perda.item() * y.size(0)
            acertos_tr += (out.argmax(1) == y).sum().item()
            n_tr += y.size(0)

        t_tr = time.time() - t0
        perda_tr = soma_perda_tr / n_tr
        acc_tr = acertos_tr / n_tr

        # Validação na Tiny ImageNet
        modelo.eval()
        soma_perda_val, acertos_val, n_val = 0.0, 0, 0
        t0_val = time.time()
        with torch.no_grad():
            for x, y in loader_val:
                x = x.to(DEVICE, non_blocking=True, memory_format=torch.channels_last)
                y = y.to(DEVICE, non_blocking=True)
                with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USAR_AMP):
                    out = modelo(x)
                    perda = criterio(out, y)
                soma_perda_val += perda.item() * y.size(0)
                acertos_val += (out.argmax(1) == y).sum().item()
                n_val += y.size(0)
        t_val = time.time() - t0_val
        perda_val = soma_perda_val / n_val
        acc_val = acertos_val / n_val

        historico.append({
            'epoca': epoca, 'lr': otimizador.param_groups[0]['lr'],
            'perda_treino': perda_tr, 'acc_treino': acc_tr,
            'perda_val': perda_val, 'acc_val': acc_val,
            'tempo_treino_s': t_tr, 'tempo_val_s': t_val
        })

        melhorou = acc_val > melhor_acc_val
        if melhorou:
            melhor_acc_val = acc_val
            melhor_epoca = epoca
            sem_melhora = 0
            salvar_atomico(modelo.state_dict(), arq_ckpt_melhor)
        else:
            sem_melhora += 1

        print(f'Tiny Ep {epoca:2d}/{MAX_EPOCAS_TINY} | tr loss {perda_tr:.4f} acc {acc_tr:.4f} | '
              f'val loss {perda_val:.4f} acc {acc_val:.4f}{" *" if melhorou else ""} | {t_tr:.0f}s+{t_val:.0f}s')

        if sem_melhora >= PACIENCIA_TINY:
            print(f'Parada antecipada no pré-treino ({PACIENCIA_TINY} épocas sem melhora).')
            break

    df_hist = pd.DataFrame(historico)
    df_hist.to_csv(arq_hist, index=False)

    tempo_total_min = (time.time() - t_inicio_total) / 60
    resumo = {
        'base_origem': 'Tiny ImageNet (CS231n Stanford)',
        'resolucao': f'{TAMANHO_TINY}x{TAMANHO_TINY}',
        'n_classes': K_TINY,
        'epocas_treinadas': len(historico),
        'melhor_epoca': melhor_epoca,
        'melhor_acc_val': float(melhor_acc_val),
        'tempo_total_min': float(tempo_total_min),
        'gpu': torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU'
    }
    arq_resumo.write_text(json.dumps(resumo, indent=2))

    # Gráfico de curvas do pré-treinamento
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(df_hist.epoca, df_hist.perda_treino, label='Treino', lw=2)
    ax1.plot(df_hist.epoca, df_hist.perda_val, label='Validação', lw=2, ls='--')
    ax1.set_title('Perda na Tiny ImageNet'); ax1.set_xlabel('Época'); ax1.set_ylabel('Entropia Cruzada'); ax1.legend()
    
    ax2.plot(df_hist.epoca, df_hist.acc_treino, label='Treino', lw=2)
    ax2.plot(df_hist.epoca, df_hist.acc_val, label='Validação', lw=2, ls='--')
    ax2.axvline(melhor_epoca, color='red', ls=':', label=f'Melhor (época {melhor_epoca})')
    ax2.set_title('Acurácia Top-1 na Tiny ImageNet'); ax2.set_xlabel('Época'); ax2.set_ylabel('Acurácia'); ax2.legend()
    fig.suptitle('Pré-treinamento da Topologia Própria (FolhaNet) na Base de Origem')
    plt.tight_layout()
    salvar_figura(fig, '01_pretreino_tiny_imagenet_curvas')

    print(f'[OK] Pré-treino concluído. Melhor Acc Val = {melhor_acc_val:.4f} salva em {arq_ckpt_melhor}')
    del modelo, otimizador
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
    return arq_ckpt_melhor, resumo

# 4. PlantVillage e partição controlada
CULTURA_PT = {
    'Apple': 'Maçã', 'Blueberry': 'Mirtilo', 'Cherry_(including_sour)': 'Cereja',
    'Corn_(maize)': 'Milho', 'Grape': 'Uva', 'Orange': 'Laranja', 'Peach': 'Pêssego',
    'Pepper,_bell': 'Pimentão', 'Potato': 'Batata', 'Raspberry': 'Framboesa',
    'Soybean': 'Soja', 'Squash': 'Abóbora', 'Strawberry': 'Morango', 'Tomato': 'Tomate'
}

def separar_classe(nome):
    return nome.split('___')

def eh_sadia(nome):
    return 'healthy' in separar_classe(nome)[1].lower()

def nome_curto(nome, n=26):
    cultura, condicao = separar_classe(nome)
    condicao = 'sadia' if eh_sadia(nome) else condicao.replace('_', ' ')
    return f'{CULTURA_PT.get(cultura, cultura)}: {condicao[:n]}'

def md5_arquivo(caminho):
    with open(caminho, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

def preparar_plantvillage(dir_dados_base):
    dir_repo = dir_dados_base / 'PlantVillage-Dataset'
    dir_color = dir_repo / 'raw' / 'color'
    
    # Procura se já existe em locais comuns
    possiveis_locais = [
        dir_color,
        Path('/content/PlantVillage-Dataset/raw/color'),
        Path('dados/PlantVillage-Dataset/raw/color'),
        Path('PlantVillage-Dataset/raw/color')
    ]
    for p in possiveis_locais:
        if p.exists() and len(list(p.glob('*'))) >= 38:
            print(f'[OK] PlantVillage encontrada em: {p}')
            return p

    print('Clonando repositório PlantVillage (sparse-checkout raw/color)...')
    dir_repo.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['git', 'clone', '--depth', '1', '--filter=blob:none', '--no-checkout',
                    'https://github.com/spMohanty/PlantVillage-Dataset.git', str(dir_repo)], check=True)
    subprocess.run(['git', '-C', str(dir_repo), 'sparse-checkout', 'set', 'raw/color'], check=True)
    subprocess.run(['git', '-C', str(dir_repo), 'checkout'], check=True)
    return dir_color

def obter_particao_plantvillage(dir_color):
    """
    Reutiliza a particao.csv oficial (idêntica aos Exp 1, 2 e 3).
    Se não existir, gera a partição estratificada 70/15/15 semente 42.
    """
    locais_particao = [
        DIRS['raiz'] / 'particao.csv',
        Path('/content/drive/MyDrive/PP02/particao.csv'),
        Path('/content/PP02/particao.csv'),
        Path('particao.csv'),
        Path('saida/particao_grupos.csv')
    ]
    for lp in locais_particao:
        if lp.exists():
            df_part = pd.read_csv(lp)
            print(f'[OK] Partição carregada de: {lp}')
            return df_part

    print('Gerando partição estratificada 70/15/15 (semente 42)...')
    extensoes = {'.jpg', '.jpeg', '.png'}
    registros = []
    for pasta in sorted(p for p in dir_color.iterdir() if p.is_dir()):
        for arq in sorted(pasta.iterdir()):
            if arq.suffix.lower() in extensoes:
                registros.append({'arquivo': f'{pasta.name}/{arq.name}', 'classe': pasta.name})
    df_bruto = pd.DataFrame(registros)

    # Limpeza de duplicatas exatas por MD5 (conforme protocolo)
    print('Calculando hashes para remoção de duplicatas exatas...')
    df_bruto['md5'] = [md5_arquivo(dir_color / a) for a in tqdm(df_bruto.arquivo, leave=False)]
    classes_por_hash = df_bruto.groupby('md5').classe.nunique()
    hash_ambiguos = set(classes_por_hash[classes_por_hash > 1].index)
    df_limpo = df_bruto[~df_bruto.md5.isin(hash_ambiguos)].drop_duplicates('md5', keep='first').reset_index(drop=True)

    tr, resto = train_test_split(df_limpo, test_size=0.30, stratify=df_limpo.classe, random_state=SEMENTE_PARTICAO)
    val, te = train_test_split(resto, test_size=0.50, stratify=resto.classe, random_state=SEMENTE_PARTICAO)
    
    particao = pd.concat([tr.assign(conjunto='treino'), val.assign(conjunto='val'), te.assign(conjunto='teste')])
    particao = particao[['arquivo', 'classe', 'conjunto']].sort_values(['conjunto', 'classe', 'arquivo']).reset_index(drop=True)
    
    arq_salvar = DIRS['raiz'] / 'particao.csv'
    particao.to_csv(arq_salvar, index=False)
    print(f'[OK] Nova partição salva em: {arq_salvar}')
    return particao

class FolhasPlantVillageDataset(Dataset):
    def __init__(self, df, dir_color, transformacao, classe_para_idx):
        self.caminhos = [str(dir_color / a) for a in df.arquivo]
        self.rotulos = df.classe.map(classe_para_idx).to_numpy()
        self.transformacao = transformacao

    def __len__(self):
        return len(self.caminhos)

    def __getitem__(self, i):
        img = Image.open(self.caminhos[i]).convert('RGB')
        return self.transformacao(img), int(self.rotulos[i])

def criar_transformacoes_plantvillage(tam=224):
    normalizar = T.Normalize(MEDIA_IMAGENET, DESVIO_IMAGENET)
    treino = T.Compose([
        T.RandomResizedCrop(tam, scale=(0.75, 1.0), ratio=(0.9, 1.1), antialias=True),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomChoice([T.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
        T.ColorJitter(brightness=0.15, contrast=0.15),
        T.ToTensor(),
        normalizar
    ])
    avaliacao = T.Compose([
        T.Resize((tam, tam), antialias=True),
        T.ToTensor(),
        normalizar
    ])
    return treino, avaliacao

# 5. Ajuste fino (Experimento 4)
def instanciar_folhanet_pretreinada(caminho_pesos_tiny, n_classes=K_PLANTVILLAGE):
    """
    Cria a FolhaNet, carrega os pesos pré-treinados da Tiny ImageNet no tronco
    e nos 4 estágios convolucionais, e inicializa a nova camada de saída (38 classes).
    """
    modelo = FolhaNet(n_classes=n_classes)
    if caminho_pesos_tiny and Path(caminho_pesos_tiny).exists():
        pesos_tiny = torch.load(caminho_pesos_tiny, map_location='cpu', weights_only=False)
        if 'modelo' in pesos_tiny:
            pesos_tiny = pesos_tiny['modelo']
        # Filtra a camada de classificação (tinha 200 saídas)
        pesos_tronco = {k: v for k, v in pesos_tiny.items() if not k.startswith('classificador.')}
        msg = modelo.load_state_dict(pesos_tronco, strict=False)
        print(f'[OK] Pesos pré-treinados transferidos ({len(pesos_tronco)} tensores carregados).')
        print(f'  Camadas novas (saída PlantVillage): {msg.missing_keys}')
    else:
        print('[AVISO] Pesos pré-treinados não encontrados; inicializando aleatoriamente.')
    return modelo

def treinar_uma_epoca_pv(modelo, loader, otimizador, escalonador, scaler, criterio):
    modelo.train()
    soma_perda, acertos, n = 0.0, 0, 0
    for x, y in tqdm(loader, desc='  treino', leave=False):
        x = x.to(DEVICE, non_blocking=True, memory_format=torch.channels_last)
        y = y.to(DEVICE, non_blocking=True)
        otimizador.zero_grad(set_to_none=True)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USAR_AMP):
            saida = modelo(x)
            perda = criterio(saida, y)
        scaler.scale(perda).backward()
        scaler.unscale_(otimizador)
        nn.utils.clip_grad_norm_(modelo.parameters(), CLIP_GRAD)
        scaler.step(otimizador)
        scaler.update()
        escalonador.step()

        soma_perda += perda.item() * y.size(0)
        acertos += (saida.argmax(1) == y).sum().item()
        n += y.size(0)
    return soma_perda / n, acertos / n

@torch.no_grad()
def avaliar_pv(modelo, loader, criterio):
    modelo.eval()
    soma_perda, todas_probs, todos_rotulos = 0.0, [], []
    for x, y in tqdm(loader, desc='  avaliação', leave=False):
        x = x.to(DEVICE, non_blocking=True, memory_format=torch.channels_last)
        y = y.to(DEVICE, non_blocking=True)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USAR_AMP):
            logits = modelo(x)
        logits = logits.float()
        soma_perda += criterio(logits, y).item() * y.size(0)
        todas_probs.append(torch.softmax(logits, dim=1).cpu())
        todos_rotulos.append(y.cpu())
    probs = torch.cat(todas_probs).numpy()
    rotulos = torch.cat(todos_rotulos).numpy()
    preds = probs.argmax(1)
    return {
        'perda': soma_perda / len(rotulos),
        'acuracia': accuracy_score(rotulos, preds),
        'f1_macro': f1_score(rotulos, preds, average='macro', labels=np.arange(K_PLANTVILLAGE), zero_division=0),
        'probs': probs, 'rotulos': rotulos
    }

def executar_finetuning_exp4(caminho_pretreinado, df_particao, dir_color):
    """
    Executa o ajuste fino na PlantVillage para as 3 sementes (42, 43, 44).
    Com retomada automática e salvamento atômico de checkpoints.
    """
    classes = sorted(df_particao.classe.unique())
    classe_para_idx = {c: i for i, c in enumerate(classes)}

    df_tr = df_particao[df_particao.conjunto == 'treino'].reset_index(drop=True)
    df_val = df_particao[df_particao.conjunto == 'val'].reset_index(drop=True)
    df_te = df_particao[df_particao.conjunto == 'teste'].reset_index(drop=True)

    if MODO_RAPIDO:
        def reduzir(d):
            return d.groupby('classe', group_keys=False).sample(frac=0.10, random_state=0).reset_index(drop=True)
        df_tr, df_val, df_te = reduzir(df_tr), reduzir(df_val), reduzir(df_te)
    elif FRACAO_TREINO < 1.0:
        df_tr = df_tr.groupby('classe', group_keys=False).sample(frac=FRACAO_TREINO, random_state=SEMENTE_PARTICAO).reset_index(drop=True)

    tf_tr, tf_aval = criar_transformacoes_plantvillage(TAMANHO_ENTRADA_PV)
    loader_val = DataLoader(FolhasPlantVillageDataset(df_val, dir_color, tf_aval, classe_para_idx),
                            batch_size=TAM_LOTE_PV * 2, shuffle=False, num_workers=N_WORKERS, pin_memory=True)
    loader_teste = DataLoader(FolhasPlantVillageDataset(df_te, dir_color, tf_aval, classe_para_idx),
                             batch_size=TAM_LOTE_PV * 2, shuffle=False, num_workers=N_WORKERS, pin_memory=True)

    criterio = nn.CrossEntropyLoss()
    resumos_execucoes = []

    for semente in SEMENTES_EXP4:
        run_id = f'exp4_folhanet_s{semente}'
        dir_run = DIRS['ckpt'] / run_id
        dir_run.mkdir(parents=True, exist_ok=True)
        arq_fim = dir_run / 'concluido.json'
        arq_ultimo = dir_run / 'ultimo.pt'
        arq_melhor = dir_run / 'melhor.pt'

        print(f'\n--- {run_id} | Ajuste Fino FolhaNet | LR={LR_FINETUNING} ---')

        if arq_fim.exists():
            print(f'[OK] {run_id} já concluído; carregando resumo.')
            resumo = json.loads(arq_fim.read_text())
            resumos_execucoes.append(resumo)
            continue

        definir_sementes(semente)
        gerador = torch.Generator()
        gerador.manual_seed(semente)
        loader_treino = DataLoader(FolhasPlantVillageDataset(df_tr, dir_color, tf_tr, classe_para_idx),
                                   batch_size=TAM_LOTE_PV, shuffle=True, num_workers=N_WORKERS, pin_memory=True,
                                   drop_last=True, worker_init_fn=semear_worker, generator=gerador)

        modelo = instanciar_folhanet_pretreinada(caminho_pretreinado).to(DEVICE, memory_format=torch.channels_last)
        otimizador = torch.optim.SGD(modelo.parameters(), lr=LR_FINETUNING, momentum=MOMENTO,
                                     nesterov=True, weight_decay=DECAIMENTO_PESOS)
        
        passos_totais = MAX_EPOCAS_PV * len(loader_treino)
        passos_aquec = max(1, min(EPOCAS_AQUEC_PV * len(loader_treino), passos_totais - 1))
        def fator_lr(passo):
            if passo < passos_aquec:
                return (passo + 1) / passos_aquec
            prog = (passo - passos_aquec) / max(1, passos_totais - passos_aquec)
            return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
        escalonador = torch.optim.lr_scheduler.LambdaLR(otimizador, fator_lr)
        scaler = torch.amp.GradScaler(DEVICE.type, enabled=USAR_AMP)

        estado = {'epoca': 0, 'historico': [], 'melhor_f1': -1.0, 'melhor_epoca': 0, 'sem_melhora': 0}
        if arq_ultimo.exists():
            ck = torch.load(arq_ultimo, map_location=DEVICE, weights_only=False)
            modelo.load_state_dict(ck['modelo'])
            otimizador.load_state_dict(ck['otimizador'])
            escalonador.load_state_dict(ck['escalonador'])
            scaler.load_state_dict(ck['scaler'])
            estado = ck['estado']
            print(f'Retomando da época {estado["epoca"]} (melhor F1 val: {estado["melhor_f1"]:.4f})')

        for epoca in range(estado['epoca'] + 1, MAX_EPOCAS_PV + 1):
            if estado['sem_melhora'] >= PACIENCIA_PV:
                break
            gerador.manual_seed(semente * 1000 + epoca)
            torch.manual_seed(semente * 1000 + epoca)
            if DEVICE.type == 'cuda':
                torch.cuda.reset_peak_memory_stats()

            t0 = time.time()
            perda_tr, acc_tr = treinar_uma_epoca_pv(modelo, loader_treino, otimizador, escalonador, scaler, criterio)
            t_tr = time.time() - t0

            t0_v = time.time()
            val = avaliar_pv(modelo, loader_val, criterio)
            t_val = time.time() - t0_v
            mem = torch.cuda.max_memory_allocated() / (2**20) if DEVICE.type == 'cuda' else 0.0

            estado['historico'].append({
                'epoca': epoca, 'lr': otimizador.param_groups[0]['lr'],
                'perda_treino': perda_tr, 'acc_treino': acc_tr,
                'perda_val': val['perda'], 'acc_val': val['acuracia'], 'f1_val': val['f1_macro'],
                'tempo_treino_s': t_tr, 'tempo_val_s': t_val, 'mem_gpu_mb': mem
            })

            melhorou = val['f1_macro'] > estado['melhor_f1']
            if melhorou:
                estado.update(melhor_f1=val['f1_macro'], melhor_epoca=epoca, sem_melhora=0)
                salvar_atomico(modelo.state_dict(), arq_melhor)
            else:
                estado['sem_melhora'] += 1
            estado['epoca'] = epoca

            salvar_atomico({
                'modelo': modelo.state_dict(), 'otimizador': otimizador.state_dict(),
                'escalonador': escalonador.state_dict(), 'scaler': scaler.state_dict(),
                'estado': estado
            }, arq_ultimo)
            pd.DataFrame(estado['historico']).to_csv(DIRS['hist'] / f'{run_id}.csv', index=False)

            print(f'época {epoca:2d}/{MAX_EPOCAS_PV} | perda tr {perda_tr:.4f} val {val["perda"]:.4f} | '
                  f'acc tr {acc_tr:.4f} val {val["acuracia"]:.4f} | F1 val {val["f1_macro"]:.4f}'
                  f'{" *" if melhorou else ""} | {t_tr:.0f}s+{t_val:.0f}s | {mem/1024:.1f} GB')

            if estado['sem_melhora'] >= PACIENCIA_PV:
                print(f'Parada antecipada: {PACIENCIA_PV} épocas sem melhora da F1 macro de validação.')
                break

        # Salva predições com o melhor checkpoint congelado
        modelo.load_state_dict(torch.load(arq_melhor, map_location=DEVICE, weights_only=False))
        val_final = avaliar_pv(modelo, loader_val, criterio)
        np.savez_compressed(DIRS['pred'] / f'{run_id}_val.npz', probs=val_final['probs'], y=val_final['rotulos'])
        
        if LIBERAR_TESTE:
            te_final = avaliar_pv(modelo, loader_teste, criterio)
            np.savez_compressed(DIRS['pred'] / f'{run_id}_teste.npz', probs=te_final['probs'], y=te_final['rotulos'])

        hist = pd.DataFrame(estado['historico'])
        resumo = {
            'run_id': run_id, 'experimento': 'exp4', 'rede': 'folhanet', 'semente': semente,
            'lr': LR_FINETUNING, 'melhor_epoca': estado['melhor_epoca'], 'melhor_f1_val': estado['melhor_f1'],
            'epocas_treinadas': int(estado['epoca']),
            'tempo_medio_epoca_s': float(hist.tempo_treino_s.mean()),
            'tempo_total_min': float((hist.tempo_treino_s + hist.tempo_val_s).sum() / 60),
            'mem_gpu_max_mb': float(hist.mem_gpu_mb.max()),
            'n_parametros': contar_parametros(modelo),
            'gpu': torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'cpu'
        }
        arq_fim.write_text(json.dumps(resumo, indent=2))
        resumos_execucoes.append(resumo)
        del modelo, otimizador
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()

    return resumos_execucoes, df_val, df_te, classes

# 6. Avaliações e artefatos (A1 a A6)
def ic_bootstrap_f1(y, probs, n=N_BOOTSTRAP, semente=SEMENTE_PRINCIPAL):
    rng = np.random.default_rng(semente)
    preds = probs.argmax(1)
    N = len(y)
    valores = [
        f1_score(y[idx], preds[idx], average='macro', labels=np.arange(K_PLANTVILLAGE), zero_division=0)
        for idx in (rng.integers(0, N, N) for _ in range(n))
    ]
    return np.percentile(valores, [2.5, 97.5])

def auc_por_classe(y, probs):
    Y = label_binarize(y, classes=np.arange(K_PLANTVILLAGE))
    aucs = []
    for c in range(K_PLANTVILLAGE):
        if 0 < Y[:, c].sum() < len(y):
            fpr, tpr, _ = roc_curve(Y[:, c], probs[:, c])
            aucs.append(auc(fpr, tpr))
        else:
            aucs.append(np.nan)
    return np.array(aucs)

def calcular_todas_metricas(y, probs):
    preds = probs.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, preds, average='macro', labels=np.arange(K_PLANTVILLAGE), zero_division=0)
    aucs = auc_por_classe(y, probs)
    return {
        'acuracia': accuracy_score(y, preds),
        'precisao_macro': p,
        'sensibilidade_macro': r,
        'f1_macro': f,
        'auc_macro': np.nanmean(aucs)
    }

def gerar_analises_completas(resumos, df_val, df_te, classes):
    nomes_curtos = [nome_curto(c) for c in classes]
    conjuntos = ['val'] + (['teste'] if LIBERAR_TESTE else [])
    
    # -------------------------------------------------------------
    # A1 - Tabela Geral (Métricas por execução e Média ± Desvio Padrão)
    # -------------------------------------------------------------
    print('\n--- Análise A1: Tabela geral (métricas e IC 95%) ---')
    linhas = []
    for r in resumos:
        for conj in conjuntos:
            arq_npz = DIRS['pred'] / f"{r['run_id']}_{conj}.npz"
            if not arq_npz.exists():
                continue
            dados = np.load(arq_npz)
            m = calcular_todas_metricas(dados['y'], dados['probs'])
            linha = {
                'run_id': r['run_id'], 'experimento': 'Exp 4 (Ajuste Fino)', 'rede': 'FolhaNet',
                'semente': r['semente'], 'conjunto': conj, **m
            }
            if conj == 'teste':
                inf, sup = ic_bootstrap_f1(dados['y'], dados['probs'])
                linha['f1_ic95_inf'], linha['f1_ic95_sup'] = inf, sup
            linhas.append(linha)

    tab_exec = pd.DataFrame(linhas)
    tab_exec.to_csv(DIRS['tab'] / 'A1_metricas_por_execucao_exp4.csv', index=False)
    print(tab_exec.to_string(index=False))

    # Tabela consolidada (média ± desvio padrão entre as 3 sementes)
    def fmt_media_dp(s):
        return f'{s.mean():.4f} ± {s.std(ddof=1):.4f}' if len(s) > 1 else f'{s.mean():.4f}'

    consolidada = []
    for conj in conjuntos:
        subset = tab_exec[tab_exec.conjunto == conj]
        c_linha = {
            'Experimento': 'Exp 4 (Pré-treino Tiny ImageNet)',
            'Rede': 'FolhaNet (própria)',
            'Conjunto': conj,
            'Sementes': subset.semente.nunique(),
            'Acurácia': fmt_media_dp(subset.acuracia),
            'Precisão Macro': fmt_media_dp(subset.precisao_macro),
            'Sensibilidade Macro': fmt_media_dp(subset.sensibilidade_macro),
            'F1 Macro': fmt_media_dp(subset.f1_macro),
            'AUC Macro': fmt_media_dp(subset.auc_macro)
        }
        if conj == 'teste':
            sub_s42 = subset[subset.semente == SEMENTE_PRINCIPAL]
            if len(sub_s42):
                c_linha['IC 95% F1 (teste s42)'] = f"[{sub_s42.f1_ic95_inf.iloc[0]:.4f}; {sub_s42.f1_ic95_sup.iloc[0]:.4f}]"
        consolidada.append(c_linha)

    df_consolidada = pd.DataFrame(consolidada)
    df_consolidada.to_csv(DIRS['tab'] / 'A1_tabela_geral_folhanet_exp4.csv', index=False)
    print('\n--- Tabela Consolidada (Média ± DP entre sementes) ---')
    print(df_consolidada.to_string(index=False))

    # Curvas de treino (Exp 4 s42)
    hist_s42 = DIRS['hist'] / f'exp4_folhanet_s{SEMENTE_PRINCIPAL}.csv'
    if hist_s42.exists():
        df_h = pd.read_csv(hist_s42)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
        ax1.plot(df_h.epoca, df_h.perda_treino, label='Treino', lw=2)
        ax1.plot(df_h.epoca, df_h.perda_val, label='Validação', lw=2, ls='--')
        ax1.set_title('Curvas de Perda (Ajuste Fino Exp. 4 - s42)')
        ax1.set_xlabel('Época'); ax1.set_ylabel('Entropia Cruzada'); ax1.legend()
        
        ax2.plot(df_h.epoca, df_h.f1_val, label='F1 Macro Val', color='green', lw=2)
        ax2.plot(df_h.epoca, df_h.acc_val, label='Acurácia Val', color='blue', lw=1.5, ls=':')
        melhor_ep = df_h.f1_val.idxmax() + 1
        ax2.axvline(melhor_ep, color='red', ls='--', label=f'Melhor F1 ({df_h.f1_val.max():.4f})')
        ax2.set_title('F1 Macro e Acurácia de Validação por Época')
        ax2.set_xlabel('Época'); ax2.set_ylabel('Métrica'); ax2.legend()
        plt.tight_layout()
        salvar_figura(fig, '02_curvas_aprendizado_exp4_s42')

    # -------------------------------------------------------------
    # A2 - Valor da Transferência: Comparação Exp. 3 vs Exp. 4 e McNemar
    # -------------------------------------------------------------
    print('\n--- Análise A2: Valor da transferência (Exp. 3 vs Exp. 4) ---')
    # Tenta carregar as predições do Exp 3 se já existirem
    locais_exp3 = [
        DIRS['pred'] / f'exp3_folhanet_s{SEMENTE_PRINCIPAL}_teste.npz',
        Path('/content/drive/MyDrive/PP02/predicoes') / f'exp3_folhanet_s{SEMENTE_PRINCIPAL}_teste.npz',
        Path('/content/PP02/predicoes') / f'exp3_folhanet_s{SEMENTE_PRINCIPAL}_teste.npz'
    ]
    arq_exp3 = next((p for p in locais_exp3 if p.exists()), None)
    arq_exp4 = DIRS['pred'] / f'exp4_folhanet_s{SEMENTE_PRINCIPAL}_teste.npz'

    if arq_exp3 and arq_exp4.exists() and mcnemar is not None:
        d3 = np.load(arq_exp3)
        d4 = np.load(arq_exp4)
        y = d4['y']
        ok3 = d3['probs'].argmax(1) == y
        ok4 = d4['probs'].argmax(1) == y
        
        tabela = [[int(np.sum(ok4 & ok3)), int(np.sum(ok4 & ~ok3))],
                  [int(np.sum(~ok4 & ok3)), int(np.sum(~ok4 & ~ok3))]]
        b, c = tabela[0][1], tabela[1][0]
        res_mcnemar = mcnemar(tabela, exact=(b + c) < 25, correction=True)
        
        df_mcn = pd.DataFrame([{
            'Comparação': 'Exp 4 (Pré-treino) vs Exp 3 (Do Zero)',
            'Rede': 'FolhaNet (s42)',
            'Exp 4 certo, Exp 3 errado (b)': b,
            'Exp 4 errado, Exp 3 certo (c)': c,
            'Estatística': res_mcnemar.statistic,
            'p-valor': res_mcnemar.pvalue,
            'Conclusão (α=5%)': 'Diferença estatisticamente significativa' if res_mcnemar.pvalue < 0.05 else 'Sem evidência de diferença'
        }])
        df_mcn.to_csv(DIRS['tab'] / 'A2_mcnemar_exp3_vs_exp4.csv', index=False)
        print('[OK] Teste de McNemar pareado:')
        print(df_mcn.to_string(index=False))
    else:
        print('[INFO] Para executar o teste de McNemar pareado, gere antes as predições do Exp. 3 '
              f'(exp3_folhanet_s{SEMENTE_PRINCIPAL}_teste.npz).')

    # A3 - Desempenho x Custo Computacional
    print('\n--- Análise A3: Desempenho x custo computacional ---')
    modelo_teste = FolhaNet(n_classes=K_PLANTVILLAGE).eval().to(DEVICE)
    x_exemplo = torch.randn(100, 3, TAMANHO_ENTRADA_PV, TAMANHO_ENTRADA_PV, device=DEVICE)
    sinc = torch.cuda.synchronize if DEVICE.type == 'cuda' else (lambda: None)
    
    # GPU
    with torch.no_grad():
        for _ in range(3): modelo_teste(x_exemplo)
        sinc()
        t0 = time.perf_counter()
        for _ in range(10): modelo_teste(x_exemplo)
        sinc()
        dt_gpu = (time.perf_counter() - t0) * (1000 / (10 * 100))

    # CPU (extrapolado para 1.000 imagens, simulando celular)
    modelo_cpu = FolhaNet(n_classes=K_PLANTVILLAGE).eval().to('cpu')
    x_cpu = torch.randn(1, 3, TAMANHO_ENTRADA_PV, TAMANHO_ENTRADA_PV)
    with torch.no_grad():
        for _ in range(2): modelo_cpu(x_cpu)
        t0 = time.perf_counter()
        for _ in range(N_IMGS_TEMPO_CPU): modelo_cpu(x_cpu)
        dt_cpu = (time.perf_counter() - t0) * (1000 / N_IMGS_TEMPO_CPU)

    f1_media_teste = tab_exec[tab_exec.conjunto == 'teste'].f1_macro.mean() if LIBERAR_TESTE else tab_exec[tab_exec.conjunto == 'val'].f1_macro.mean()
    custo_info = [{
        'Rede': 'FolhaNet (Exp. 4)',
        'Parâmetros (M)': contar_parametros(modelo_teste) / 1e6,
        'Entrada': f'{TAMANHO_ENTRADA_PV}x{TAMANHO_ENTRADA_PV}',
        'Tempo Médio Época (s)': np.mean([r['tempo_medio_epoca_s'] for r in resumos]),
        'Memória GPU Treino (GB)': max([r['mem_gpu_max_mb'] for r in resumos]) / 1024,
        'Predição 1.000 imgs GPU (s)': dt_gpu,
        'Predição 1.000 imgs CPU celular (s)': dt_cpu,
        'F1 Macro': f1_media_teste
    }]
    df_custo = pd.DataFrame(custo_info)
    df_custo.to_csv(DIRS['tab'] / 'A3_desempenho_custo_exp4.csv', index=False)
    print(df_custo.to_string(index=False))

    # A4 - Métricas por Classe e Curvas ROC
    print('\n--- Análise A4: Métricas por classe e curvas ROC ---')
    conj_alvo = 'teste' if LIBERAR_TESTE else 'val'
    dados_s42 = np.load(DIRS['pred'] / f'exp4_folhanet_s{SEMENTE_PRINCIPAL}_{conj_alvo}.npz')
    y_42, probs_42 = dados_s42['y'], dados_s42['probs']
    preds_42 = probs_42.argmax(1)

    p_c, r_c, f_c, s_c = precision_recall_fscore_support(y_42, preds_42, labels=np.arange(K_PLANTVILLAGE), zero_division=0)
    mcm = multilabel_confusion_matrix(y_42, preds_42, labels=np.arange(K_PLANTVILLAGE))
    aucs_c = auc_por_classe(y_42, probs_42)

    df_classes = pd.DataFrame({
        'classe': nomes_curtos,
        'cultura': [CULTURA_PT[separar_classe(c)[0]] for c in classes],
        'suporte': s_c,
        'VP': mcm[:, 1, 1], 'FP': mcm[:, 0, 1], 'FN': mcm[:, 1, 0], 'VN': mcm[:, 0, 0],
        'precisão': p_c, 'sensibilidade': r_c, 'F1': f_c, 'AUC': aucs_c
    })
    df_classes.to_csv(DIRS['tab'] / f'A4_por_classe_exp4_s42_{conj_alvo}.csv', index=False)

    # Gráfico ROC: Micro, Macro e 5 menores AUCs
    Y_bin = label_binarize(y_42, classes=np.arange(K_PLANTVILLAGE))
    fpr_micro, tpr_micro, _ = roc_curve(Y_bin.ravel(), probs_42.ravel())
    auc_micro = auc(fpr_micro, tpr_micro)

    validas = [c for c in range(K_PLANTVILLAGE) if 0 < Y_bin[:, c].sum() < len(y_42)]
    grade = np.unique(np.concatenate([roc_curve(Y_bin[:, c], probs_42[:, c])[0] for c in validas]))
    tpr_macro = np.mean([np.interp(grade, roc_curve(Y_bin[:, c], probs_42[:, c])[0],
                                  roc_curve(Y_bin[:, c], probs_42[:, c])[1]) for c in validas], axis=0)
    auc_macro = auc(grade, tpr_macro)

    piores_5 = np.argsort(np.nan_to_num(aucs_c, nan=2.0))[:5]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    # (a) Linear
    axes[0].plot(fpr_micro, tpr_micro, lw=2, label=f'Micro (AUC={auc_micro:.5f})')
    axes[0].plot(grade, tpr_macro, lw=2, ls='--', label=f'Macro (AUC={auc_macro:.5f})')
    axes[0].plot([0, 1], [0, 1], 'k:', lw=0.8)
    axes[0].set_title('ROC Micro e Macro (Linear)'); axes[0].set_xlabel('TFP'); axes[0].set_ylabel('Sensibilidade'); axes[0].legend()

    # (b) Log TFP
    clip = lambda v: np.clip(v, 1e-4, 1.0)
    axes[1].plot(clip(fpr_micro), tpr_micro, lw=2, label='Micro')
    axes[1].plot(clip(grade), tpr_macro, lw=2, ls='--', label='Macro')
    axes[1].set_xscale('log')
    axes[1].plot([1e-4, 1], [1e-4, 1], 'k:', lw=0.8)
    axes[1].set_title('ROC Micro e Macro (TFP em Escala Log)'); axes[1].set_xlabel('TFP (log)'); axes[1].legend()

    # (c) 5 piores classes
    for c in piores_5:
        fpr_c, tpr_c, _ = roc_curve(Y_bin[:, c], probs_42[:, c])
        axes[2].plot(clip(fpr_c), tpr_c, lw=1.8, label=f'{nomes_curtos[c]} ({aucs_c[c]:.4f})')
    axes[2].set_xscale('log')
    axes[2].plot([1e-4, 1], [1e-4, 1], 'k:', lw=0.8)
    axes[2].set_title('5 Classes com Menor AUC (TFP em log)'); axes[2].set_xlabel('TFP (log)'); axes[2].legend(fontsize=8)
    fig.suptitle(f'Curvas ROC — FolhaNet Exp. 4 ({conj_alvo})')
    plt.tight_layout()
    salvar_figura(fig, '03_roc_exp4_s42')

    # A5 - Matriz de Confusão e Análise de Erros
    print('\n--- Análise A5: Matriz de confusão e pares mais confundidos ---')
    cm_norm = confusion_matrix(y_42, preds_42, labels=np.arange(K_PLANTVILLAGE), normalize='true')
    cm_cont = confusion_matrix(y_42, preds_42, labels=np.arange(K_PLANTVILLAGE))

    fig, ax = plt.subplots(figsize=(19, 16))
    anot = np.where(cm_norm >= 0.01, np.vectorize(lambda v: f'{v:.2f}'.lstrip('0') if v < 1 else '1')(cm_norm), '')
    sns.heatmap(cm_norm, annot=anot, fmt='', annot_kws={'fontsize': 6.5}, cmap='Blues', vmin=0, vmax=1,
                xticklabels=nomes_curtos, yticklabels=nomes_curtos, linewidths=0.2, ax=ax)
    ax.set_title('Matriz de Confusão Normalizada por Linha — FolhaNet Exp. 4 (s42)', fontsize=14)
    ax.set_xlabel('Classe Predita'); ax.set_ylabel('Classe Real')
    plt.tight_layout()
    salvar_figura(fig, '04_matriz_confusao_exp4_s42')

    # Identificação dos pares mais confundidos
    np.fill_diagonal(cm_cont, 0)
    pares = []
    for i in range(K_PLANTVILLAGE):
        for j in range(K_PLANTVILLAGE):
            if cm_cont[i, j] > 0:
                c_real, c_pred = classes[i], classes[j]
                cult_real, cond_real = separar_classe(c_real)
                cult_pred, cond_pred = separar_classe(c_pred)
                
                if cult_real != cult_pred:
                    tipo = 'entre culturas'
                elif eh_sadia(c_real) or eh_sadia(c_pred):
                    tipo = 'mesma cultura: doença × sadia'
                else:
                    tipo = 'mesma cultura: doença × doença'
                pares.append({
                    'Real': nomes_curtos[i], 'Predito': nomes_curtos[j],
                    'Erros': int(cm_cont[i, j]), 'Tipo de Erro': tipo
                })
    
    df_pares = pd.DataFrame(pares).sort_values('Erros', ascending=False).reset_index(drop=True)
    df_pares.to_csv(DIRS['tab'] / 'A5_pares_confundidos_exp4.csv', index=False)
    print('\nTop 10 Pares Mais Confundidos:')
    print(df_pares.head(10).to_string(index=False))

    # Gráfico de tipos de erros
    resumo_tipos = df_pares.groupby('Tipo de Erro').Erros.sum()
    fig, ax = plt.subplots(figsize=(8, 3.2))
    resumo_tipos.plot.barh(ax=ax, color=['#4c72b0', '#dd8452', '#c44e52'])
    for i, v in enumerate(resumo_tipos):
        ax.text(v + 1, i, f'{v} ({v / max(1, resumo_tipos.sum()):.1%})', va='center')
    ax.set_title('Distribuição dos Tipos de Erro — FolhaNet Exp. 4')
    ax.set_xlabel('Número de Erros'); plt.tight_layout()
    salvar_figura(fig, '05_tipos_de_erro_exp4')

    # A6 - Espécie ou Sintoma
    print('\n--- Análise A6: Espécie ou sintoma ---')
    culturas_unicas = {'Blueberry', 'Raspberry', 'Soybean', 'Orange', 'Squash'}
    df_classes['tipo_cultura'] = df_classes.classe.apply(
        lambda c: 'Classe Única (Apenas Espécie)' if any(u in c for u in ['Mirtilo', 'Framboesa', 'Soja', 'Laranja', 'Abóbora'])
        else 'Múltiplas Condições (Identificação de Sintoma)'
    )
    resumo_especie_sintoma = df_classes.groupby('tipo_cultura')[['precisão', 'sensibilidade', 'F1', 'AUC']].mean()
    resumo_especie_sintoma.to_csv(DIRS['tab'] / 'A6_especie_ou_sintoma_exp4.csv')
    print(resumo_especie_sintoma.to_string())

    print('\n[OK] Análises A1 a A6 geradas.')
    print(f'  Tabelas: {DIRS["tab"]}')
    print(f'  Figuras: {DIRS["fig"]}')

# 7. Demonstração ao vivo (--classificar)
def classificar_imagem_avulsa(caminho_imagem, caminho_ckpt=None):
    """
    Função para a demonstração ao vivo exigida na apresentação (Seção 7.3 do edital):
    Classifica uma nova imagem com o modelo final e exibe o diagnóstico e probabilidades.
    """
    if caminho_ckpt is None:
        caminho_ckpt = DIRS['ckpt'] / f'exp4_folhanet_s{SEMENTE_PRINCIPAL}' / 'melhor.pt'

    if not Path(caminho_ckpt).exists():
        raise FileNotFoundError(f'Checkpoint do modelo não encontrado em: {caminho_ckpt}')

    modelo = FolhaNet(n_classes=K_PLANTVILLAGE).eval().to(DEVICE)
    modelo.load_state_dict(torch.load(caminho_ckpt, map_location=DEVICE, weights_only=False))

    _, tf_aval = criar_transformacoes_plantvillage(TAMANHO_ENTRADA_PV)
    img_pil = Image.open(caminho_imagem).convert('RGB')
    tensor_img = tf_aval(img_pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USAR_AMP):
            logits = modelo(tensor_img)
        probs = torch.softmax(logits.float(), dim=1).cpu().numpy()[0]

    # Carrega rótulos
    df_part = pd.read_csv(DIRS['raiz'] / 'particao.csv') if (DIRS['raiz'] / 'particao.csv').exists() else None
    if df_part is not None:
        classes = sorted(df_part.classe.unique())
    else:
        classes = [f'Classe_{i}' for i in range(K_PLANTVILLAGE)]

    top3_idx = np.argsort(-probs)[:3]
    print('\n' + '-'*60)
    print(f'DIAGNÓSTICO FOLHANET - {Path(caminho_imagem).name}')
    print('-'*60)
    for rank, idx in enumerate(top3_idx, 1):
        nome_c = nome_curto(classes[idx]) if df_part is not None else classes[idx]
        print(f'{rank}º: {nome_c:<35} | Confiança: {probs[idx]*100:.2f}%')
    print('-'*60 + '\n')

# 8. Ponto de entrada principal
def main():
    parser = argparse.ArgumentParser(description='PP02 — Experimento 4 (FolhaNet com Pré-treino Tiny ImageNet)')
    parser.add_argument('--rapido', action='store_true', help='Executa em modo rápido para testes')
    parser.add_argument('--apenas-pretreino', action='store_true', help='Executa somente o pré-treinamento na Tiny ImageNet')
    parser.add_argument('--apenas-finetuning', action='store_true', help='Executa somente o ajuste fino na PlantVillage')
    parser.add_argument('--apenas-avaliar', action='store_true', help='Executa apenas as análises A1 a A6 sobre checkpoints existentes')
    parser.add_argument('--classificar', type=str, default=None, help='Classifica uma imagem avulsa (demonstração ao vivo)')
    args = parser.parse_args()

    global MODO_RAPIDO
    if args.rapido:
        MODO_RAPIDO = True

    if args.classificar:
        classificar_imagem_avulsa(args.classificar)
        return

    print('PP02 - Experimento 4 (FolhaNet pré-treinada na Tiny ImageNet)')

    # 1. Fase de Pré-Treinamento (Tiny ImageNet)
    if not args.apenas_finetuning and not args.apenas_avaliar:
        ckpt_pretreino, resumo_tiny = executar_pretreinamento()
    else:
        ckpt_pretreino = DIRS['pretreino'] / 'folhanet_tiny_melhor.pt'

    # 2. Fase de Ajuste Fino (PlantVillage)
    dir_color = preparar_plantvillage(DIRS['dados'])
    df_particao = obter_particao_plantvillage(dir_color)

    if not args.apenas_pretreino and not args.apenas_avaliar:
        print('\n--- Fase 2: Ajuste fino da FolhaNet na PlantVillage (3 sementes) ---')
        resumos, df_val, df_te, classes = executar_finetuning_exp4(ckpt_pretreino, df_particao, dir_color)
    else:
        # Carrega resumos existentes
        resumos = []
        for semente in SEMENTES_EXP4:
            arq_fim = DIRS['ckpt'] / f'exp4_folhanet_s{semente}' / 'concluido.json'
            if arq_fim.exists():
                resumos.append(json.loads(arq_fim.read_text()))
        classes = sorted(df_particao.classe.unique())
        df_val = df_particao[df_particao.conjunto == 'val'].reset_index(drop=True)
        df_te = df_particao[df_particao.conjunto == 'teste'].reset_index(drop=True)

    # 3. Fase de Avaliação e Geração dos Entregáveis (A1 a A6)
    if not args.apenas_pretreino and resumos:
        gerar_analises_completas(resumos, df_val, df_te, classes)

    print(f'\n[OK] Experimento 4 concluído. Saídas em: {DIRS["raiz"]}')

if __name__ == '__main__':
    main()
