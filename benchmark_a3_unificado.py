# -*- coding: utf-8 -*-
"""benchmark_a3_unificado.py - PP02 (RUS0310 / Aprendizado de Máquina)

Mede o custo computacional de inferência das 4 arquiteturas (ResNet-18,
InceptionV3, VGG-16 BN e FolhaNet) na mesma máquina (GPU local + CPU local)
e exatamente sob o mesmo protocolo:
  1. GPU lote 100 em FP16 (autocast + channels_last)
  2. GPU lote 1 em FP32
  3. CPU lote 1 em FP32
"""

import time
import platform
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision

from Experimento4 import FolhaNet

N_CLASSES = 38
OUT_TAB = Path('saida_consolidada/tabelas')
OUT_FIG = Path('saida_consolidada/figuras')
OUT_TAB.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)


def construir_modelos():
    modelos = {}

    m_res = torchvision.models.resnet18(weights=None)
    m_res.fc = nn.Linear(m_res.fc.in_features, N_CLASSES)
    ckpt_res = Path('saida_exp1_exp3/checkpoints/exp1_resnet18_s42/melhor.pt')
    m_res.load_state_dict(torch.load(ckpt_res, map_location='cpu', weights_only=False))
    modelos['ResNet-18'] = {'modelo': m_res, 'entrada': 224, 'origem': str(ckpt_res)}

    m_inc = torchvision.models.inception_v3(weights=None, aux_logits=True, init_weights=False)
    m_inc.AuxLogits.fc = nn.Linear(m_inc.AuxLogits.fc.in_features, N_CLASSES)
    m_inc.fc = nn.Linear(m_inc.fc.in_features, N_CLASSES)
    ckpt_inc = Path('saida_exp1_exp3/checkpoints/exp1_inception_v3_s42/melhor.pt')
    m_inc.load_state_dict(torch.load(ckpt_inc, map_location='cpu', weights_only=False))
    modelos['InceptionV3'] = {'modelo': m_inc, 'entrada': 299, 'origem': str(ckpt_inc)}

    m_vgg = torchvision.models.vgg16_bn(weights=None)
    m_vgg.classifier[6] = nn.Linear(m_vgg.classifier[6].in_features, N_CLASSES)
    modelos['VGG-16 BN'] = {
        'modelo': m_vgg,
        'entrada': 224,
        'origem': 'torchvision vgg16_bn (weights=None, 38 classes)',
    }

    m_fol = FolhaNet(n_classes=N_CLASSES)
    ckpt_fol = Path('saida_exp4/checkpoints/exp4_folhanet_s42/melhor.pt')
    m_fol.load_state_dict(torch.load(ckpt_fol, map_location='cpu', weights_only=False))
    modelos['FolhaNet'] = {'modelo': m_fol, 'entrada': 224, 'origem': str(ckpt_fol)}

    return modelos


def medir_gpu_lote100_fp16(modelo, entrada, device, n_aq=3, n_rep=10):
    m = modelo.eval().to(device, memory_format=torch.channels_last)
    x = torch.randn(100, 3, entrada, entrada, device=device).to(memory_format=torch.channels_last)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for _ in range(n_aq):
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                _ = m(x)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(n_rep):
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                _ = m(x)
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
    pico_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    s_1000 = dt * (1000.0 / (n_rep * 100))
    m.to('cpu')
    del x
    torch.cuda.empty_cache()
    return s_1000, pico_mb


def medir_gpu_lote1_fp32(modelo, entrada, device, n_aq=5, n_rep=50):
    m = modelo.eval().to(device)
    x = torch.randn(1, 3, entrada, entrada, device=device)
    with torch.no_grad():
        for _ in range(n_aq):
            _ = m(x)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(n_rep):
            _ = m(x)
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
    s_1000 = dt * (1000.0 / n_rep)
    m.to('cpu')
    del x
    torch.cuda.empty_cache()
    return s_1000


def medir_cpu_lote1_fp32(modelo, entrada, n_aq=3, n_rep=25):
    m = modelo.eval().to('cpu')
    x = torch.randn(1, 3, entrada, entrada)
    with torch.no_grad():
        for _ in range(n_aq):
            _ = m(x)
        t0 = time.perf_counter()
        for _ in range(n_rep):
            _ = m(x)
        dt = time.perf_counter() - t0
    return dt * (1000.0 / n_rep)


def gerar_figura(df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    redes = df['rede'].tolist()
    cores = ['#4c72b0', '#55a868', '#c44e52', '#dd8452']

    b1 = ax1.bar(redes, df['gpu_lote100_fp16_s_1k'], color=cores)
    ax1.set_title('GPU RTX 4050 (lote 100, FP16)')
    ax1.set_ylabel('Segundos por 1.000 imagens')
    ax1.grid(axis='y', alpha=0.3)
    for bar, val in zip(b1, df['gpu_lote100_fp16_s_1k']):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f'{val:.2f}s', ha='center', va='bottom', fontsize=9)
    ax1.set_ylim(0, df['gpu_lote100_fp16_s_1k'].max() * 1.18)

    b2 = ax2.bar(redes, df['cpu_lote1_fp32_s_1k'], color=cores)
    ax2.set_title('CPU local (lote 1, FP32)')
    ax2.set_ylabel('Segundos por 1.000 imagens')
    ax2.grid(axis='y', alpha=0.3)
    for bar, val in zip(b2, df['cpu_lote1_fp32_s_1k']):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 3.0, f'{val:.1f}s', ha='center', va='bottom', fontsize=9)
    ax2.set_ylim(0, df['cpu_lote1_fp32_s_1k'].max() * 1.18)

    fig.suptitle('Benchmark padronizado na mesma máquina (4 arquiteturas)')
    plt.tight_layout()
    arq_fig = OUT_FIG / 'A3_benchmark_local_4redes.png'
    fig.savefig(arq_fig, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'[OK] Figura salva em: {arq_fig}')


def main():
    assert torch.cuda.is_available(), 'CUDA necessária para o benchmark de GPU.'
    device = torch.device('cuda')
    gpu_nome = torch.cuda.get_device_name(0)
    cpu_nome = platform.processor() or platform.machine()
    print(f'Máquina: GPU={gpu_nome} | CPU={cpu_nome} | PyTorch={torch.__version__}')

    modelos = construir_modelos()
    linhas = []
    for nome, info in modelos.items():
        m = info['modelo']
        ent = info['entrada']
        n_params_m = sum(p.numel() for p in m.parameters()) / 1e6
        gpu_100, pico_mb = medir_gpu_lote100_fp16(m, ent, device, n_aq=3, n_rep=10)
        gpu_1 = medir_gpu_lote1_fp32(m, ent, device, n_aq=5, n_rep=50)
        cpu_1 = medir_cpu_lote1_fp32(m, ent, n_aq=3, n_rep=25)
        linhas.append({
            'rede': nome,
            'entrada': f'{ent}x{ent}',
            'parametros_M': round(n_params_m, 2),
            'gpu_lote100_fp16_s_1k': round(gpu_100, 4),
            'mem_gpu_inf_lote100_mb': round(pico_mb, 1),
            'gpu_lote1_fp32_s_1k': round(gpu_1, 4),
            'cpu_lote1_fp32_s_1k': round(cpu_1, 2),
            'gpu': gpu_nome,
            'cpu': cpu_nome,
            'origem_pesos': info['origem'],
        })
        print(f'  {nome:12s} | {n_params_m:6.2f}M | GPU100={gpu_100:.3f}s ({pico_mb:.0f} MB) '
              f'| GPU1={gpu_1:.2f}s | CPU1={cpu_1:.2f}s')

    df = pd.DataFrame(linhas)
    arq_csv = OUT_TAB / 'A3_benchmark_mesma_maquina.csv'
    df.to_csv(arq_csv, index=False)
    print(f'[OK] Tabela salva em: {arq_csv}')
    gerar_figura(df)


if __name__ == '__main__':
    main()
