# -*- coding: utf-8 -*-
"""consolidar_resultados.py - PP02 (RUS0310 / Aprendizado de Máquina)

Consolida exclusivamente os resultados autorais executados na RTX 4050
(Exps. 1, 2, 3 e 4 sobre a mesma partição 70/15/15 e subamostra de 50% do treino),
gerando tabelas (A1 a A6, McNemar pareado) e figuras em alta legibilidade.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    precision_recall_fscore_support, confusion_matrix,
    multilabel_confusion_matrix, roc_curve, auc, roc_auc_score,
)
from sklearn.preprocessing import label_binarize
from statsmodels.stats.contingency_tables import mcnemar

OUT_DIR = Path('saida_consolidada')
OUT_TAB = OUT_DIR / 'tabelas'
OUT_FIG = OUT_DIR / 'figuras'
OUT_TAB.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)

N_BOOTSTRAP = 1000
SEMENTE_BOOT = 42

CULTURA_PT = {
    'Apple': 'Maçã', 'Blueberry': 'Mirtilo', 'Cherry_(including_sour)': 'Cereja',
    'Corn_(maize)': 'Milho', 'Grape': 'Uva', 'Orange': 'Laranja', 'Peach': 'Pêssego',
    'Pepper,_bell': 'Pimentão', 'Potato': 'Batata', 'Raspberry': 'Framboesa',
    'Soybean': 'Soja', 'Squash': 'Abóbora', 'Strawberry': 'Morango', 'Tomato': 'Tomate',
}


def separar_classe(nome):
    c, d = nome.split('___')
    return c, d


def nome_curto(nome):
    c, d = separar_classe(nome)
    cond = 'sadia' if 'healthy' in d.lower() else d.replace('_', ' ')
    return f'{CULTURA_PT.get(c, c)}: {cond}'


def eh_sadia(nome):
    return 'healthy' in nome.lower()


def carregar_pred(path):
    d = np.load(path)
    y = d['y']
    if 'probs' in d:
        probs = d['probs'].astype(np.float64)
        pred = probs.argmax(1)
    else:
        logits = d['logits'].astype(np.float64)
        pred = logits.argmax(1)
        z = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(z)
        probs = e / e.sum(axis=1, keepdims=True)
    return y, pred, probs


def calcular_metricas(y, probs, labels):
    pred = probs.argmax(1)
    Y_bin = label_binarize(y, classes=labels)
    auc_m = float(roc_auc_score(Y_bin, probs, average='macro', multi_class='ovr'))
    return {
        'acuracia': float(accuracy_score(y, pred)),
        'precisao_macro': float(precision_score(y, pred, average='macro', zero_division=0)),
        'sensibilidade_macro': float(recall_score(y, pred, average='macro', zero_division=0)),
        'f1_macro': float(f1_score(y, pred, average='macro', zero_division=0)),
        'auc_macro': auc_m,
    }


def ic_bootstrap_f1(y, probs, n=N_BOOTSTRAP, semente=SEMENTE_BOOT):
    rng = np.random.default_rng(semente)
    preds = probs.argmax(1)
    N = len(y)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, N, size=N)
        vals.append(f1_score(y[idx], preds[idx], average='macro', zero_division=0))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def rodar_mcnemar(nome_a, path_a, nome_b, path_b):
    ya, pa, _ = carregar_pred(path_a)
    yb, pb, _ = carregar_pred(path_b)
    assert np.array_equal(ya, yb), f'Desalinhamento entre {nome_a} e {nome_b}'
    ok_a = (pa == ya)
    ok_b = (pb == yb)
    n11 = int(np.sum(ok_a & ok_b))
    n10 = int(np.sum(ok_a & ~ok_b))
    n01 = int(np.sum(~ok_a & ok_b))
    n00 = int(np.sum(~ok_a & ~ok_b))
    res = mcnemar([[n11, n10], [n01, n00]], exact=(n10 + n01) < 25, correction=True)
    return {
        'comparacao': f'{nome_a} vs {nome_b}',
        'modelo_A': nome_a,
        'modelo_B': nome_b,
        'acc_A': float(ok_a.mean()),
        'acc_B': float(ok_b.mean()),
        'A_certo_B_errado_b': n10,
        'A_errado_B_certo_c': n01,
        'estatistica': float(res.statistic),
        'p_valor': float(res.pvalue),
        'significativo_5pct': 'Sim' if res.pvalue < 0.05 else 'Não',
    }


def descobrir_execucoes():
    execs = [
        # Exp. 1 (do zero, 30 épocas, LR=0.01)
        ('exp1', 'ResNet-18 (do zero)', 'resnet18', 42, 'saida_exp1_exp3/predicoes/exp1_resnet18_s42', 'saida_exp1_exp3/historicos/exp1_resnet18_s42.csv', 'saida_exp1_exp3/checkpoints/exp1_resnet18_s42/concluido.json'),
        ('exp1', 'ResNet-18 (do zero)', 'resnet18', 43, 'saida_exp1_exp3/predicoes/exp1_resnet18_s43', 'saida_exp1_exp3/historicos/exp1_resnet18_s43.csv', 'saida_exp1_exp3/checkpoints/exp1_resnet18_s43/concluido.json'),
        ('exp1', 'ResNet-18 (do zero)', 'resnet18', 44, 'saida_exp1_exp3/predicoes/exp1_resnet18_s44', 'saida_exp1_exp3/historicos/exp1_resnet18_s44.csv', 'saida_exp1_exp3/checkpoints/exp1_resnet18_s44/concluido.json'),
        ('exp1', 'InceptionV3 (do zero)', 'inception_v3', 42, 'saida_exp1_exp3/predicoes/exp1_inception_v3_s42', 'saida_exp1_exp3/historicos/exp1_inception_v3_s42.csv', 'saida_exp1_exp3/checkpoints/exp1_inception_v3_s42/concluido.json'),
        # Exp. 2 sem_troca (10 épocas, LR=0.001)
        ('exp2_sem', 'ResNet-18 (ImageNet, sem_troca)', 'resnet18', 42, 'saida_exp2/predicoes/exp2_sem_troca_resnet18_s42', 'saida_exp2/historicos/exp2_sem_troca_resnet18_s42.csv', 'saida_exp2/tabelas/resultado_exp2_sem_troca_resnet18_s42.json'),
        ('exp2_sem', 'ResNet-18 (ImageNet, sem_troca)', 'resnet18', 43, 'saida_exp2/predicoes/exp2_sem_troca_resnet18_s43', 'saida_exp2/historicos/exp2_sem_troca_resnet18_s43.csv', 'saida_exp2/tabelas/resultado_exp2_sem_troca_resnet18_s43.json'),
        ('exp2_sem', 'ResNet-18 (ImageNet, sem_troca)', 'resnet18', 44, 'saida_exp2/predicoes/exp2_sem_troca_resnet18_s44', 'saida_exp2/historicos/exp2_sem_troca_resnet18_s44.csv', 'saida_exp2/tabelas/resultado_exp2_sem_troca_resnet18_s44.json'),
        ('exp2_sem', 'InceptionV3 (ImageNet, sem_troca)', 'inception_v3', 42, 'saida_exp2/predicoes/exp2_sem_troca_inception_v3_s42', 'saida_exp2/historicos/exp2_sem_troca_inception_v3_s42.csv', 'saida_exp2/tabelas/resultado_exp2_sem_troca_inception_v3_s42.json'),
        # Exp. 2 com_troca (10 épocas, LR=0.001)
        ('exp2_com', 'ResNet-18 (ImageNet, com_troca)', 'resnet18', 42, 'saida_exp2/predicoes/exp2_com_troca_resnet18_s42', 'saida_exp2/historicos/exp2_com_troca_resnet18_s42.csv', 'saida_exp2/tabelas/resultado_exp2_com_troca_resnet18_s42.json'),
        ('exp2_com', 'ResNet-18 (ImageNet, com_troca)', 'resnet18', 43, 'saida_exp2/predicoes/exp2_com_troca_resnet18_s43', 'saida_exp2/historicos/exp2_com_troca_resnet18_s43.csv', 'saida_exp2/tabelas/resultado_exp2_com_troca_resnet18_s43.json'),
        ('exp2_com', 'ResNet-18 (ImageNet, com_troca)', 'resnet18', 44, 'saida_exp2/predicoes/exp2_com_troca_resnet18_s44', 'saida_exp2/historicos/exp2_com_troca_resnet18_s44.csv', 'saida_exp2/tabelas/resultado_exp2_com_troca_resnet18_s44.json'),
        ('exp2_com', 'InceptionV3 (ImageNet, com_troca)', 'inception_v3', 42, 'saida_exp2/predicoes/exp2_com_troca_inception_v3_s42', 'saida_exp2/historicos/exp2_com_troca_inception_v3_s42.csv', 'saida_exp2/tabelas/resultado_exp2_com_troca_inception_v3_s42.json'),
        # Exp. 3 (FolhaNet do zero, 30 épocas, LR=0.01)
        ('exp3', 'FolhaNet (do zero)', 'folhanet', 42, 'saida_exp1_exp3/predicoes/exp3_folhanet_s42', 'saida_exp1_exp3/historicos/exp3_folhanet_s42.csv', 'saida_exp1_exp3/checkpoints/exp3_folhanet_s42/concluido.json'),
        # Exp. 4 (FolhaNet Tiny ImageNet, 30 épocas, LR=0.001)
        ('exp4', 'FolhaNet (Tiny ImageNet)', 'folhanet', 42, 'saida_exp4/predicoes/exp4_folhanet_s42', 'saida_exp4/historicos/exp4_folhanet_s42.csv', 'saida_exp4/checkpoints/exp4_folhanet_s42/concluido.json'),
        ('exp4', 'FolhaNet (Tiny ImageNet)', 'folhanet', 43, 'saida_exp4/predicoes/exp4_folhanet_s43', 'saida_exp4/historicos/exp4_folhanet_s43.csv', 'saida_exp4/checkpoints/exp4_folhanet_s43/concluido.json'),
        ('exp4', 'FolhaNet (Tiny ImageNet)', 'folhanet', 44, 'saida_exp4/predicoes/exp4_folhanet_s44', 'saida_exp4/historicos/exp4_folhanet_s44.csv', 'saida_exp4/checkpoints/exp4_folhanet_s44/concluido.json'),
    ]
    return execs


def main():
    part = pd.read_csv('particao.csv')
    classes = sorted(part.classe.unique())
    nomes_curtos = [nome_curto(c) for c in classes]
    labels = np.arange(len(classes))
    unicas_cult = {c for c, g in pd.Series([separar_classe(x)[0] for x in classes]).value_counts().items() if g == 1}

    execs = descobrir_execucoes()

    # Verificar alinhamento do vetor y de teste entre todos os experimentos
    y_ref, _, _ = carregar_pred('saida_exp1_exp3/predicoes/exp1_resnet18_s42_teste.npz')
    for _, _, _, _, pref, _, _ in execs:
        yt, _, _ = carregar_pred(f'{pref}_teste.npz')
        assert np.array_equal(y_ref, yt), f'Desalinhamento em {pref}_teste.npz'
    print(f'[OK] Alinhamento exato confirmado nos {len(execs)} modelos ({len(y_ref)} imagens de teste).')

    # --- A1: Métricas por execução e tabela geral ---
    linhas_exec = []
    for exp_cod, grupo_nome, rede, sem, pref, hist_p, meta_p in execs:
        run_id = Path(pref).name
        meta = json.loads(Path(meta_p).read_text(encoding='utf-8'))
        conjs = ['val', 'teste', 'teste_neutro'] if exp_cod.startswith('exp2') else ['val', 'teste']
        for conj in conjs:
            y, _, probs = carregar_pred(f'{pref}_{conj}.npz')
            m = calcular_metricas(y, probs, labels)
            linha = {
                'run_id': run_id, 'exp': exp_cod, 'grupo': grupo_nome, 'rede': rede,
                'semente': sem, 'conjunto': conj,
                'epocas': meta['epocas_treinadas'], 'melhor_epoca': meta['melhor_epoca'],
                **m,
            }
            if conj == 'teste':
                inf, sup = ic_bootstrap_f1(y, probs)
                linha['f1_ic95_inf'], linha['f1_ic95_sup'] = inf, sup
            linhas_exec.append(linha)

    df_exec = pd.DataFrame(linhas_exec)
    df_exec.to_csv(OUT_TAB / 'A1_metricas_por_execucao.csv', index=False)

    def fmt_ms(s):
        return f'{s.mean():.4f} ± {s.std(ddof=1):.4f}' if len(s) > 1 else f'{s.mean():.4f}'

    grupos_ord = [
        ('exp1', 'ResNet-18 (do zero)'),
        ('exp1', 'InceptionV3 (do zero)'),
        ('exp2_sem', 'ResNet-18 (ImageNet, sem_troca)'),
        ('exp2_com', 'ResNet-18 (ImageNet, com_troca)'),
        ('exp2_sem', 'InceptionV3 (ImageNet, sem_troca)'),
        ('exp2_com', 'InceptionV3 (ImageNet, com_troca)'),
        ('exp3', 'FolhaNet (do zero)'),
        ('exp4', 'FolhaNet (Tiny ImageNet)'),
    ]
    linhas_tab1 = []
    for exp_cod, grp in grupos_ord:
        sub_v = df_exec[(df_exec.exp == exp_cod) & (df_exec.grupo == grp) & (df_exec.conjunto == 'val')]
        sub_t = df_exec[(df_exec.exp == exp_cod) & (df_exec.grupo == grp) & (df_exec.conjunto == 'teste')]
        s42 = sub_t[sub_t.semente == 42].iloc[0]
        linhas_tab1.append({
            'exp': exp_cod,
            'modelo': grp,
            'sementes': int(sub_t.semente.nunique()),
            'epocas_max': int(sub_t.epocas.max()),
            'f1_val': fmt_ms(sub_v.f1_macro),
            'acc_teste': fmt_ms(sub_t.acuracia),
            'precisao_teste': fmt_ms(sub_t.precisao_macro),
            'sensibilidade_teste': fmt_ms(sub_t.sensibilidade_macro),
            'f1_teste': fmt_ms(sub_t.f1_macro),
            'auc_teste': f'{sub_t.auc_macro.mean():.5f}',
            'ic95_f1_s42': f'[{s42.f1_ic95_inf:.4f}; {s42.f1_ic95_sup:.4f}]',
            'f1_teste_mean': float(sub_t.f1_macro.mean()),
            'f1_val_mean': float(sub_v.f1_macro.mean()),
        })
    df_tab1 = pd.DataFrame(linhas_tab1)
    df_tab1.to_csv(OUT_TAB / 'A1_tabela_geral_por_rede.csv', index=False)
    print('\n--- A1 Geral (50% treino, RTX 4050) ---')
    print(df_tab1[['exp', 'modelo', 'sementes', 'f1_val', 'acc_teste', 'f1_teste', 'auc_teste', 'ic95_f1_s42']].to_string(index=False))

    # --- A2: McNemar Pareado + Comparação em Épocas 3 e 10 ---
    pares = [
        ('Exp.3 FolhaNet (s42)', 'saida_exp1_exp3/predicoes/exp3_folhanet_s42_teste.npz',
         'Exp.4 FolhaNet Tiny (s42)', 'saida_exp4/predicoes/exp4_folhanet_s42_teste.npz'),
        ('Exp.1 ResNet-18 (s42)', 'saida_exp1_exp3/predicoes/exp1_resnet18_s42_teste.npz',
         'Exp.3 FolhaNet (s42)', 'saida_exp1_exp3/predicoes/exp3_folhanet_s42_teste.npz'),
        ('Exp.1 ResNet-18 (s42, 30ep)', 'saida_exp1_exp3/predicoes/exp1_resnet18_s42_teste.npz',
         'Exp.2 ResNet-18 sem_troca (s42, 10ep)', 'saida_exp2/predicoes/exp2_sem_troca_resnet18_s42_teste.npz'),
        ('Exp.1 InceptionV3 (s42, 30ep)', 'saida_exp1_exp3/predicoes/exp1_inception_v3_s42_teste.npz',
         'Exp.2 InceptionV3 sem_troca (s42, 10ep)', 'saida_exp2/predicoes/exp2_sem_troca_inception_v3_s42_teste.npz'),
        ('Exp.2 ResNet-18 sem_troca (s42, teste)', 'saida_exp2/predicoes/exp2_sem_troca_resnet18_s42_teste.npz',
         'Exp.2 ResNet-18 com_troca (s42, teste)', 'saida_exp2/predicoes/exp2_com_troca_resnet18_s42_teste.npz'),
        ('Exp.2 ResNet-18 sem_troca (s42, neutro)', 'saida_exp2/predicoes/exp2_sem_troca_resnet18_s42_teste_neutro.npz',
         'Exp.2 ResNet-18 com_troca (s42, neutro)', 'saida_exp2/predicoes/exp2_com_troca_resnet18_s42_teste_neutro.npz'),
        ('Exp.2 InceptionV3 sem_troca (s42, teste)', 'saida_exp2/predicoes/exp2_sem_troca_inception_v3_s42_teste.npz',
         'Exp.2 InceptionV3 com_troca (s42, teste)', 'saida_exp2/predicoes/exp2_com_troca_inception_v3_s42_teste.npz'),
        ('Exp.2 InceptionV3 sem_troca (s42, neutro)', 'saida_exp2/predicoes/exp2_sem_troca_inception_v3_s42_teste_neutro.npz',
         'Exp.2 InceptionV3 com_troca (s42, neutro)', 'saida_exp2/predicoes/exp2_com_troca_inception_v3_s42_teste_neutro.npz'),
        ('Exp.2 ResNet-18 com_troca (s42)', 'saida_exp2/predicoes/exp2_com_troca_resnet18_s42_teste.npz',
         'Exp.4 FolhaNet Tiny (s42)', 'saida_exp4/predicoes/exp4_folhanet_s42_teste.npz'),
    ]
    df_mc = pd.DataFrame([rodar_mcnemar(*p) for p in pares])
    df_mc.to_csv(OUT_TAB / 'A2_mcnemar_consolidado.csv', index=False)
    print('\n--- A2 McNemar Pareado ---')
    print(df_mc[['comparacao', 'A_certo_B_errado_b', 'A_errado_B_certo_c', 'p_valor', 'significativo_5pct']].to_string(index=False))

    # F1 de validação controlada nas épocas 3, 10 e 15
    linhas_ep = []
    for exp_cod, grupo_nome, rede, sem, pref, hist_p, meta_p in execs:
        dh = pd.read_csv(hist_p)
        ep3 = float(dh[dh.epoca == 3].f1_val.iloc[0]) if (dh.epoca == 3).any() else np.nan
        ep10 = float(dh[dh.epoca == 10].f1_val.iloc[0]) if (dh.epoca == 10).any() else np.nan
        ep15 = float(dh[dh.epoca == 15].f1_val.iloc[0]) if (dh.epoca == 15).any() else np.nan
        bi = dh.f1_val.idxmax()
        linhas_ep.append({
            'run_id': Path(pref).name, 'exp': exp_cod, 'grupo': grupo_nome, 'semente': sem,
            'f1_val_ep3': ep3, 'f1_val_ep10': ep10, 'f1_val_ep15': ep15,
            'melhor_f1_val': float(dh.loc[bi, 'f1_val']), 'melhor_epoca': int(dh.loc[bi, 'epoca']),
        })
    df_ep = pd.DataFrame(linhas_ep)
    df_ep.to_csv(OUT_TAB / 'A2_comparacao_epocas_3_10.csv', index=False)
    print('\n--- A2 Validação nas Épocas 3, 10 e 15 (média por grupo) ---')
    print(df_ep.groupby(['exp', 'grupo'])[['f1_val_ep3', 'f1_val_ep10', 'f1_val_ep15', 'melhor_f1_val', 'melhor_epoca']].mean().round(4).to_string())

    # Gráfico Exp. 2 fundo neutro
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    lbs = ['ResNet-18\n(3 sementes)', 'InceptionV3\n(1 semente)']
    x = np.arange(len(lbs))
    w = 0.19

    def stat2(rede, var, conj):
        ec = 'exp2_sem' if var == 'sem_troca' else 'exp2_com'
        s = df_exec[(df_exec.exp == ec) & (df_exec.rede == rede) & (df_exec.conjunto == conj)].f1_macro
        return float(s.mean()), float(s.std(ddof=1)) if len(s) > 1 else 0.0

    series = [
        ('sem_troca (teste original)', [stat2('resnet18', 'sem_troca', 'teste'), stat2('inception_v3', 'sem_troca', 'teste')], '#1f77b4'),
        ('sem_troca (teste neutro)',   [stat2('resnet18', 'sem_troca', 'teste_neutro'), stat2('inception_v3', 'sem_troca', 'teste_neutro')], '#ff7f0e'),
        ('com_troca (teste original)', [stat2('resnet18', 'com_troca', 'teste'), stat2('inception_v3', 'com_troca', 'teste')], '#2ca02c'),
        ('com_troca (teste neutro)',   [stat2('resnet18', 'com_troca', 'teste_neutro'), stat2('inception_v3', 'com_troca', 'teste_neutro')], '#9467bd'),
    ]
    for i, (nome, vals, cor) in enumerate(series):
        means = [v[0] for v in vals]
        stds = [v[1] for v in vals]
        bars = ax.bar(x + (i - 1.5) * w, means, w, yerr=stds, capsize=4, label=nome, color=cor)
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, m + 0.008, f'{m:.3f}', ha='center', va='bottom', fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(lbs)
    ax.set_ylim(0.65, 1.03)
    ax.set_ylabel('F1 macro no teste')
    ax.set_title('Exp. 2 (RTX 4050, 50% treino, 10 épocas): Dependência do fundo (original vs neutro)')
    ax.legend(loc='lower left', fontsize=8.5)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    fig.savefig(OUT_FIG / 'exp2_fundo_neutro_impacto.png', dpi=160)
    plt.close(fig)

    # --- A3: Custo na RTX 4050 + Benchmark unificado na mesma máquina ---
    df_bench = pd.read_csv(OUT_TAB / 'A3_benchmark_mesma_maquina.csv')
    mapa_rede = {'resnet18': 'ResNet-18', 'inception_v3': 'InceptionV3', 'folhanet': 'FolhaNet'}
    linhas_a3 = []
    for exp_cod, grp in grupos_ord:
        sub_execs = [e for e in execs if e[0] == exp_cod and e[1] == grp]
        rede_key = sub_execs[0][2]
        bm = df_bench[df_bench.rede == mapa_rede[rede_key]].iloc[0]
        tempos_ep = []
        tempos_tot_min = []
        mems_gb = []
        for _, _, _, _, _, hp, mp in sub_execs:
            meta = json.loads(Path(mp).read_text(encoding='utf-8'))
            if 'tempo_medio_epoca_s' in meta:
                tempos_ep.append(meta['tempo_medio_epoca_s'])
                tempos_tot_min.append(meta['tempo_total_min'])
                mems_gb.append(meta['mem_gpu_max_mb'] / 1024.0)
            else:
                # Exp. 2 json
                tempos_ep.append(meta['tempo_treino_min'] * 60.0 / meta['epocas_treinadas'])
                tempos_tot_min.append(meta['tempo_treino_min'])
                mems_gb.append(np.nan)
        f1_t = float(df_exec[(df_exec.exp == exp_cod) & (df_exec.grupo == grp) & (df_exec.conjunto == 'teste')].f1_macro.mean())
        linhas_a3.append({
            'exp': exp_cod, 'modelo': grp, 'parametros_M': float(bm.parametros_M), 'entrada': bm.entrada,
            'tempo_ep_s': float(np.mean(tempos_ep)), 'tempo_total_min': float(np.sum(tempos_tot_min)),
            'mem_gpu_treino_gb': float(np.nanmax(mems_gb)) if not all(np.isnan(mems_gb)) else np.nan,
            'gpu_lote100_fp16_s_1k': float(bm.gpu_lote100_fp16_s_1k),
            'cpu_lote1_fp32_s_1k': float(bm.cpu_lote1_fp32_s_1k),
            'f1_teste': f1_t,
        })
    df_a3 = pd.DataFrame(linhas_a3)
    df_a3.to_csv(OUT_TAB / 'A3_desempenho_custo_rtx4050.csv', index=False)
    print('\n--- A3 RTX 4050 + Mesma Máquina ---')
    print(df_a3.to_string(index=False))

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    cores_r = {'ResNet-18': '#1f77b4', 'InceptionV3': '#2ca02c', 'FolhaNet': '#c44e52'}
    for _, r in df_a3.iterrows():
        rk = 'ResNet-18' if 'ResNet' in r.modelo else ('InceptionV3' if 'Inception' in r.modelo else 'FolhaNet')
        lb = f'{r.exp.upper()} {r.modelo}'
        ax.scatter(r.gpu_lote100_fp16_s_1k, r.f1_teste, s=80 + 8 * r.parametros_M,
                   color=cores_r[rk], alpha=0.85, edgecolor='black')
        dy = 3 if 'sem_troca' in lb or 'EXP1' in lb or 'EXP3' in lb else -10
        ax.annotate(lb, (r.gpu_lote100_fp16_s_1k, r.f1_teste), textcoords='offset points', xytext=(8, dy), fontsize=8)
    ax.set_xscale('log')
    ax.set_xlabel('Latência GPU RTX 4050 em lote 100 FP16 (s / 1.000 imgs, escala log)')
    ax.set_ylabel('F1 macro no teste (8.143 imagens)')
    ax.set_title('A3 (mesma máquina RTX 4050, 50% treino): F1 macro vs Latência')
    ax.grid(True, which='both', alpha=0.25)
    plt.tight_layout()
    fig.savefig(OUT_FIG / 'A3_f1_vs_tempo_rtx4050.png', dpi=160)
    plt.close(fig)

    # --- A4: Melhor modelo por experimento pela F1 de validação ---
    melhores = []
    for exp_label, filtro in [
        ('Exp. 1', df_exec.exp == 'exp1'),
        ('Exp. 2', df_exec.exp.isin(['exp2_sem', 'exp2_com'])),
        ('Exp. 3', df_exec.exp == 'exp3'),
        ('Exp. 4', df_exec.exp == 'exp4'),
    ]:
        sub_v = df_exec[filtro & (df_exec.conjunto == 'val')]
        best_row = sub_v.loc[sub_v.f1_macro.idxmax()]
        run_id = best_row.run_id
        pref = next(e[4] for e in execs if Path(e[4]).name == run_id)
        test_row = df_exec[(df_exec.run_id == run_id) & (df_exec.conjunto == 'teste')].iloc[0]
        melhores.append({
            'experimento': exp_label, 'run_id': run_id, 'grupo': best_row.grupo,
            'f1_val': float(best_row.f1_macro), 'f1_teste': float(test_row.f1_macro),
            'acc_teste': float(test_row.acuracia), 'auc_teste': float(test_row.auc_macro),
            'pref': pref,
        })
    df_mel = pd.DataFrame(melhores)
    df_mel.to_csv(OUT_TAB / 'A4_melhores_modelos.csv', index=False)
    print('\n--- A4 Melhores modelos por F1 de validação ---')
    print(df_mel[['experimento', 'run_id', 'f1_val', 'f1_teste', 'acc_teste', 'auc_teste']].to_string(index=False))

    # Tabelas por classe (38 classes) + ROC por experimento
    tabelas_38 = {}
    for idx_m, row in df_mel.iterrows():
        exp_num = idx_m + 1
        y, preds, probs = carregar_pred(f"{row['pref']}_teste.npz")
        p_c, r_c, f_c, s_c = precision_recall_fscore_support(y, preds, labels=labels, zero_division=0)
        mcm = multilabel_confusion_matrix(y, preds, labels=labels)
        Y_bin = label_binarize(y, classes=labels)
        aucs_c = [float(roc_auc_score(Y_bin[:, c], probs[:, c])) for c in labels]
        df_c = pd.DataFrame({
            'classe': nomes_curtos,
            'cultura': [CULTURA_PT[separar_classe(c)[0]] for c in classes],
            'suporte': s_c,
            'VP': mcm[:, 1, 1], 'FP': mcm[:, 0, 1], 'FN': mcm[:, 1, 0], 'VN': mcm[:, 0, 0],
            'precisão': p_c, 'sensibilidade': r_c, 'F1': f_c, 'AUC': aucs_c,
        })
        df_c.to_csv(OUT_TAB / f'A4_por_classe_exp{exp_num}_melhor_teste.csv', index=False)
        tabelas_38[exp_num] = df_c

        # ROC plot amplo e legível
        fpr_mi, tpr_mi, _ = roc_curve(Y_bin.ravel(), probs.ravel())
        auc_mi = auc(fpr_mi, tpr_mi)
        grade = np.unique(np.concatenate([roc_curve(Y_bin[:, c], probs[:, c])[0] for c in labels]))
        tpr_ma = np.mean([np.interp(grade, roc_curve(Y_bin[:, c], probs[:, c])[0],
                                    roc_curve(Y_bin[:, c], probs[:, c])[1]) for c in labels], axis=0)
        auc_ma = auc(grade, tpr_ma)
        piores5 = np.argsort(aucs_c)[:5]

        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))
        clip = lambda v: np.clip(v, 1e-4, 1.0)
        axes[0].plot(fpr_mi, tpr_mi, lw=2, label=f'Micro (AUC={auc_mi:.5f})')
        axes[0].plot(grade, tpr_ma, lw=2, ls='--', label=f'Macro (AUC={auc_ma:.5f})')
        axes[0].plot([0, 1], [0, 1], 'k:', lw=0.8)
        axes[0].set_title('ROC Micro/Macro (linear)'); axes[0].set_xlabel('TFP'); axes[0].set_ylabel('Sensibilidade'); axes[0].legend(fontsize=8.5)

        axes[1].plot(clip(fpr_mi), tpr_mi, lw=2, label='Micro')
        axes[1].plot(clip(grade), tpr_ma, lw=2, ls='--', label='Macro')
        axes[1].set_xscale('log'); axes[1].plot([1e-4, 1], [1e-4, 1], 'k:', lw=0.8)
        axes[1].set_title('ROC (TFP em escala log)'); axes[1].set_xlabel('TFP (log)'); axes[1].legend(fontsize=8.5)

        for c in piores5:
            fc, tc, _ = roc_curve(Y_bin[:, c], probs[:, c])
            axes[2].plot(clip(fc), tc, lw=1.8, label=f'{nomes_curtos[c][:28]} ({aucs_c[c]:.4f})')
        axes[2].set_xscale('log'); axes[2].plot([1e-4, 1], [1e-4, 1], 'k:', lw=0.8)
        axes[2].set_title('5 piores classes por AUC (log)'); axes[2].set_xlabel('TFP (log)'); axes[2].legend(fontsize=7.5)
        fig.suptitle(f"Curvas ROC — {row['experimento']} ({row['run_id']}, teste)")
        plt.tight_layout()
        fig.savefig(OUT_FIG / f'roc_exp{exp_num}_melhor.png', dpi=150)
        plt.close(fig)

    # --- A5 & A6 para os 4 melhores modelos + modelo final global ---
    final_row = df_mel.loc[df_mel.f1_val.idxmax()]
    resumo_err_a5 = []
    resumo_a6_esp = []
    resumo_a6_cult = []
    top10_final = None

    for idx_m, row in df_mel.iterrows():
        y, preds, _ = carregar_pred(f"{row['pref']}_teste.npz")
        cm = confusion_matrix(y, preds, labels=labels)
        cm_off = cm.copy(); np.fill_diagonal(cm_off, 0)
        pares_err = []
        n_inter, n_mesma_ds, n_mesma_dd = 0, 0, 0
        for i in range(len(classes)):
            for j in range(len(classes)):
                cnt = int(cm_off[i, j])
                if cnt > 0:
                    ci, _ = separar_classe(classes[i])
                    cj, _ = separar_classe(classes[j])
                    if ci != cj:
                        tp = 'entre culturas'
                        n_inter += cnt
                    elif eh_sadia(classes[i]) or eh_sadia(classes[j]):
                        tp = 'mesma cultura: doença × sadia'
                        n_mesma_ds += cnt
                    else:
                        tp = 'mesma cultura: doença × doença'
                        n_mesma_dd += cnt
                    sup_i = int((y == i).sum())
                    pares_err.append({
                        'real': nomes_curtos[i], 'predita': nomes_curtos[j],
                        'n_erros': cnt, '% da classe real': 100.0 * cnt / sup_i, 'tipo': tp,
                    })
        df_p = pd.DataFrame(pares_err).sort_values('n_erros', ascending=False).reset_index(drop=True)
        tot_err = int(cm_off.sum())
        resumo_err_a5.append({
            'experimento': row['experimento'], 'run_id': row['run_id'],
            'total_erros': tot_err, 'entre_culturas': n_inter,
            'mesma_cultura_ds': n_mesma_ds, 'mesma_cultura_dd': n_mesma_dd,
        })

        # A6 espécie vs sintoma
        df_c = tabelas_38[idx_m + 1].copy()
        df_c['grupo_a6'] = [
            'classe única (espécie basta)' if separar_classe(classes[i])[0] in unicas_cult else 'várias condições (sintoma)'
            for i in range(len(classes))
        ]
        for grp_a6, sub in df_c.groupby('grupo_a6'):
            resumo_a6_esp.append({
                'experimento': row['experimento'], 'run_id': row['run_id'], 'grupo': grp_a6,
                'n_classes': len(sub), 'F1_media': float(sub.F1.mean()), 'AUC_media': float(sub.AUC.mean()),
            })
        # Multi-condition culture accuracy vs condition accuracy
        idx_multi = [i for i in range(len(classes)) if separar_classe(classes[i])[0] not in unicas_cult]
        mask_multi = np.isin(y, idx_multi)
        y_m, p_m = y[mask_multi], preds[mask_multi]
        cult_ok = sum(separar_classe(classes[yt])[0] == separar_classe(classes[yp])[0] for yt, yp in zip(y_m, p_m))
        cond_ok = int((y_m == p_m).sum())
        err_m = len(y_m) - cond_ok
        err_cult = len(y_m) - cult_ok
        resumo_a6_cult.append({
            'experimento': row['experimento'], 'run_id': row['run_id'], 'n_imgs_multi': int(len(y_m)),
            'erros_total_multi': err_m, 'erros_cultura': err_cult, 'erros_sintoma': err_m - err_cult,
            'acc_cultura': cult_ok / len(y_m), 'acc_condicao': cond_ok / len(y_m),
        })

        # Matriz de confusão & top10 se for o modelo final global
        if row['run_id'] == final_row['run_id']:
            top10_final = df_p.head(10)
            top10_final.to_csv(OUT_TAB / 'A5_top10_pares_confundidos_final.csv', index=False)

            cm_norm = confusion_matrix(y, preds, labels=labels, normalize='true')
            fig, ax = plt.subplots(figsize=(17, 14.5))
            anot = np.where(cm_norm >= 0.01, np.vectorize(lambda v: f'{v:.2f}'.lstrip('0') if v < 1 else '1')(cm_norm), '')
            im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
            for i in range(len(classes)):
                for j in range(len(classes)):
                    if anot[i, j]:
                        ax.text(j, i, anot[i, j], ha='center', va='center', fontsize=6.5,
                                color='white' if cm_norm[i, j] > 0.55 else 'black')
            ax.set_xticks(labels); ax.set_xticklabels(nomes_curtos, rotation=90, fontsize=7.5)
            ax.set_yticks(labels); ax.set_yticklabels(nomes_curtos, fontsize=7.5)
            ax.set_title(f"Matriz de Confusão Normalizada — Modelo Final Global ({row['run_id']}, {tot_err} erros em {len(y)})", fontsize=13)
            ax.set_xlabel('Classe Predita'); ax.set_ylabel('Classe Real')
            plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
            plt.tight_layout()
            fig.savefig(OUT_FIG / 'matriz_confusao_modelo_final.png', dpi=150)
            plt.close(fig)

            # Tipos de erro do modelo final
            s_tp = pd.Series({
                'Mesma cultura: doença × doença': n_mesma_dd,
                'Mesma cultura: doença × sadia': n_mesma_ds,
                'Entre culturas': n_inter,
            })
            fig, ax = plt.subplots(figsize=(9.5, 3.2))
            bars = ax.barh(s_tp.index, s_tp.values, color=['#4c72b0', '#dd8452', '#c44e52'])
            for bar, val in zip(bars, s_tp.values):
                ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                        f'{val} ({100.0 * val / max(1, tot_err):.1f}%)', va='center', fontsize=9)
            ax.set_xlim(0, max(1, s_tp.max()) * 1.25)
            ax.set_xlabel('Número de erros no teste'); ax.set_title(f"A5: Decomposição dos {tot_err} erros ({row['run_id']})")
            ax.grid(axis='x', alpha=0.3); plt.tight_layout()
            fig.savefig(OUT_FIG / 'tipos_de_erro_final.png', dpi=150)
            plt.close(fig)

    pd.DataFrame(resumo_err_a5).to_csv(OUT_TAB / 'A5_resumo_erros_4exps.csv', index=False)
    df_a6_esp = pd.DataFrame(resumo_a6_esp)
    df_a6_esp.to_csv(OUT_TAB / 'A6_especie_vs_sintoma.csv', index=False)
    df_a6_cult = pd.DataFrame(resumo_a6_cult)
    df_a6_cult.to_csv(OUT_TAB / 'A6_erros_cultura_vs_sintoma.csv', index=False)
    print('\n--- A5 Resumo Erros (4 melhores modelos) ---')
    print(pd.DataFrame(resumo_err_a5).to_string(index=False))
    print('\n--- A6 Espécie vs Sintoma ---')
    print(df_a6_esp.to_string(index=False))
    print('\n--- A6 Acurácia de Cultura vs Condição ---')
    print(df_a6_cult.to_string(index=False))

    # Gráfico A6 espécie vs sintoma
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    exps_u = df_mel.experimento.tolist()
    x = np.arange(len(exps_u)); w = 0.34
    v_uni = [float(df_a6_esp[(df_a6_esp.experimento == e) & (df_a6_esp.grupo.str.startswith('classe única'))].F1_media.iloc[0]) for e in exps_u]
    v_mul = [float(df_a6_esp[(df_a6_esp.experimento == e) & (df_a6_esp.grupo.str.startswith('várias'))].F1_media.iloc[0]) for e in exps_u]
    b1 = ax.bar(x - w / 2, v_uni, w, label='Classe única (5 culturas: espécie basta)', color='#2ca02c')
    b2 = ax.bar(x + w / 2, v_mul, w, label='Múltiplas condições (33 classes: sintoma)', color='#4c72b0')
    for b, v in list(zip(b1, v_uni)) + list(zip(b2, v_mul)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.001, f'{v:.4f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['experimento']}\n({r['run_id']})" for _, r in df_mel.iterrows()], fontsize=8)
    ax.set_ylim(0.92, 1.008); ax.set_ylabel('F1 média das classes no teste')
    ax.set_title('A6 (50% treino, RTX 4050): Espécie única vs Múltiplas condições')
    ax.legend(fontsize=8.5); ax.grid(axis='y', alpha=0.3); plt.tight_layout()
    fig.savefig(OUT_FIG / 'especie_vs_sintoma_4exps.png', dpi=150)
    plt.close(fig)

    # Curvas de aprendizado legíveis (Exp 1 e Exp 3/4)
    def plotar_curvas_par(lista_runs, titulo, out_name):
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
        for rid, lbl, cor, ls in lista_runs:
            hp = Path('saida_exp1_exp3/historicos' if not rid.startswith('exp4') else 'saida_exp4/historicos') / f'{rid}.csv'
            dh = pd.read_csv(hp)
            axes[0].plot(dh.epoca, dh.f1_val, color=cor, ls=ls, lw=2, label=lbl)
            axes[1].plot(dh.epoca, dh.perda_val, color=cor, ls=ls, lw=2, label=lbl)
        axes[0].set_title('F1 macro de validação por época'); axes[0].set_xlabel('Época'); axes[0].set_ylabel('F1 macro'); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8.5)
        axes[1].set_title('Perda de validação por época'); axes[1].set_xlabel('Época'); axes[1].set_ylabel('Perda (log)'); axes[1].set_yscale('log'); axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8.5)
        fig.suptitle(titulo); plt.tight_layout()
        fig.savefig(OUT_FIG / out_name, dpi=150)
        plt.close(fig)

    plotar_curvas_par([
        ('exp1_resnet18_s42', 'Exp. 1 ResNet-18 s42', '#1f77b4', '-'),
        ('exp1_resnet18_s43', 'Exp. 1 ResNet-18 s43', '#1f77b4', ':'),
        ('exp1_inception_v3_s42', 'Exp. 1 InceptionV3 s42', '#2ca02c', '-'),
    ], 'Exp. 1 (do zero, 50% treino, RTX 4050): Curvas de validação', 'curvas_exp1_autorais.png')

    plotar_curvas_par([
        ('exp3_folhanet_s42', 'Exp. 3 FolhaNet do zero (s42, LR=0,01)', '#c44e52', '-'),
        ('exp4_folhanet_s42', 'Exp. 4 FolhaNet Tiny (s42, LR=0,001)', '#4c72b0', '--'),
        ('exp4_folhanet_s43', 'Exp. 4 FolhaNet Tiny (s43, LR=0,001)', '#dd8452', '-.'),
    ], 'Exps. 3 e 4 (FolhaNet, 50% treino, RTX 4050): Curvas de validação', 'curvas_exp3_exp4_autorais.png')

    # Curvas Exp. 2
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for rid, lbl, cor, ls in [
        ('exp2_sem_troca_resnet18_s42', 'ResNet-18 s42 (sem troca)', '#1f77b4', '-'),
        ('exp2_com_troca_resnet18_s42', 'ResNet-18 s42 (com troca)', '#1f77b4', '--'),
        ('exp2_sem_troca_inception_v3_s42', 'InceptionV3 s42 (sem troca)', '#2ca02c', '-'),
        ('exp2_com_troca_inception_v3_s42', 'InceptionV3 s42 (com troca)', '#2ca02c', '--'),
    ]:
        h = pd.read_csv(f'saida_exp2/historicos/{rid}.csv')
        ax[0].plot(h.epoca, h.f1_val, color=cor, ls=ls, marker='o', ms=3, label=lbl)
        ax[1].plot(h.epoca, h.perda_val, color=cor, ls=ls, marker='o', ms=3, label=lbl)
    ax[0].set_title('Exp. 2: F1 macro de validação'); ax[0].set_xlabel('Época'); ax[0].set_ylabel('F1 macro')
    ax[1].set_title('Exp. 2: Perda de validação'); ax[1].set_xlabel('Época'); ax[1].set_ylabel('Perda (log)'); ax[1].set_yscale('log')
    for a in ax:
        a.grid(alpha=0.3); a.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(OUT_FIG / 'exp2_curvas_aprendizado.png', dpi=150)
    plt.close(fig)

    print(f'\n[OK] Consolidação 100% autoral concluída em {OUT_DIR}.')


if __name__ == '__main__':
    main()
