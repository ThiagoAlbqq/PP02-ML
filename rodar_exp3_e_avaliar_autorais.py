# -*- coding: utf-8 -*-
"""rodar_exp3_e_avaliar_autorais.py - PP02 (RUS0310 / Aprendizado de Máquina)

Script autoral para:
  1. Reconstruir os históricos (.csv) dos checkpoints já treinados do Exp. 1
     na GPU local (RTX 4050).
  2. Treinar a FolhaNet do zero (Exp. 3, semente 42) na mesma subamostra (50%),
     partição (particao.csv) e configuração base (LR=0,01, 30 épocas, paciência 6).
  3. Avaliar todos os 5 checkpoints autorais congelados (Exp. 1 e Exp. 3) uma
     única vez em validação e teste, gerando predições (.npz) e teste_acessado.json.
"""

import io
import json
import math
import time
import random
import hashlib
import warnings
import queue
import threading
from pathlib import Path
from datetime import datetime, timezone
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import f1_score, accuracy_score

import torch
import torch.nn as nn
import torchvision
from torchvision import transforms as T

from Experimento4 import FolhaNet

warnings.filterwarnings('ignore', category=UserWarning)

SEMENTE_PARTICAO   = 42
SEMENTE_EXP3       = 42
FRACAO_TREINO      = 0.5
TAM_LOTE           = 64
MAX_EPOCAS         = 15
PACIENCIA          = 5
EPOCAS_AQUECIMENTO = 2
LR_ZERO            = 0.01
MOMENTO            = 0.9
DECAIMENTO_PESOS   = 5e-4
CORTE_GRAD         = 5.0
N_CLASSES          = 38

MEDIA_IMAGENET  = (0.485, 0.456, 0.406)
DESVIO_IMAGENET = (0.229, 0.224, 0.225)

DIR_DADOS = Path('dados/PlantVillage-Dataset/raw/color')
DIR_SAIDA = Path('saida_exp1_exp3')
DIR_CKPT  = DIR_SAIDA / 'checkpoints'
DIR_HIST  = DIR_SAIDA / 'historicos'
DIR_TAB   = DIR_SAIDA / 'tabelas'
DIR_PRED  = DIR_SAIDA / 'predicoes'
DIR_FIG   = DIR_SAIDA / 'figuras'

for d in (DIR_CKPT, DIR_HIST, DIR_TAB, DIR_PRED, DIR_FIG):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USAR_AMP = (DEVICE.type == 'cuda')
torch.backends.cudnn.benchmark = True


def definir_sementes(s):
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    np.random.seed(s)
    random.seed(s)


def sha256_arquivo(caminho):
    h = hashlib.sha256()
    with open(caminho, 'rb') as f:
        for bloco in iter(lambda: f.read(1 << 20), b''):
            h.update(bloco)
    return h.hexdigest()


def salvar_atomico(obj, destino):
    destino = Path(destino)
    tmp = destino.with_suffix(destino.suffix + '.tmp')
    torch.save(obj, tmp)
    tmp.replace(destino)


def criar_transformacoes(tam):
    norm = T.Normalize(MEDIA_IMAGENET, DESVIO_IMAGENET)
    treino = T.Compose([
        T.RandomResizedCrop(tam, scale=(0.75, 1.0), ratio=(0.9, 1.1), antialias=True),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomChoice([T.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
        T.ColorJitter(brightness=0.15, contrast=0.15),
        T.ToTensor(),
        norm,
    ])
    aval = T.Compose([
        T.Resize((tam, tam), antialias=True),
        T.ToTensor(),
        norm,
    ])
    return treino, aval


class MemFolhasDataset:
    """Dataset em RAM (bytes JPEG comprimidos) para evitar gargalo de disco no Windows."""
    def __init__(self, df, classe_para_idx, transformacao, cache_bytes=None):
        self.caminhos = [str(DIR_DADOS / a) for a in df.arquivo]
        self.rotulos = df.classe.map(classe_para_idx).to_numpy()
        self.transformacao = transformacao
        if cache_bytes is None:
            cache_bytes = {}
        self.bytes_list = []
        for c in self.caminhos:
            if c not in cache_bytes:
                cache_bytes[c] = Path(c).read_bytes()
            self.bytes_list.append(cache_bytes[c])

    def __len__(self):
        return len(self.bytes_list)

    def __getitem__(self, i):
        with Image.open(io.BytesIO(self.bytes_list[i])) as im:
            img = im.convert('RGB')
        return self.transformacao(img), int(self.rotulos[i])


_POOL = ThreadPoolExecutor(max_workers=8)


class FastThreadedLoader:
    def __init__(self, dataset, batch_size, shuffle=False, drop_last=False,
                 pin_memory=True, generator=None, prefetch_batches=6):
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
                it = iter(indices)
                while len(futs) < win_limit:
                    try:
                        futs.append(_POOL.submit(self.dataset.__getitem__, next(it)))
                    except StopIteration:
                        break
                while futs and not stop.is_set():
                    itens = []
                    for _ in range(self.batch_size):
                        if not futs:
                            break
                        itens.append(futs.popleft().result())
                        try:
                            futs.append(_POOL.submit(self.dataset.__getitem__, next(it)))
                        except StopIteration:
                            pass
                    xb = torch.stack([t[0] for t in itens])
                    yb = torch.tensor([t[1] for t in itens], dtype=torch.long)
                    if self.pin_memory:
                        xb = xb.pin_memory()
                        yb = yb.pin_memory()
                    while not stop.is_set():
                        try:
                            q.put((xb, yb), timeout=0.5)
                            break
                        except queue.Full:
                            continue
            except Exception as e:
                q.put(e)
            finally:
                while not stop.is_set():
                    try:
                        q.put(None, timeout=0.5)
                        break
                    except queue.Full:
                        continue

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


def reconstruir_historicos_exp1():
    runs = ['exp1_resnet18_s42', 'exp1_resnet18_s43', 'exp1_resnet18_s44', 'exp1_inception_v3_s42']
    resumos = []
    for run_id in runs:
        d = DIR_CKPT / run_id
        ck_ult = d / 'ultimo.pt'
        ck_conc = d / 'concluido.json'
        assert ck_ult.exists() and ck_conc.exists(), f'Checkpoint ausente: {run_id}'
        info = json.loads(ck_conc.read_text(encoding='utf-8'))
        resumos.append(info)
        obj = torch.load(ck_ult, map_location='cpu', weights_only=False)
        df_h = pd.DataFrame(obj['estado']['historico'])
        df_h.to_csv(DIR_HIST / f'{run_id}.csv', index=False)
        print(f'[OK] Histórico reconstruído: {run_id} ({len(df_h)} épocas, F1 val={info["melhor_f1_val"]:.4f})')
    return resumos


@torch.no_grad()
def avaliar_modelo(modelo, loader, criterio):
    modelo.eval()
    soma_perda, total = 0.0, 0
    probs_list, ys_list = [], []
    for xb, yb in loader:
        xb = xb.to(DEVICE, non_blocking=True, memory_format=torch.channels_last)
        yb = yb.to(DEVICE, non_blocking=True)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USAR_AMP):
            logits = modelo(xb)
            perda = criterio(logits, yb)
        soma_perda += float(perda.item()) * len(yb)
        total += len(yb)
        probs_list.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        ys_list.append(yb.cpu().numpy())
    probs = np.concatenate(probs_list, axis=0)
    ys = np.concatenate(ys_list, axis=0)
    preds = probs.argmax(1)
    return {
        'perda': soma_perda / max(1, total),
        'acuracia': float(accuracy_score(ys, preds)),
        'f1_macro': float(f1_score(ys, preds, average='macro', zero_division=0)),
        'probs': probs,
        'y': ys,
    }


def treinar_exp3_folhanet(df_treino, df_val, classe_para_idx, cache_bytes):
    run_id = f'exp3_folhanet_s{SEMENTE_EXP3}'
    dir_run = DIR_CKPT / run_id
    dir_run.mkdir(parents=True, exist_ok=True)
    arq_conc = dir_run / 'concluido.json'
    arq_ult  = dir_run / 'ultimo.pt'
    arq_mel  = dir_run / 'melhor.pt'

    if arq_conc.exists() and arq_mel.exists():
        info = json.loads(arq_conc.read_text(encoding='utf-8'))
        print(f'[OK] {run_id} já concluído (F1 val={info["melhor_f1_val"]:.4f}).')
        return info

    print(f'\n--- Treinando {run_id} (FolhaNet do zero, 50% treino, LR={LR_ZERO}, {DEVICE}) ---')
    definir_sementes(SEMENTE_EXP3)
    tf_tr, tf_av = criar_transformacoes(224)
    ds_tr = MemFolhasDataset(df_treino, classe_para_idx, tf_tr, cache_bytes)
    ds_val = MemFolhasDataset(df_val, classe_para_idx, tf_av, cache_bytes)

    gen = torch.Generator().manual_seed(SEMENTE_EXP3)
    loader_tr = FastThreadedLoader(ds_tr, TAM_LOTE, shuffle=True, drop_last=True, generator=gen)
    loader_val = FastThreadedLoader(ds_val, TAM_LOTE * 2, shuffle=False, drop_last=False)

    modelo = FolhaNet(n_classes=N_CLASSES).to(DEVICE, memory_format=torch.channels_last)
    criterio = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(modelo.parameters(), lr=LR_ZERO, momentum=MOMENTO,
                          nesterov=True, weight_decay=DECAIMENTO_PESOS)
    passos_totais = MAX_EPOCAS * len(loader_tr)
    passos_aq = max(1, min(EPOCAS_AQUECIMENTO * len(loader_tr), passos_totais - 1))

    def fator_lr(passo):
        if passo < passos_aq:
            return (passo + 1) / passos_aq
        prog = (passo - passos_aq) / max(1, passos_totais - passos_aq)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    esc = torch.optim.lr_scheduler.LambdaLR(opt, fator_lr)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=USAR_AMP)

    estado = {'epoca': 0, 'historico': [], 'melhor_f1': -1.0, 'melhor_epoca': 0, 'sem_melhora': 0}
    if arq_ult.exists():
        ck = torch.load(arq_ult, map_location=DEVICE, weights_only=False)
        modelo.load_state_dict(ck['modelo'])
        opt.load_state_dict(ck['otimizador'])
        scaler.load_state_dict(ck['scaler'])
        estado = ck['estado']
        passo_atual = estado['epoca'] * len(loader_tr)
        esc.last_epoch = passo_atual
        fator_atual = fator_lr(passo_atual)
        for pg in opt.param_groups:
            pg['lr'] = LR_ZERO * fator_atual
        print(f'Retomando da época {estado["epoca"]} (melhor F1={estado["melhor_f1"]:.4f}, lr={opt.param_groups[0]["lr"]:.5f})')

    for epoca in range(estado['epoca'] + 1, MAX_EPOCAS + 1):
        if estado['sem_melhora'] >= PACIENCIA:
            break
        gen.manual_seed(SEMENTE_EXP3 * 1000 + epoca)
        torch.manual_seed(SEMENTE_EXP3 * 1000 + epoca)
        if DEVICE.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()

        t0 = time.time()
        modelo.train()
        soma_p, acertos, n = 0.0, 0, 0
        for xb, yb in loader_tr:
            xb = xb.to(DEVICE, non_blocking=True, memory_format=torch.channels_last)
            yb = yb.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USAR_AMP):
                logits = modelo(xb)
                perda = criterio(logits, yb)
            scaler.scale(perda).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(modelo.parameters(), CORTE_GRAD)
            scaler.step(opt)
            scaler.update()
            esc.step()
            soma_p += float(perda.item()) * len(yb)
            acertos += int((logits.argmax(1) == yb).sum().item())
            n += len(yb)
        t_tr = time.time() - t0

        t0v = time.time()
        val = avaliar_modelo(modelo, loader_val, criterio)
        t_val = time.time() - t0v
        mem = torch.cuda.max_memory_allocated() / (1024 ** 2) if DEVICE.type == 'cuda' else 0.0

        estado['historico'].append({
            'epoca': epoca, 'lr': opt.param_groups[0]['lr'],
            'perda_treino': soma_p / max(1, n), 'acc_treino': acertos / max(1, n),
            'perda_val': val['perda'], 'acc_val': val['acuracia'], 'f1_val': val['f1_macro'],
            'tempo_treino_s': t_tr, 'tempo_val_s': t_val, 'mem_gpu_mb': mem,
        })

        melhorou = val['f1_macro'] > estado['melhor_f1']
        if melhorou:
            estado.update(melhor_f1=val['f1_macro'], melhor_epoca=epoca, sem_melhora=0)
            salvar_atomico(modelo.state_dict(), arq_mel)
        else:
            estado['sem_melhora'] += 1
        estado['epoca'] = epoca

        salvar_atomico({
            'modelo': modelo.state_dict(), 'otimizador': opt.state_dict(),
            'escalonador': esc.state_dict(), 'scaler': scaler.state_dict(),
            'estado': estado,
        }, arq_ult)
        pd.DataFrame(estado['historico']).to_csv(DIR_HIST / f'{run_id}.csv', index=False)

        print(f'época {epoca:2d}/{MAX_EPOCAS} | tr {soma_p/max(1,n):.4f} acc {acertos/max(1,n):.4f} | '
              f'val {val["perda"]:.4f} F1 {val["f1_macro"]:.4f}{" *" if melhorou else ""} | '
              f'{t_tr:.1f}s+{t_val:.1f}s | {mem/1024:.2f} GB', flush=True)

        if estado['sem_melhora'] >= PACIENCIA:
            print(f'Parada antecipada na época {epoca}.')
            break

    h = estado['historico']
    resumo = {
        'run_id': run_id,
        'experimento': 'exp3',
        'rede': 'folhanet',
        'semente': SEMENTE_EXP3,
        'lr': LR_ZERO,
        'melhor_epoca': estado['melhor_epoca'],
        'melhor_f1_val': estado['melhor_f1'],
        'epocas_treinadas': len(h),
        'parada': 'antecipada' if len(h) < MAX_EPOCAS else 'orçamento',
        'tempo_medio_epoca_s': float(np.mean([e['tempo_treino_s'] + e['tempo_val_s'] for e in h])),
        'tempo_total_min': float(sum(e['tempo_treino_s'] + e['tempo_val_s'] for e in h) / 60.0),
        'mem_gpu_max_mb': float(max(e['mem_gpu_mb'] for e in h)),
        'n_parametros': int(sum(p.numel() for p in modelo.parameters() if p.requires_grad)),
        'gpu': torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU',
    }
    arq_conc.write_text(json.dumps(resumo, indent=2), encoding='utf-8')
    print(f'[OK] {run_id} finalizado: F1 val={resumo["melhor_f1_val"]:.4f} em {resumo["tempo_total_min"]:.1f} min')
    return resumo


def instanciar_para_avaliacao(rede):
    if rede == 'resnet18':
        m = torchvision.models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, N_CLASSES)
        return m, 224
    if rede == 'inception_v3':
        m = torchvision.models.inception_v3(weights=None, aux_logits=True, init_weights=False)
        m.AuxLogits.fc = nn.Linear(m.AuxLogits.fc.in_features, N_CLASSES)
        m.fc = nn.Linear(m.fc.in_features, N_CLASSES)
        return m, 299
    if rede == 'folhanet':
        return FolhaNet(n_classes=N_CLASSES), 224
    raise ValueError(rede)


def avaliar_todos_checkpoints(resumos, df_val, df_teste, classe_para_idx, cache_bytes):
    print('\n--- Avaliando os 5 checkpoints autorais congelados em validação e teste ---')
    criterio = nn.CrossEntropyLoss()
    loaders = {}
    for tam in (224, 299):
        _, tf_av = criar_transformacoes(tam)
        loaders[(tam, 'val')] = FastThreadedLoader(
            MemFolhasDataset(df_val, classe_para_idx, tf_av, cache_bytes),
            batch_size=128, shuffle=False, drop_last=False)
        loaders[(tam, 'teste')] = FastThreadedLoader(
            MemFolhasDataset(df_teste, classe_para_idx, tf_av, cache_bytes),
            batch_size=128, shuffle=False, drop_last=False)

    registro = {
        'protocolo': 'Bloco local RTX 4050 (FRACAO_TREINO=0.5); checkpoints congelados antes da avaliação do teste',
        'primeiro_acesso_utc': datetime.now(timezone.utc).isoformat(),
        'n_val': len(df_val),
        'n_teste': len(df_teste),
        'modelos': {},
    }

    for r in resumos:
        run_id = r['run_id']
        ckpt_mel = DIR_CKPT / run_id / 'melhor.pt'
        modelo, tam = instanciar_para_avaliacao(r['rede'])
        modelo.load_state_dict(torch.load(ckpt_mel, map_location=DEVICE, weights_only=False))
        modelo = modelo.to(DEVICE, memory_format=torch.channels_last)

        res_v = avaliar_modelo(modelo, loaders[(tam, 'val')], criterio)
        res_t = avaliar_modelo(modelo, loaders[(tam, 'teste')], criterio)
        np.savez_compressed(DIR_PRED / f'{run_id}_val.npz', probs=res_v['probs'], y=res_v['y'])
        np.savez_compressed(DIR_PRED / f'{run_id}_teste.npz', probs=res_t['probs'], y=res_t['y'])

        registro['modelos'][run_id] = {
            'ckpt_sha256': sha256_arquivo(ckpt_mel),
            'melhor_epoca': r['melhor_epoca'],
            'f1_val': round(res_v['f1_macro'], 6),
            'f1_teste': round(res_t['f1_macro'], 6),
            'acc_teste': round(res_t['acuracia'], 6),
        }
        print(f'  {run_id:24s} | val F1={res_v["f1_macro"]:.4f} | teste F1={res_t["f1_macro"]:.4f} (acc={res_t["acuracia"]:.4f})')

    (DIR_SAIDA / 'teste_acessado.json').write_text(json.dumps(registro, indent=2), encoding='utf-8')
    df_res = pd.DataFrame(resumos)
    df_res.to_csv(DIR_TAB / 'resumo_treinamento.csv', index=False)
    print(f'[OK] Predições, teste_acessado.json e resumo_treinamento.csv salvos em {DIR_SAIDA}.')


def main():
    resumos_exp1 = reconstruir_historicos_exp1()

    part = pd.read_csv('particao.csv')
    classes = sorted(part.classe.unique())
    classe_para_idx = {c: i for i, c in enumerate(classes)}
    df_tr_100 = part[part.conjunto == 'treino'].reset_index(drop=True)
    df_treino = (df_tr_100.groupby('classe', group_keys=False)
                 .sample(frac=FRACAO_TREINO, random_state=SEMENTE_PARTICAO).reset_index(drop=True))
    df_val = part[part.conjunto == 'val'].reset_index(drop=True)
    df_teste = part[part.conjunto == 'teste'].reset_index(drop=True)

    print(f'Partição: treino={len(df_treino)} (50%) | val={len(df_val)} | teste={len(df_teste)}')
    t0_cache = time.time()
    cache_bytes = {}
    for col_df in (df_treino, df_val, df_teste):
        for rel in col_df.arquivo:
            full = str(DIR_DADOS / rel)
            if full not in cache_bytes:
                cache_bytes[full] = Path(full).read_bytes()
    print(f'[OK] {len(cache_bytes)} imagens pré-carregadas em RAM em {time.time() - t0_cache:.1f}s')

    resumo_exp3 = treinar_exp3_folhanet(df_treino, df_val, classe_para_idx, cache_bytes)
    todos_resumos = resumos_exp1 + [resumo_exp3]
    avaliar_todos_checkpoints(todos_resumos, df_val, df_teste, classe_para_idx, cache_bytes)


if __name__ == '__main__':
    main()
