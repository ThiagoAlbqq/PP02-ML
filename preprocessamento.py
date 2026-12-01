"""
Pré-processamento e aumento de dados para o PlantVillage (Exp. 2).

Ideia central
-------------
O PlantVillage tem fundo de bancada correlacionado com a classe (mesma sessão de fotos -> mesmo fundo).
Um modelo pode "colar" nessa pista. Aqui:
  1. segmentamos a folha UMA vez (máscaras em disco);
  2. no TREINO, trocamos o fundo aleatoriamente (fundo vira ruído sem relação com a classe);
  3. na AVALIAÇÃO, medimos com fundo original (métrica principal) e com fundo neutro (diagnóstico:
     a queda entre os dois mede o quanto o modelo dependia do fundo).

PESOS PRÉ-TREINADOS: o enunciado só admite os pesos oficiais da ImageNet-1k, e apenas nas três redes do Exp. 2.
Por isso a segmentação é 100% CLÁSSICA (OpenCV, sem nenhum peso aprendido): a versão anterior usava a U²-Net
(rembg/ONNX), que é um modelo de terceiros fora da ImageNet-1k e foi removida.

Segmentação = UNIÃO de duas máscaras clássicas, com porta de qualidade:
  - distância de cor ao fundo (CIELAB), com o fundo estimado pela moldura da imagem: pega lesões claras e
    necróticas que diferem do fundo mesmo sem saturação;
  - saturação + Otsu: pega o tecido verde/colorido, mesmo se o fundo da moldura estiver contaminado;
  - nos casos normais os erros de cada método são quase sempre FALTA de tecido, então a união é a escolha segura;
  - se a moldura não é um fundo uniforme (folha encosta na borda: close-up) ou a máscara é implausível, quase
    não há fundo visível: a máscara não ajudaria e só arriscaria apagar tecido -> a imagem fica SEM máscara
    (nunca apagamos tecido na dúvida).
Limiares abaixo são heurísticas NÃO calibradas contra anotação manual: confira a figura 04_troca_de_fundo.
"""
import re
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

try:
    from torch.utils.data import Dataset
except ImportError:      # permite testar a parte de imagem sem PyTorch
    Dataset = object

MEDIA_IMAGENET_RGB = (124, 116, 104)   # (0.485, 0.456, 0.406) * 255 -> vira ~0 após normalizar

VERSAO_SEGMENTACAO = 'classica_v1'   # muda quando a segmentação muda: invalida máscaras antigas (ex.: da U²-Net)

AREA_MIN_DIST = 0.15    # abaixo disso a distância ao fundo "não achou a folha"
AREA_MAX = 0.95         # máscara quase cheia = não separou nada
FRAC_FUNDO_MIN = 0.50   # fração mínima da moldura que precisa ser fundo uniforme (senão: close-up)
TOL_FUNDO = 18.0        # distância Lab até a cor mediana da moldura para ainda contar como fundo
DIST_MIN = 14.0         # distância Lab mínima para um pixel ser folha (evita ruído com folha minúscula)
DIST_MAX = 120.0        # escala da distância para o limiar de Otsu (uint8)


# =====================================================================
# 1. Segmentação
# =====================================================================
def _limpar(m, min_rel=0.10, min_abs=0.005, dilatar=1):
    """Mantém componentes grandes (folha composta), fecha e preenche buracos, dilata 1 px
    (1 px protege lesões na borda sem deixar um aro grosso do fundo original)."""
    m = (m > 0).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return np.zeros_like(m)
    areas = [cv2.contourArea(c) for c in cs]
    manter = [c for c, a in zip(cs, areas) if a >= min_rel * max(areas) and a >= min_abs * m.size]
    out = np.zeros_like(m)
    cv2.drawContours(out, manter, -1, 255, thickness=cv2.FILLED)
    if dilatar:
        out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilatar + 1,) * 2))
    return out


def _tirar_preto_da_borda(m, rgb, limite=20):
    """Regiões pretas (preenchimento/recorte nativo de parte do PlantVillage) ligadas à borda são fundo,
    nunca tecido: saem da máscara. Sem isso o preto nativo, que é pista de classe, sobreviveria à troca."""
    preto = (rgb.max(axis=2) < limite).astype(np.uint8)
    preto = cv2.morphologyEx(preto, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, rot = cv2.connectedComponents(preto)
    borda = np.unique(np.concatenate([rot[0], rot[-1], rot[:, 0], rot[:, -1]]))
    for r in borda[borda > 0]:
        m[rot == r] = 0
    return m


def _mascara_saturacao(rgb):
    sat = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1], (5, 5), 0)
    _, m = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return _limpar(m)


def _mascara_distancia_fundo(rgb):
    """Máscara por distância de cor (CIELAB) ao fundo, estimado como a cor mediana da MOLDURA da imagem
    (ignorando o preto nativo do PlantVillage). Devolve (máscara 0/255, fração da moldura que é fundo).
    Pixels distantes do fundo = folha, inclusive lesões claras que a saturação perderia."""
    h, w = rgb.shape[:2]
    b = max(4, int(0.03 * min(h, w)))
    suave = cv2.GaussianBlur(rgb, (5, 5), 0)
    lab = cv2.cvtColor(suave, cv2.COLOR_RGB2LAB).astype(np.float32)
    mold = np.zeros((h, w), bool)
    mold[:b], mold[-b:], mold[:, :b], mold[:, -b:] = True, True, True, True
    mold &= suave.max(axis=2) >= 20                      # preto de preenchimento não é cor de fundo
    if mold.sum() < 0.30 * (2 * b * (h + w)):             # moldura quase toda preta: estimativa inviável
        return np.zeros((h, w), np.uint8), 0.0
    ref = np.median(lab[mold], axis=0)
    frac_fundo = float((np.linalg.norm(lab[mold] - ref, axis=1) < TOL_FUNDO).mean())
    d = np.linalg.norm(lab - ref, axis=2)
    d8 = np.clip(d * (255.0 / DIST_MAX), 0, 255).astype(np.uint8)
    t_otsu, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    limiar = max(float(t_otsu), DIST_MIN * 255.0 / DIST_MAX)
    m = (d8 > limiar).astype(np.uint8) * 255
    return _limpar(m), frac_fundo


def segmentar_folha(rgb):
    """Devolve (máscara 0/255, info). status: ok | sem_segmentacao.
    Em 'sem_segmentacao' (close-up, moldura não uniforme ou máscara implausível) a máscara é toda branca:
    imagem intacta."""
    md, frac_fundo = _mascara_distancia_fundo(rgb)
    ms = _mascara_saturacao(rgb)
    ad, asat = (md > 0).mean(), (ms > 0).mean()
    uniao = _tirar_preto_da_borda(cv2.bitwise_or(md, ms), rgb)
    area = (uniao > 0).mean()
    inter, un = ((md > 0) & (ms > 0)).sum(), max(((md > 0) | (ms > 0)).sum(), 1)

    if frac_fundo < FRAC_FUNDO_MIN or ad < AREA_MIN_DIST or area > AREA_MAX:
        status, uniao, area = 'sem_segmentacao', np.full_like(md, 255), 1.0
    else:
        status = 'ok'

    # cor mediana do fundo (para o banco de fundos); só onde sobrou fundo suficiente
    bg = cv2.erode(255 - uniao, np.ones((9, 9), np.uint8)) > 0
    if status != 'sem_segmentacao' and bg.mean() > 0.02:
        r, g, b = (float(np.median(rgb[:, :, c][bg])) for c in range(3))
    else:
        r = g = b = np.nan
    info = dict(status=status, area=float(area), area_dist=float(ad), area_sat=float(asat),
                iou=float(inter / un), frac_fundo=float(frac_fundo), bg_r=r, bg_g=g, bg_b=b)
    return uniao, info


def caminho_mascara(arquivo, dir_masks):
    """Cópias de cor (color_aug/..._cor0.jpg) reaproveitam a máscara da imagem original."""
    p = Path(str(arquivo).replace('../color_aug/', '').replace('color_aug/', ''))
    p = p.with_name(re.sub(r'_cor\d+$', '', p.stem) + '.png')
    return Path(dir_masks) / p


def gerar_mascaras(df, dir_dados, dir_masks, csv_saida=None, n_threads=6, lote=500):
    """Segmenta cada imagem uma única vez e grava máscara PNG + CSV de controle de qualidade.
    n_threads sobrepõe leitura, segmentação (OpenCV, libera o GIL) e gravação.
    Retomável: o CSV é salvo a cada `lote` imagens e o que já foi feito é pulado."""
    dir_masks = Path(dir_masks)
    csv_saida = Path(csv_saida or dir_masks / 'controle_mascaras.csv')
    dir_masks.mkdir(parents=True, exist_ok=True)
    feitos = pd.read_csv(csv_saida) if csv_saida.exists() else pd.DataFrame(columns=['arquivo'])
    pendentes = list(df[~df.arquivo.isin(set(feitos.arquivo))].arquivo)
    linhas = []

    def _um(a):
        rgb = np.array(Image.open(Path(dir_dados) / a).convert('RGB'))
        m, info = segmentar_folha(rgb)
        destino = caminho_mascara(a, dir_masks)
        destino.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(m).save(destino)
        return {'arquivo': a, **info}

    def _salvar():
        pd.concat([feitos, pd.DataFrame(linhas)], ignore_index=True).to_csv(csv_saida, index=False)

    barra = tqdm(total=len(pendentes), desc='Máscaras')
    with ThreadPoolExecutor(n_threads) as ex:
        for ini in range(0, len(pendentes), lote):
            for r in ex.map(_um, pendentes[ini:ini + lote]):
                linhas.append(r)
                barra.update(1)
            _salvar()                 # ponto de retomada
    barra.close()
    out = pd.concat([feitos, pd.DataFrame(linhas)], ignore_index=True)
    out.to_csv(csv_saida, index=False)
    print(out.status.value_counts().to_string())
    return out


# =====================================================================
# 2. Composição de fundo
# =====================================================================
def montar_fundo(tam, cor, rng, gradiente=0.10, ruido=4.0):
    """Fundo plausível: cor sólida + gradiente linear suave + ruído fino (imita bancada iluminada)."""
    h, w = tam
    bg = np.empty((h, w, 3), np.float32)
    bg[:] = np.array(cor, np.float32)
    ang = rng.uniform(0, 2 * np.pi)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    g = (np.cos(ang) * (x / w - 0.5) + np.sin(ang) * (y / h - 0.5)) * 2
    bg += (g * rng.uniform(-gradiente, gradiente) * 255)[..., None]
    bg += rng.normal(0, ruido, bg.shape).astype(np.float32)
    return np.clip(bg, 0, 255)


def compor(img, mascara, fundo, suavizar=1.2):
    """Cola a folha sobre o fundo com borda suave (alfa = máscara levemente borrada)."""
    a = cv2.GaussianBlur(np.asarray(mascara, np.float32) / 255.0, (0, 0), suavizar)[..., None]
    out = a * np.asarray(img, np.float32) + (1 - a) * fundo
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


# =====================================================================
# 3. Dataset
# =====================================================================
class FolhasDataset(Dataset):
    """
    modo_fundo (avaliação e treino sem troca):
        'original' -> imagem como está
        'neutro'   -> fundo = média ImageNet (vira ~0 após normalizar); diagnóstico de dependência do fundo
    p_trocar (só treino): probabilidade de trocar o fundo por uma cor do banco (cor de fundo de OUTRA imagem
        do treino, qualquer classe) + gradiente + ruído. Quebra a relação fundo <-> classe.
    Imagens 'sem_segmentacao' nunca são alteradas.
    """
    def __init__(self, dados, transformacao, dir_dados, dir_masks=None, modo_fundo='original',
                 p_trocar=0.0, banco_cores=None):
        self.caminhos = [Path(dir_dados) / a for a in dados.arquivo]
        self.arquivos = list(dados.arquivo)
        self.rotulos = dados.y.to_numpy()
        self.tf = transformacao
        self.dir_masks, self.modo_fundo, self.p_trocar = dir_masks, modo_fundo, p_trocar
        self.banco = None if banco_cores is None else np.asarray(banco_cores, np.float32)
        if (modo_fundo != 'original' or p_trocar > 0) and dir_masks is None:
            raise ValueError('dir_masks é obrigatório quando o fundo é alterado')
        if p_trocar > 0 and (self.banco is None or len(self.banco) == 0):
            raise ValueError('p_trocar > 0 exige banco_cores')

    def __len__(self):
        return len(self.caminhos)

    def __getitem__(self, i):
        img = Image.open(self.caminhos[i]).convert('RGB')
        trocar = self.p_trocar > 0 and random.random() < self.p_trocar
        if self.modo_fundo != 'original' or trocar:
            pm = caminho_mascara(self.arquivos[i], self.dir_masks)
            if not pm.exists():
                # fundo neutro (avaliação) exige máscara: senão a medida ficaria misturada
                if self.modo_fundo != 'original':
                    raise FileNotFoundError(f'sem máscara para {self.arquivos[i]}')
                # troca de fundo (treino): sem máscara a imagem fica intacta (cobertura menor, sem erro)
            else:
                m = Image.open(pm).convert('L')
                if m.size != img.size:
                    m = m.resize(img.size, Image.NEAREST)
                if (np.asarray(m) < 255).any():      # máscara toda branca = sem segmentação -> intacta
                    if trocar:
                        cor = self.banco[np.random.randint(len(self.banco))]
                        fundo = montar_fundo(img.size[::-1], cor, np.random.RandomState(random.getrandbits(31)))
                    else:
                        fundo = np.empty((img.size[1], img.size[0], 3), np.float32)
                        fundo[:] = MEDIA_IMAGENET_RGB
                    img = compor(img, m, fundo)
        return self.tf(img), int(self.rotulos[i])


def banco_de_cores(controle, arquivos_treino):
    """Cores de fundo APENAS das imagens de treino (o teste não influencia nada)."""
    c = controle[controle.arquivo.isin(set(arquivos_treino))].dropna(subset=['bg_r'])
    return c[['bg_r', 'bg_g', 'bg_b']].to_numpy()