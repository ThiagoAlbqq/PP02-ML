# PP02 — Diagnóstico de Doenças Foliares com CNNs e Transferência de Aprendizado

Projeto Prático 02 da disciplina **RUS0310 — Aprendizado de Máquina** (UFC Campus de Russas, Prof. Alan Rocha), executado integralmente em GPU local (**NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB VRAM**).

## Equipe

- **Thiago Celestino de Albuquerque** — Matrícula: `569626`
- **Thiago Henrique Cardoso Dias da Silva** — Matrícula: `580851`
- **Yasmim Macedo Gonçalves** — Matrícula: `569888`
- **Eyrick Almeida Galvão** — Matrícula: `570391`

---

## Estrutura do Pacote

```text
.
├── README.md                           # Instruções de reprodução e organização do projeto
├── requirements.txt                    # Dependências Python
├── particao.csv                        # Partição estratificada oficial (70% treino / 15% val / 15% teste)
├── pp02_exp1_exp3.py                   # Template base dos Experimentos 1 e 3 (do zero)
├── rodar_exp3_e_avaliar_autorais.py    # Treino local Exp. 3 (FolhaNet) e avaliação congelada Exps. 1 e 3
├── preprocessamento.py                 # Segmentação clássica OpenCV/CIELAB e troca de fundo (Exp. 2)
├── Experimento2.py                     # Experimento 2 (ImageNet-1k sem_troca vs com_troca + teste_neutro)
├── Experimento4.py                     # Experimento 4 (FolhaNet pré-treinada Tiny ImageNet + ajuste fino)
├── consolidar_resultados.py            # Consolidação A1–A6, McNemar pareado e figuras em alta resolução
├── benchmark_a3_unificado.py           # Benchmark padronizado de inferência (A3) na mesma máquina
├── saida_exp1_exp3/                    # Históricos, resumo, teste_acessado.json dos Exps. 1 e 3 (RTX 4050)
├── saida_exp2/                         # Tabelas (.csv/.json), históricos e figuras do Exp. 2 (RTX 4050)
├── saida_exp4/                         # Tabelas (.csv/.json), históricos e figuras do Exp. 4 (RTX 4050)
└── saida_consolidada/                  # Tabelas A1–A6, McNemar, benchmark A3 e figuras finais do relatório
```

*(Observação: conforme a Seção 7.1 do enunciado, as bases de imagens e os arquivos de pesos `.pt` não acompanham este `.zip`.)*

---

## Instalação do Ambiente

Recomenda-se Python 3.10+ com suporte a CUDA (PyTorch). Para instalar as dependências em um único comando:

```bash
pip install -r requirements.txt
```

---

## Sementes Fixas e Configuração Experimental

- **Partição estratificada (`particao.csv`):** semente `42` (70% treino / 15% validação / 15% teste após remoção de 21 duplicatas exatas por MD5; subamostra estratificada de `FRACAO_TREINO = 0.5` = 19.000 imagens de treino nos 4 experimentos, 8.143 de validação e 8.143 de teste).
- **ResNet-18 (Exps. 1 e 2) e FolhaNet (Exp. 4):** sementes `42`, `43` e `44`.
- **InceptionV3 (Exps. 1 e 2) e FolhaNet (Exp. 3):** semente `42`.
- **Taxas de aprendizado fixas (não calibradas por busca):** `LR = 0.01` nos Exps. 1 e 3 (do zero); `LR = 0.001` nos Exps. 2 e 4 (ajuste fino; `BUSCAR_LR = False`).

---

## Como Obter as Bases de Dados e Reproduzir sem Retreinar

- **PlantVillage (`raw/color`, 38 classes):**  
  Repositório oficial: `https://github.com/spMohanty/PlantVillage-Dataset`  
  Os scripts fazem o download automático (via `git sparse-checkout` para `dados/PlantVillage-Dataset/raw/color`) caso a pasta local ainda não exista.

- **Tiny ImageNet-200 (Exp. 4):**  
  URL oficial: `http://cs231n.stanford.edu/tiny-imagenet-200.zip`  
  O script `Experimento4.py` baixa e extrai automaticamente em `dados/tiny-imagenet-200` na primeira execução.

- **Reprodução das tabelas e gráficos sem retreinar:** todas as tabelas `.csv`/`.json`, históricos de treino por época e figuras `.png` já acompanham este `.zip` nas pastas `saida_*`. Os checkpoints `.pt` locais da equipe (Exps. 1, 2, 3 e 4) foram mantidos fora do `.zip` conforme a Seção 7.1 e encontram-se arquivados com a equipe (podem ser disponibilizados para avaliação caso necessário).

---

## Execução (Um Comando por Etapa)

Execute a partir da raiz do projeto:

- **Experimento 1 (ResNet-18 e InceptionV3 do zero na RTX 4050):**
  ```bash
  python pp02_exp1_exp3.py
  ```

- **Experimento 3 (FolhaNet do zero) + avaliação congelada Exps. 1 e 3:**
  ```bash
  python rodar_exp3_e_avaliar_autorais.py
  ```

- **Experimento 2 (transferência ImageNet-1k sem e com troca de fundo):**
  ```bash
  python Experimento2.py
  ```

- **Experimento 4 (pré-treino da FolhaNet na Tiny ImageNet + ajuste fino):**
  ```bash
  python Experimento4.py
  ```

- **Demonstração ao vivo de classificação em imagem avulsa (Exp. 4):**
  ```bash
  python Experimento4.py --classificar caminho/para/folha.jpg
  ```

- **Benchmark padronizado de latência na mesma máquina (A3):**
  ```bash
  python benchmark_a3_unificado.py
  ```

- **Consolidação estatística A1–A6, McNemar pareado e figuras finais:**
  ```bash
  python consolidar_resultados.py
  ```
