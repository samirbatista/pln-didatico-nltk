# Pipeline Didático de PLN com NLTK

Aplicação para **observar** o funcionamento dos fundamentos de Processamento de
Linguagem Natural aplicados ao português, usando a biblioteca NLTK. Implementa
os seis módulos descritos em [`planejamento.md`](planejamento.md).

Toda a stack roda em Docker — os corpora do NLTK vêm embutidos na imagem, então
depois do `build` nada mais toca a rede.

```
┌─ Módulo 1 ── Setup ──────────► download e verificação de corpora
├─ Módulo 2 ── Pré-processamento ► sent_tokenize · word_tokenize · RegexpTokenizer
├─ Módulo 3 ── Normalização ─────► stopwords · RSLPStemmer
├─ Módulo 4 ── Análise lexical ──► FreqDist · concordance · similar · collocations
├─ Módulo 5 ── PoS tagging ──────► DefaultTagger vs. UnigramTagger (Mac-Morpho)
└─ Módulo 6 ── Chunking ─────────► sintagmas nominais via RegexpParser
```

---

## Começando

Requisito único: Docker com Compose v2. No Debian 13:

```bash
sudo apt install docker.io docker-compose-v2 make && sudo usermod -aG docker "$USER"
```

Saia e entre de novo na sessão para o grupo `docker` valer. Depois:

```bash
make env && make build
```

`make env` grava um `.env` com o **seu UID/GID** (para os arquivos gerados
saírem com o seu dono, não `root`) e um **token aleatório** para o JupyterLab.
`make build` baixa os ~50 MB de corpora (`punkt`, `punkt_tab`, `stopwords`,
`rslp`, `mac_morpho`, `machado`) e os grava na imagem — leva alguns minutos na
primeira vez; depois disso é cache, e a execução não toca mais a rede.

```bash
make pipeline
```

Roda os seis módulos em sequência, com comentários explicativos entre as etapas.
`make ajuda` lista todos os alvos.

## Rodando um módulo de cada vez

```bash
docker compose run --rm cli setup          # 1 — confere os recursos
docker compose run --rm cli tokenizacao    # 2 — sentenciação e tokenização
docker compose run --rm cli normalizacao   # 3 — stopwords e stemming
docker compose run --rm cli lexical        # 4 — FreqDist e classe Text
docker compose run --rm cli tagging        # 5 — os dois etiquetadores
docker compose run --rm cli chunking       # 6 — sintagmas nominais
```

Há um `Makefile` com atalhos equivalentes (`make pipeline`, `make tagging`, …),
e eles criam `saida/` antes de subir o contêiner — o que evita o Docker criar
esse diretório como `root` e deixar os volumes sem escrita.

### Opções úteis

| Opção | Efeito |
|---|---|
| `--texto "..."` | processa um texto seu em vez do exemplo embutido |
| `--arquivo entrada.txt` | processa um arquivo (monte o diretório no contêiner) |
| `--machado` | módulo 4 sobre *Dom Casmurro* em vez do texto curto |
| `--completo` | módulo 5 treina no Mac-Morpho inteiro (~51k sentenças, ~4,5 s) |
| `--palavra corpora` | troca o alvo de `concordance()` e `similar()` |
| `--sem-graficos` | não gera os PNGs |
| `--sem-download` | não acessa a rede em nenhuma hipótese |

As opções valem antes ou depois do subcomando — `cli --palavra x lexical` e
`cli lexical --palavra x` fazem a mesma coisa.

Os gráficos vão para `saida/` no host (volume montado).

## JupyterLab

```bash
make jupyter
```

Sobe em segundo plano, espera ficar `healthy` e imprime a URL já com o token —
inclusive a de LAN, para você abrir do laptop:

```
  LAN   http://192.168.1.50:8888/lab?token=…
  local http://127.0.0.1:8888/lab?token=…
```

Execute `notebooks/pln_didatico_nltk.ipynb`. O notebook tem uma célula por
módulo, sempre seguida de uma célula "para brincar" com a API crua, e termina
com exercícios propostos. `make url` mostra a URL de novo, `make logs`
acompanha os logs e `make parar` derruba.

O serviço usa `restart: unless-stopped`, então ele volta sozinho quando a VM
reinicia (desde que o `docker.service` esteja habilitado no systemd).

### Segurança do acesso

| Situação | Bind | Token |
|---|---|---|
| Com `.env` (via `make env`) | `0.0.0.0` — acessível na LAN | aleatório, obrigatório |
| Sem `.env` | `127.0.0.1` — só dentro da VM | nenhum |

O padrão sem `.env` é seguro por não ser alcançável de fora; o padrão com
`.env` é seguro por exigir token. Para desativar o token numa rede confiável,
deixe `JUPYTER_TOKEN=` vazio no `.env`. Para restringir a uma interface
específica, ajuste `JUPYTER_BIND`.

> Um notebook executa código arbitrário no host. Numa rede não confiável,
> prefira `JUPYTER_BIND=127.0.0.1` e um túnel SSH:
> `ssh -L 8888:127.0.0.1:8888 usuario@vm`.

## Testes

```bash
docker compose run --rm testes
```

266 testes, 100% de cobertura (linhas e ramos). O relatório HTML fica em
`saida/cobertura/index.html`.

Os testes que dependem de corpora grandes estão marcados; para pular:

```bash
docker compose run --rm testes pytest -m "not corpus"
```

Numa máquina sem os corpora baixados, esses testes fazem `skip` em vez de
falhar. `make rapido` roda só os que não dependem dos corpora grandes.

---

## O que observar em cada módulo

**Módulo 2 — o preço de cada tokenizador.** `word_tokenize` preserva `3,14`,
`07/04/2024` e `Dr.` inteiros; o `RegexpTokenizer(r"\w+")` entrega uma lista
limpa de pontuação, mas estilhaça os três. A saída mostra exatamente quais
tokens cada um descartou.

**Módulo 3 — stemming não é lematização.** O RSLP corta sufixos por regra, então
`correndo`, `correram` e `correríamos` viram `corr` — que não é palavra. A saída
agrupa as famílias que colapsaram no mesmo radical.

**Módulo 4 — corpus pequeno não sustenta análise distribucional.** No texto de
exemplo (~200 palavras), `similar()` e `collocations()` vêm vazios. Rode com
`--machado` e eles passam a devolver "José Dias", "prima Justina", "tio Cosme".
A riqueza lexical cai de 0,97 para 0,20 — é o mesmo fenômeno visto pelo outro
lado.

**Módulo 5 — o backoff é o que salva.** O `DefaultTagger('N')` acerta ~20%
chutando substantivo para tudo; o `UnigramTagger` encadeado nele chega a ~87%.
A célula de comparação no notebook mostra que com amostra pequena o verbo `leu`
fica desconhecido, cai no backoff e é etiquetado `N` — e o erro se propaga para
o módulo 6, que produz `(NP O menino leu)`.

Vale rodar `--completo` e reparar que a acurácia **não sobe** (86,97% contra
87,10% da amostra de 8000). Não é que mais dados piorem o modelo: o conjunto de
teste também mudou junto com o de treino, então os dois números não são
diretamente comparáveis. É um bom lembrete de que comparar acurácias exige
manter o teste fixo.

**Módulo 6 — chunking é raso de propósito.** A gramática agrupa o que é fácil
(artigo + adjetivos + substantivo) e deixa verbos e advérbios de fora. O
resultado reporta a cobertura: quantos tokens couberam em algum chunk.

---

## Estrutura

```
src/pln_didatico/
├── recursos.py       módulo 1 — download e verificação
├── tokenizacao.py    módulo 2
├── normalizacao.py   módulo 3
├── lexical.py        módulo 4
├── tagging.py        módulo 5
├── chunking.py       módulo 6
├── pipeline.py       orquestra os seis
├── apresentacao.py   formatação didática (só isto imprime)
├── cli.py            interface de linha de comando
└── textos.py         texto de exemplo e sentenças de referência
```

**Lógica e apresentação são separadas.** Os módulos de PLN retornam
*dataclasses* e não imprimem nada; `apresentacao.py` formata. É o que permite
os testes verificarem valores em vez de vasculhar `stdout`, e o que deixa o
notebook reaproveitar os mesmos objetos sem herdar formatação de terminal.

`recursos.py` é o único módulo sem imports internos, e isso é proposital: o
`Dockerfile` o copia sozinho para uma camada intermediária e baixa os corpora
antes do código da aplicação existir na imagem, de modo que editar o pipeline
não invalide o cache dos corpora. Há um teste que protege essa invariante.

## Configuração (`.env`)

Gerado por `make env`, lido pelo Compose. Todas as chaves têm padrão, então o
arquivo é opcional.

| Chave | Padrão | Para que serve |
|---|---|---|
| `PLN_UID` / `PLN_GID` | `1000` / `1000` | dono dos arquivos gerados nos volumes |
| `JUPYTER_BIND` | `127.0.0.1` | interface onde o JupyterLab escuta |
| `JUPYTER_PORT` | `8888` | porta publicada no host |
| `JUPYTER_TOKEN` | vazio | token de acesso; vazio desativa a autenticação |

`PLN_UID`/`PLN_GID` entram como **build args**, não como `user:` em tempo de
execução. A diferença importa: o usuário é criado de verdade dentro da imagem,
com entrada em `/etc/passwd` e `HOME` próprio — sem isso o JupyterLab quebra ao
tentar resolver o usuário e ao escrever sua configuração. Depois de mudar
esses valores, rode `make build` de novo.

## Rodando sem Docker

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pln_didatico setup      # baixa os corpora em ~/nltk_data
.venv/bin/python -m pln_didatico pipeline
.venv/bin/python -m pytest
```

Requer Python 3.9+.

## Critérios de validação do planejamento

| Etapa | Critério | Situação |
|---|---|---|
| Tokenização | separação correta de sentenças e lista limpa de tokens | ✅ `tests/test_tokenizacao.py` |
| Stemming | redução correta ao radical segundo o RSLP | ✅ `tests/test_normalizacao.py` |
| FreqDist | gráfico gerado sem erros e termos mais frequentes corretos | ✅ `tests/test_lexical.py` |
| PoS tagging | acurácia do UnigramTagger ≥ 75% | ✅ ~87% com a amostra padrão |
| Chunking | identificação de `(NP O/ART menino/N)` | ✅ `tests/test_chunking.py` |
