# Build multi-estágio:
#
#   base     dependências + corpora do NLTK embutidos (execução 100% offline)
#   runtime  imagem enxuta da CLI            → serviço `cli`
#   dev      base + pytest + JupyterLab      → serviços `testes` e `jupyter`
#
# `runtime` e `dev` derivam de `base`, então os ~50 MB de corpora são baixados
# uma única vez e compartilhados entre as duas imagens.
#
# PLN_UID/PLN_GID definem o dono dos arquivos gerados nos volumes. O `make env`
# grava os seus no `.env`; sem isso o padrão é 1000:1000 (o primeiro usuário de
# uma instalação Debian típica).

ARG PLN_UID=1000
ARG PLN_GID=1000

# --------------------------------------------------------------------------- #
FROM python:3.11-slim AS base

ARG PLN_UID
ARG PLN_GID

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    LANG=C.UTF-8 \
    HOME=/home/pln \
    NLTK_DATA=/usr/local/share/nltk_data \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/home/pln/.matplotlib

WORKDIR /app

# Usuário não-root com o UID/GID do host. Os `getent` deixam o build idempotente
# caso o UID ou GID pedido já exista na imagem base.
RUN set -eux; \
    getent group  "${PLN_GID}" >/dev/null || groupadd --gid "${PLN_GID}" pln; \
    getent passwd "${PLN_UID}" >/dev/null || useradd  --uid "${PLN_UID}" --gid "${PLN_GID}" --shell /bin/bash pln; \
    install -d -o "${PLN_UID}" -g "${PLN_GID}" /home/pln /home/pln/.matplotlib

# 1. Dependências de runtime. Camada estável: só muda quando as versões mudam.
RUN pip install "nltk>=3.9,<4" "matplotlib>=3.7"

# 2. Corpora e modelos do NLTK.
#
#    Só o `recursos.py` é copiado aqui — ele é livre de imports do pacote
#    justamente para poder rodar sozinho neste ponto do build (há um teste que
#    protege essa invariante). Assim, editar o pipeline não invalida esta
#    camada e o rebuild não rebaixa os corpora.
COPY src/pln_didatico/recursos.py /tmp/pln/recursos.py
RUN python /tmp/pln/recursos.py && rm -rf /tmp/pln

# 3. Código da aplicação. `--no-deps` porque o passo 1 já resolveu tudo.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps -e . \
    && install -d -o "${PLN_UID}" -g "${PLN_GID}" /app/saida \
    && chown -R "${PLN_UID}:${PLN_GID}" /app

# --------------------------------------------------------------------------- #
FROM base AS runtime

ARG PLN_UID
ARG PLN_GID

USER ${PLN_UID}:${PLN_GID}
ENTRYPOINT ["pln-didatico"]
CMD ["pipeline"]

# --------------------------------------------------------------------------- #
FROM base AS dev

ARG PLN_UID
ARG PLN_GID

RUN pip install "pytest>=8.0" "pytest-cov>=5.0" "jupyterlab>=4.0" "svgling>=0.4"

COPY tests ./tests
COPY notebooks ./notebooks
RUN chown -R "${PLN_UID}:${PLN_GID}" /app

ENV JUPYTER_PLATFORM_DIRS=1

USER ${PLN_UID}:${PLN_GID}
EXPOSE 8888
CMD ["pytest"]
