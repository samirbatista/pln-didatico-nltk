# Atalhos para a stack Docker. Nenhum alvo exige Python instalado no host.

COMPOSE := docker compose

# Lido só para imprimir a URL do Jupyter; o compose lê o .env por conta própria.
JUPYTER_BIND  := $(shell sed -n 's/^JUPYTER_BIND=//p'  .env 2>/dev/null)
JUPYTER_PORT  := $(shell sed -n 's/^JUPYTER_PORT=//p'  .env 2>/dev/null)
JUPYTER_TOKEN := $(shell sed -n 's/^JUPYTER_TOKEN=//p' .env 2>/dev/null)

# IP da VM na LAN, só para imprimir a URL. `hostname -I` vem do pacote
# `hostname` (essencial no Debian); o fallback usa iproute2.
IP_LAN := $(shell hostname -I 2>/dev/null | awk '{print $$1}')
ifeq ($(strip $(IP_LAN)),)
IP_LAN := $(shell ip -4 -o addr show scope global 2>/dev/null \
            | awk 'NR==1{split($$4,a,"/"); print a[1]}')
endif

.DEFAULT_GOAL := ajuda
.PHONY: ajuda env build pipeline setup tokenizacao normalizacao lexical tagging \
        chunking machado completo testes rapido cobertura jupyter url parar \
        logs shell limpar preparar

ajuda:  ## Lista os alvos disponíveis
	@grep -hE '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

env: .env  ## Gera o .env com o seu UID/GID e um token aleatório para o Jupyter

.env:
	@printf 'PLN_UID=%s\nPLN_GID=%s\nJUPYTER_BIND=0.0.0.0\nJUPYTER_PORT=8888\nJUPYTER_TOKEN=%s\n' \
		"$$(id -u)" "$$(id -g)" \
		"$$(head -c 32 /dev/urandom | base64 | tr -dc 'a-zA-Z0-9' | head -c 32)" > .env
	@echo "→ .env criado:"
	@sed 's/^/    /' .env
	@echo "→ rode 'make build' para reconstruir as imagens com esse UID."

preparar:
	@mkdir -p saida

build: .env  ## Constrói as imagens (baixa os corpora do NLTK uma única vez)
	$(COMPOSE) build

pipeline: preparar  ## Roda os seis módulos em sequência
	$(COMPOSE) run --rm cli pipeline

setup:  ## Módulo 1 — confere os recursos do NLTK embutidos na imagem
	$(COMPOSE) run --rm cli setup --sem-download

tokenizacao:  ## Módulo 2 — sentenciação e tokenização
	$(COMPOSE) run --rm cli tokenizacao

normalizacao:  ## Módulo 3 — stopwords e stemming RSLP
	$(COMPOSE) run --rm cli normalizacao

lexical: preparar  ## Módulo 4 — FreqDist, concordância e colocações
	$(COMPOSE) run --rm cli lexical

tagging:  ## Módulo 5 — DefaultTagger vs. UnigramTagger
	$(COMPOSE) run --rm cli tagging

chunking:  ## Módulo 6 — sintagmas nominais via RegexpParser
	$(COMPOSE) run --rm cli chunking

machado: preparar  ## Módulo 4 sobre Dom Casmurro (efeito de um corpus grande)
	$(COMPOSE) run --rm cli lexical --machado

completo: preparar  ## Pipeline com o Mac-Morpho inteiro (~51k sentenças)
	$(COMPOSE) run --rm cli pipeline --completo

testes: preparar  ## Suíte completa com relatório de cobertura
	$(COMPOSE) run --rm testes

rapido: preparar  ## Só os testes que não dependem dos corpora grandes
	$(COMPOSE) run --rm testes pytest -m "not corpus"

cobertura: testes  ## Roda os testes e aponta o relatório HTML
	@echo "Relatório em saida/cobertura/index.html"

jupyter: .env preparar  ## Sobe o JupyterLab em segundo plano
	$(COMPOSE) up -d jupyter
	@echo "→ aguardando o serviço ficar saudável..."
	@for i in $$(seq 30); do \
		[ "$$($(COMPOSE) ps --format '{{.Health}}' jupyter 2>/dev/null)" = "healthy" ] && break; \
		sleep 2; \
	done
	@$(MAKE) --no-print-directory url

url:  ## Mostra a URL de acesso ao JupyterLab
	@port="$${JUPYTER_PORT:-$(JUPYTER_PORT)}"; port="$${port:-8888}"; \
	token="$(JUPYTER_TOKEN)"; \
	sufixo=""; [ -n "$$token" ] && sufixo="?token=$$token"; \
	if [ "$(JUPYTER_BIND)" = "0.0.0.0" ] && [ -n "$(IP_LAN)" ]; then \
		echo "  LAN   http://$(IP_LAN):$$port/lab$$sufixo"; \
	fi; \
	echo "  local http://127.0.0.1:$$port/lab$$sufixo"

parar:  ## Para o JupyterLab
	$(COMPOSE) down

logs:  ## Acompanha os logs do JupyterLab
	$(COMPOSE) logs -f jupyter

shell:  ## Abre um shell no contêiner de desenvolvimento
	$(COMPOSE) run --rm --entrypoint bash testes

limpar:  ## Remove contêineres, imagens e artefatos gerados
	$(COMPOSE) down --rmi local --volumes --remove-orphans
	rm -rf saida
