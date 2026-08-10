"""Módulo 1 — Inicialização e carga de recursos do NLTK.

Responsabilidade: garantir que modelos e corpora estejam presentes **sem
interromper a execução** caso já estejam instalados (ou caso a máquina esteja
offline e o recurso já exista em disco).

.. important::
   Este módulo não importa nada do restante do pacote de propósito. O
   ``Dockerfile`` o copia sozinho para uma camada intermediária e executa o
   download dos corpora antes de copiar o código da aplicação — assim editar o
   pipeline não invalida o cache dos ~50 MB de corpora.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import nltk


class RecursoIndisponivelError(RuntimeError):
    """Recurso do NLTK ausente e impossível de baixar no momento."""


def caminhos_candidatos(caminho: str) -> tuple[str, ...]:
    """Formas alternativas sob as quais um recurso pode estar em disco.

    O ``nltk.download`` nem sempre descompacta o pacote — corpora grandes como
    o ``machado`` costumam ficar como ``corpora/machado.zip``. Nesse caso o
    corpus é perfeitamente utilizável, mas ``nltk.data.find("corpora/machado")``
    levanta ``LookupError``: só a forma ``corpora/machado.zip/machado/``
    resolve. Testar as duas evita relatar como ausente um recurso que está lá.
    """
    if caminho.endswith("/") or ".zip" in caminho:
        return (caminho,)
    pai, _, nome = caminho.rpartition("/")
    prefixo = f"{pai}/" if pai else ""
    return (caminho, f"{prefixo}{nome}.zip/{nome}/")


@dataclass(frozen=True)
class Recurso:
    """Descreve um pacote do NLTK e onde ele fica depois de instalado."""

    pacote: str
    caminho: str
    descricao: str

    def disponivel(self) -> bool:
        """Diz se o recurso já pode ser carregado a partir do disco."""
        for candidato in caminhos_candidatos(self.caminho):
            try:
                nltk.data.find(candidato)
            except LookupError:
                continue
            return True
        return False


#: Recursos exigidos pelo planejamento (seção 2.2).
RECURSOS: Sequence[Recurso] = (
    Recurso("punkt", "tokenizers/punkt", "Modelo de sentenciação (Punkt)"),
    Recurso("punkt_tab", "tokenizers/punkt_tab", "Tabelas do Punkt (NLTK >= 3.9)"),
    Recurso("stopwords", "corpora/stopwords", "Palavras funcionais do português"),
    Recurso("rslp", "stemmers/rslp", "Removedor de Sufixos da Língua Portuguesa"),
    Recurso("mac_morpho", "corpora/mac_morpho", "Corpus anotado para PoS tagging"),
    Recurso("machado", "corpora/machado", "Obras de Machado de Assis (domínio público)"),
)

#: Subconjunto leve: suficiente para os módulos 2, 3, 4 e 6.
RECURSOS_BASICOS: Sequence[Recurso] = RECURSOS[:4]


@dataclass
class RelatorioAmbiente:
    """Resultado de :func:`configurar_ambiente`."""

    ja_presentes: list[Recurso] = field(default_factory=list)
    baixados: list[Recurso] = field(default_factory=list)
    falharam: list[Recurso] = field(default_factory=list)

    @property
    def pronto(self) -> bool:
        """``True`` quando todo recurso solicitado está utilizável."""
        return not self.falharam

    @property
    def total(self) -> int:
        return len(self.ja_presentes) + len(self.baixados) + len(self.falharam)


def diretorio_dados() -> str | None:
    """Retorna a pasta de dados definida por ``NLTK_DATA``, se houver.

    Dentro do contêiner a variável aponta para ``/usr/local/share/nltk_data``,
    o que mantém os corpora fora do ``HOME`` e legíveis por qualquer usuário.
    """
    return os.environ.get("NLTK_DATA") or None


def configurar_ambiente(
    recursos: Iterable[Recurso] = RECURSOS,
    *,
    permitir_download: bool = True,
    silencioso: bool = True,
) -> RelatorioAmbiente:
    """Verifica cada recurso e baixa apenas o que estiver faltando.

    Args:
        recursos: recursos a garantir. Por padrão, todos os do planejamento.
        permitir_download: quando ``False``, nada vai à rede — apenas relata o
            que falta. Útil em ambientes isolados e nos testes.
        silencioso: repassa ``quiet`` ao ``nltk.download``.

    Returns:
        Um :class:`RelatorioAmbiente` com a classificação de cada recurso.
        A função nunca levanta exceção por recurso ausente; quem precisa de
        garantia forte deve usar :func:`exigir`.
    """
    relatorio = RelatorioAmbiente()
    destino = diretorio_dados()

    for recurso in recursos:
        if recurso.disponivel():
            relatorio.ja_presentes.append(recurso)
            continue

        if not permitir_download:
            relatorio.falharam.append(recurso)
            continue

        try:
            nltk.download(recurso.pacote, quiet=silencioso, download_dir=destino)
        except Exception:  # rede fora, disco cheio, proxy... nada disso deve abortar
            relatorio.falharam.append(recurso)
            continue

        if recurso.disponivel():
            relatorio.baixados.append(recurso)
        else:
            relatorio.falharam.append(recurso)

    return relatorio


def exigir(*recursos: Recurso) -> None:
    """Garante a presença dos recursos ou levanta :class:`RecursoIndisponivelError`.

    Usado no começo dos módulos que não têm como degradar graciosamente.
    """
    ausentes = [r for r in recursos if not r.disponivel()]
    if ausentes:
        nomes = ", ".join(r.pacote for r in ausentes)
        raise RecursoIndisponivelError(
            f"Recurso(s) NLTK ausente(s): {nomes}. "
            f"Rode `pln-didatico setup` (ou `make setup`) para baixá-los."
        )


def por_pacote(nome: str) -> Recurso:
    """Busca um :class:`Recurso` pelo nome do pacote NLTK."""
    for recurso in RECURSOS:
        if recurso.pacote == nome:
            return recurso
    raise KeyError(f"Recurso desconhecido: {nome!r}")


if __name__ == "__main__":  # usado pela camada de build do Docker
    resultado = configurar_ambiente(silencioso=False)
    for item in resultado.baixados:
        print(f"[baixado ] {item.pacote}")
    for item in resultado.ja_presentes:
        print(f"[presente] {item.pacote}")
    for item in resultado.falharam:
        print(f"[FALHOU  ] {item.pacote}")
    raise SystemExit(0 if resultado.pronto else 1)
