"""Módulo 2 — Segmentação de sentenças e tokenização de palavras.

Três estratégias são comparadas lado a lado:

============================  =========================================
Estratégia                    O que faz
============================  =========================================
``sent_tokenize``             quebra o texto em sentenças (Punkt)
``word_tokenize``             quebra em palavras **e** pontuação
``RegexpTokenizer(r"\\w+")``   quebra em palavras, descartando pontuação
============================  =========================================

A observação didática central é a diferença entre as duas últimas: o
``word_tokenize`` preserva cada sinal gráfico como um token independente,
enquanto o tokenizador por expressão regular já entrega a lista limpa — ao
custo de estilhaçar números decimais e datas.
"""

from __future__ import annotations

from dataclasses import dataclass

import nltk
from nltk.tokenize import RegexpTokenizer

from .recursos import RECURSOS_BASICOS, exigir, por_pacote

IDIOMA = "portuguese"
PADRAO_PALAVRAS = r"\w+"


@dataclass
class ResultadoTokenizacao:
    """Saída do módulo 2, com as três visões do mesmo texto."""

    texto: str
    sentencas: list[str]
    palavras: list[str]
    palavras_regexp: list[str]

    @property
    def total_sentencas(self) -> int:
        return len(self.sentencas)

    @property
    def total_palavras(self) -> int:
        return len(self.palavras)

    @property
    def media_palavras_por_sentenca(self) -> float:
        if not self.sentencas:
            return 0.0
        return self.total_palavras / self.total_sentencas

    @property
    def descartados_pelo_regexp(self) -> list[str]:
        """Tokens que o ``word_tokenize`` viu e o ``RegexpTokenizer`` não.

        Na prática: pontuação. É o jeito mais direto de enxergar o custo e o
        benefício de cada abordagem.
        """
        mantidos = set(self.palavras_regexp)
        return [token for token in self.palavras if token not in mantidos]


def _garantir_recursos() -> None:
    exigir(por_pacote("punkt"), por_pacote("punkt_tab"))


def segmentar_sentencas(texto: str, idioma: str = IDIOMA) -> list[str]:
    """Aplica o sentenciador Punkt.

    O Punkt é treinado, não é uma regra de ``split(".")``: ele aprende quais
    pontos são abreviação. Por isso ``Dr.`` não vira fim de sentença.
    """
    _garantir_recursos()
    if not texto.strip():
        return []
    return nltk.sent_tokenize(texto, language=idioma)


def tokenizar_palavras(texto: str, idioma: str = IDIOMA) -> list[str]:
    """Tokeniza preservando a pontuação como tokens próprios."""
    _garantir_recursos()
    return nltk.word_tokenize(texto, language=idioma)


def tokenizar_regexp(texto: str, padrao: str = PADRAO_PALAVRAS) -> list[str]:
    """Tokeniza por expressão regular, descartando tudo que não casar.

    Não precisa de modelo treinado nem de download — é regex pura.
    """
    return RegexpTokenizer(padrao).tokenize(texto)


def demonstrar_tokenizacao(texto: str, idioma: str = IDIOMA) -> ResultadoTokenizacao:
    """Executa as três estratégias sobre o mesmo texto e devolve o comparativo."""
    return ResultadoTokenizacao(
        texto=texto,
        sentencas=segmentar_sentencas(texto, idioma=idioma),
        palavras=tokenizar_palavras(texto, idioma=idioma),
        palavras_regexp=tokenizar_regexp(texto),
    )


__all__ = [
    "IDIOMA",
    "PADRAO_PALAVRAS",
    "RECURSOS_BASICOS",
    "ResultadoTokenizacao",
    "demonstrar_tokenizacao",
    "segmentar_sentencas",
    "tokenizar_palavras",
    "tokenizar_regexp",
]
