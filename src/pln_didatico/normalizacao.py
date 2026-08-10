"""Módulo 3 — Filtragem de stopwords e radicalização (stemming) com RSLP.

Duas operações que reduzem o vocabulário sem perder o essencial:

1. **Stopwords** — remove palavras funcionais (``de``, ``que``, ``os``) que
   aparecem em qualquer texto e por isso não distinguem um texto de outro.
2. **Stemming RSLP** — corta sufixos até sobrar o radical, de modo que
   ``correndo``, ``correram`` e ``correríamos`` colapsem em ``corr``.

O stemmer é agressivo e *não* garante um radical linguisticamente correto —
essa é justamente a diferença entre *stemming* e *lematização*, e vale a pena
observar isso nas saídas.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

from nltk.corpus import stopwords
from nltk.stem import RSLPStemmer

from .recursos import exigir, por_pacote

IDIOMA = "portuguese"


@dataclass
class ResultadoNormalizacao:
    """Saída do módulo 3, guardando cada estágio para comparação."""

    tokens_originais: list[str]
    tokens_minusculos: list[str]
    tokens_sem_stopwords: list[str]
    radicais: list[str]
    stopwords_removidas: list[str]
    familias: dict[str, list[str]]

    @property
    def taxa_reducao_stopwords(self) -> float:
        """Fração de tokens eliminada pela filtragem (0.0 a 1.0)."""
        if not self.tokens_minusculos:
            return 0.0
        removidos = len(self.tokens_minusculos) - len(self.tokens_sem_stopwords)
        return removidos / len(self.tokens_minusculos)

    @property
    def taxa_reducao_vocabulario(self) -> float:
        """Quanto o stemming encolheu o vocabulário (tipos, não ocorrências)."""
        vocabulario = len(set(self.tokens_sem_stopwords))
        if not vocabulario:
            return 0.0
        return 1 - (len(set(self.radicais)) / vocabulario)

    @property
    def pares(self) -> list[tuple[str, str]]:
        """Pares ``(palavra, radical)`` na ordem em que aparecem."""
        return list(zip(self.tokens_sem_stopwords, self.radicais))


def carregar_stopwords(idioma: str = IDIOMA) -> frozenset[str]:
    """Devolve o conjunto de stopwords do NLTK para o idioma."""
    exigir(por_pacote("stopwords"))
    return frozenset(stopwords.words(idioma))


def remover_stopwords(
    tokens: Iterable[str],
    idioma: str = IDIOMA,
    extras: Iterable[str] | None = None,
    *,
    manter_nao_alfabeticos: bool = False,
) -> list[str]:
    """Filtra stopwords (e, por padrão, tokens não alfabéticos como pontuação).

    Args:
        tokens: tokens já em minúsculas — ou não; a comparação é feita em
            minúsculas de qualquer forma.
        extras: stopwords adicionais específicas do domínio.
        manter_nao_alfabeticos: quando ``True``, números e pontuação
            sobrevivem ao filtro.
    """
    lista = carregar_stopwords(idioma) | frozenset(extras or ())
    return [
        token
        for token in tokens
        if token.lower() not in lista
        and (manter_nao_alfabeticos or token.isalpha())
    ]


def radicalizar(tokens: Iterable[str]) -> list[str]:
    """Aplica o :class:`RSLPStemmer` token a token."""
    exigir(por_pacote("rslp"))
    stemmer = RSLPStemmer()
    return [stemmer.stem(token.lower()) for token in tokens]


def agrupar_por_radical(tokens: Sequence[str]) -> dict[str, list[str]]:
    """Agrupa as palavras originais sob o radical que compartilham.

    É a visualização mais convincente do que o stemming faz: ver
    ``corr -> [correndo, correram, correríamos]`` numa linha só.
    """
    exigir(por_pacote("rslp"))
    stemmer = RSLPStemmer()
    familias: defaultdict[str, list[str]] = defaultdict(list)
    for token in tokens:
        palavra = token.lower()
        radical = stemmer.stem(palavra)
        if palavra not in familias[radical]:
            familias[radical].append(palavra)
    return dict(familias)


def demonstrar_normalizacao(
    tokens: Sequence[str],
    idioma: str = IDIOMA,
    extras: Iterable[str] | None = None,
) -> ResultadoNormalizacao:
    """Roda a normalização completa preservando os estágios intermediários."""
    minusculos = [token.lower() for token in tokens]
    sem_stopwords = remover_stopwords(minusculos, idioma=idioma, extras=extras)
    radicais = radicalizar(sem_stopwords)

    mantidos = set(sem_stopwords)
    removidas = [token for token in minusculos if token not in mantidos]

    familias = {
        radical: palavras
        for radical, palavras in agrupar_por_radical(sem_stopwords).items()
        if len(palavras) > 1
    }

    return ResultadoNormalizacao(
        tokens_originais=list(tokens),
        tokens_minusculos=minusculos,
        tokens_sem_stopwords=sem_stopwords,
        radicais=radicais,
        stopwords_removidas=removidas,
        familias=familias,
    )


__all__ = [
    "IDIOMA",
    "ResultadoNormalizacao",
    "agrupar_por_radical",
    "carregar_stopwords",
    "demonstrar_normalizacao",
    "radicalizar",
    "remover_stopwords",
]
