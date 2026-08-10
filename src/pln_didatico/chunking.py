"""Módulo 6 — Análise sintática rasa (chunking) com ``RegexpParser``.

*Chunking* agrupa tokens já etiquetados em unidades sintáticas maiores sem
construir uma árvore completa — daí "rasa". A gramática é escrita sobre as
**etiquetas**, não sobre as palavras:

.. code-block:: text

   NP: {<ART>?<NUM>?<ADJ>*<N|NPROP>+<ADJ>*}

Lê-se: um sintagma nominal é um artigo opcional, seguido de numeral opcional,
seguido de zero ou mais adjetivos, um ou mais substantivos e, de novo, zero ou
mais adjetivos (o português admite adjetivo antes e depois do núcleo).

A gramática pressupõe as etiquetas do Mac-Morpho já simplificadas pelo
módulo 5 (``N``, não ``N|AP``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from nltk import RegexpParser
from nltk.tree import Tree

Sentenca = Sequence[tuple[str, str]]

#: Sintagma nominal e sintagma preposicionado, nesta ordem (PP consome o NP).
GRAMATICA_PADRAO = r"""
  NP: {<ART>?<NUM>?<ADJ>*<N|NPROP>+<ADJ>*}
  PP: {<PREP><NP>}
"""


@dataclass
class ResultadoChunking:
    """Saída do módulo 6."""

    sentenca: list[tuple[str, str]]
    arvore: Tree
    gramatica: str

    @property
    def sintagmas_nominais(self) -> list[str]:
        """Os NPs encontrados, cada um como texto corrido."""
        return [texto_do_chunk(sub) for sub in subarvores(self.arvore, "NP")]

    @property
    def sintagmas_preposicionados(self) -> list[str]:
        return [texto_do_chunk(sub) for sub in subarvores(self.arvore, "PP")]

    @property
    def representacao(self) -> str:
        """A árvore em texto, no formato com parênteses do NLTK."""
        return self.arvore.pformat()

    @property
    def cobertura(self) -> float:
        """Fração dos tokens que acabou dentro de algum chunk."""
        if not self.sentenca:
            return 0.0
        dentro = sum(
            len(sub.leaves()) for sub in self.arvore if isinstance(sub, Tree)
        )
        return dentro / len(self.sentenca)


def criar_parser(gramatica: str = GRAMATICA_PADRAO) -> RegexpParser:
    """Compila a gramática de chunking."""
    return RegexpParser(gramatica)


def analisar(
    sentenca_etiquetada: Sentenca, gramatica: str = GRAMATICA_PADRAO
) -> Tree:
    """Aplica a gramática e devolve a árvore de chunks."""
    return criar_parser(gramatica).parse(list(sentenca_etiquetada))


def subarvores(arvore: Tree, rotulo: str = "NP") -> list[Tree]:
    """Extrai as subárvores de um rótulo específico."""
    return [sub for sub in arvore.subtrees() if sub.label() == rotulo]


def texto_do_chunk(chunk: Tree) -> str:
    """Junta as palavras de um chunk em uma string legível."""
    return " ".join(palavra for palavra, _ in chunk.leaves())


def extrair_chunks(
    arvore: Tree, rotulo: str = "NP"
) -> list[list[tuple[str, str]]]:
    """Devolve os chunks como listas de pares ``(palavra, etiqueta)``."""
    return [list(sub.leaves()) for sub in subarvores(arvore, rotulo)]


def demonstrar_chunking(
    sentenca_etiquetada: Sentenca, gramatica: str = GRAMATICA_PADRAO
) -> ResultadoChunking:
    """Executa o módulo 6 sobre uma sentença já etiquetada."""
    return ResultadoChunking(
        sentenca=list(sentenca_etiquetada),
        arvore=analisar(sentenca_etiquetada, gramatica),
        gramatica=gramatica,
    )


__all__ = [
    "GRAMATICA_PADRAO",
    "ResultadoChunking",
    "analisar",
    "criar_parser",
    "demonstrar_chunking",
    "extrair_chunks",
    "subarvores",
    "texto_do_chunk",
]
