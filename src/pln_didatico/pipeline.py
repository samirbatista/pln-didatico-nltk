"""Orquestração dos seis módulos.

A saída de cada etapa alimenta a seguinte, exatamente como no diagrama do
planejamento:

.. code-block:: text

   texto → tokenização → normalização → análise lexical
                              ↓
                    PoS tagging → chunking

Quando um corpus grande não está disponível (máquina offline, imagem
enxuta), os módulos 5 e 6 degradam graciosamente: o módulo 5 é pulado e o 6
usa a sentença de referência pré-etiquetada.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from . import textos
from .chunking import GRAMATICA_PADRAO, ResultadoChunking, demonstrar_chunking
from .lexical import ResultadoLexical, analisar_estatisticas_lexicais
from .normalizacao import ResultadoNormalizacao, demonstrar_normalizacao
from .recursos import (
    RECURSOS,
    RelatorioAmbiente,
    configurar_ambiente,
    por_pacote,
)
from .tagging import LIMITE_PADRAO, ResultadoTagging, etiquetar, treinar_e_testar_taggers
from .tokenizacao import (
    ResultadoTokenizacao,
    demonstrar_tokenizacao,
    tokenizar_palavras,
)


@dataclass
class ResultadoPipeline:
    """Agrega a saída dos seis módulos."""

    ambiente: RelatorioAmbiente
    tokenizacao: ResultadoTokenizacao | None = None
    normalizacao: ResultadoNormalizacao | None = None
    lexical: ResultadoLexical | None = None
    tagging: ResultadoTagging | None = None
    chunking: ResultadoChunking | None = None
    avisos: list[str] = field(default_factory=list)

    @property
    def modulos_executados(self) -> int:
        return 1 + sum(
            resultado is not None
            for resultado in (
                self.tokenizacao,
                self.normalizacao,
                self.lexical,
                self.tagging,
                self.chunking,
            )
        )


def executar_pipeline(
    texto: str | None = None,
    *,
    permitir_download: bool = True,
    diretorio_saida: Path | str | None = None,
    limite_macmorpho: int | None = LIMITE_PADRAO,
    incluir_machado: bool = False,
    palavra_alvo: str = "linguagem",
    gramatica: str = GRAMATICA_PADRAO,
    sentenca_exemplo: str = textos.SENTENCA_EXEMPLO,
) -> ResultadoPipeline:
    """Roda os seis módulos em sequência.

    Args:
        texto: texto a processar. ``None`` usa :data:`textos.TEXTO_EXEMPLO`.
        permitir_download: repassado ao módulo 1.
        diretorio_saida: pasta dos gráficos PNG; ``None`` desliga os gráficos.
        limite_macmorpho: sentenças do Mac-Morpho no treino; ``None`` usa todas.
        incluir_machado: troca o texto pelo corpus literário no módulo 4.
        palavra_alvo: alvo de ``concordance``/``similar``.

    Returns:
        Um :class:`ResultadoPipeline`. Módulos pulados ficam ``None`` e o
        motivo aparece em :attr:`ResultadoPipeline.avisos`.
    """
    texto = texto if texto is not None else textos.TEXTO_EXEMPLO
    ambiente = configurar_ambiente(RECURSOS, permitir_download=permitir_download)
    resultado = ResultadoPipeline(ambiente=ambiente)

    if not por_pacote("punkt").disponivel():
        resultado.avisos.append(
            "punkt indisponível: módulos 2 a 4 foram pulados. "
            "Rode `pln-didatico setup` com rede disponível."
        )
    else:
        resultado.tokenizacao = demonstrar_tokenizacao(texto)
        resultado.normalizacao = demonstrar_normalizacao(
            resultado.tokenizacao.palavras_regexp
        )
        resultado.lexical = analisar_estatisticas_lexicais(
            resultado.normalizacao.tokens_sem_stopwords,
            palavra_alvo=palavra_alvo,
            corpus_machado=incluir_machado and por_pacote("machado").disponivel(),
            diretorio_saida=diretorio_saida,
            palavras_dispersao=textos.PALAVRAS_DISPERSAO,
        )
        if incluir_machado and not por_pacote("machado").disponivel():
            resultado.avisos.append(
                "corpus machado indisponível: módulo 4 usou o texto de exemplo."
            )

    sentenca_etiquetada: Sequence[tuple[str, str]] = textos.SENTENCA_ETIQUETADA_EXEMPLO

    if por_pacote("mac_morpho").disponivel():
        tokens_exemplo = (
            tokenizar_palavras(sentenca_exemplo)
            if por_pacote("punkt").disponivel()
            else sentenca_exemplo.split()
        )
        relatorio, tagger = treinar_e_testar_taggers(
            limite_macmorpho, tokens_exemplo=tokens_exemplo
        )
        resultado.tagging = relatorio
        sentenca_etiquetada = etiquetar(tagger, tokens_exemplo)
    else:
        resultado.avisos.append(
            "mac_morpho indisponível: módulo 5 pulado e módulo 6 usando a "
            "sentença de referência pré-etiquetada."
        )

    resultado.chunking = demonstrar_chunking(sentenca_etiquetada, gramatica)
    return resultado


__all__ = ["ResultadoPipeline", "executar_pipeline"]
