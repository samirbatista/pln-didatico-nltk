"""Módulo 5 — Etiquetagem morfossintática (PoS tagging) com o Mac-Morpho.

O roteiro compara dois etiquetadores treinados no mesmo corpus:

``DefaultTagger('N')``
    O *baseline* ingênuo: chuta ``N`` (substantivo) para tudo. Ainda assim
    acerta ~13-15%, porque substantivo é a classe mais comum do português.

``UnigramTagger(treino, backoff=default)``
    Memoriza a etiqueta mais frequente de cada palavra vista no treino e
    delega ao *baseline* quando encontra palavra desconhecida. O salto de
    acurácia entre os dois é o ponto central do módulo.

O Mac-Morpho usa etiquetas compostas (``N|AP``, ``PREP|+``). Por padrão elas
são simplificadas para o rótulo principal antes do ``|``: isso reduz o número
de classes, melhora a acurácia e é o que torna a gramática de chunking do
módulo 6 legível.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from nltk.corpus import mac_morpho
from nltk.tag import DefaultTagger, UnigramTagger

from .recursos import exigir, por_pacote

#: Sentenças usadas por padrão (treino ≈ 1,2 s, acurácia ≈ 87%).
#:
#: O corpus inteiro tem ~51 mil sentenças e leva ≈ 4,5 s — a amostra existe
#: para deixar a iteração e a suíte de testes ágeis, não porque o completo
#: seja proibitivo.
#:
#: O valor 8000 não é arbitrário: o verbo ``leu`` só aparece na sentença 5442
#: e ``menino`` na 5551, ambas presentes na
#: :data:`~pln_didatico.textos.SENTENCA_EXEMPLO`. Com uma amostra menor essas
#: palavras ficam desconhecidas, caem no backoff e são etiquetadas ``N`` — o
#: que faz o módulo 6 produzir o chunk errado ``(NP O menino leu)``.
LIMITE_PADRAO = 8000

#: Etiqueta do baseline: substantivo, a classe aberta mais frequente.
ETIQUETA_PADRAO = "N"

Sentenca = Sequence[tuple[str, str]]


@dataclass
class ResultadoTagging:
    """Saída do módulo 5."""

    sentencas_treino: int
    sentencas_teste: int
    acuracia_baseline: float
    acuracia_unigrama: float
    exemplo: list[tuple[str, str]]
    etiquetas_distintas: int
    simplificado: bool

    @property
    def ganho(self) -> float:
        """Diferença absoluta de acurácia entre o unigrama e o baseline."""
        return self.acuracia_unigrama - self.acuracia_baseline

    @property
    def ganho_relativo(self) -> float:
        """Quantas vezes o unigrama é melhor que o baseline."""
        if not self.acuracia_baseline:
            return 0.0
        return self.acuracia_unigrama / self.acuracia_baseline


def simplificar_etiqueta(etiqueta: str) -> str:
    """Reduz ``N|AP`` a ``N`` e ``PREP|+`` a ``PREP``."""
    return etiqueta.split("|")[0]


def carregar_sentencas_etiquetadas(
    limite: int | None = LIMITE_PADRAO,
    *,
    simplificar: bool = True,
) -> list[list[tuple[str, str]]]:
    """Carrega sentenças anotadas do Mac-Morpho.

    Args:
        limite: número de sentenças a carregar; ``None`` usa o corpus inteiro
            (~51 mil sentenças).
        simplificar: aplica :func:`simplificar_etiqueta` em cada tag.
    """
    exigir(por_pacote("mac_morpho"))
    sentencas = mac_morpho.tagged_sents()
    recorte = sentencas[:limite] if limite is not None else sentencas

    if not simplificar:
        return [list(sentenca) for sentenca in recorte]

    return [
        [(palavra, simplificar_etiqueta(etiqueta)) for palavra, etiqueta in sentenca]
        for sentenca in recorte
    ]


def dividir_treino_teste(
    sentencas: Sequence[Sentenca], proporcao: float = 0.8
) -> tuple[list[Sentenca], list[Sentenca]]:
    """Corta o corpus em treino e teste **sem embaralhar**.

    A ordem é preservada de propósito: sentenças vizinhas no Mac-Morpho vêm da
    mesma reportagem, e embaralhar vazaria vocabulário do teste para o treino,
    inflando artificialmente a acurácia.
    """
    if not 0 < proporcao < 1:
        raise ValueError("proporcao deve ficar entre 0 e 1 (exclusivo)")
    corte = int(len(sentencas) * proporcao)
    return list(sentencas[:corte]), list(sentencas[corte:])


def treinar_taggers(
    treino: Sequence[Sentenca], etiqueta_padrao: str = ETIQUETA_PADRAO
) -> tuple[DefaultTagger, UnigramTagger]:
    """Cria o baseline e o unigrama encadeado nele por ``backoff``."""
    baseline = DefaultTagger(etiqueta_padrao)
    unigrama = UnigramTagger(treino, backoff=baseline)
    return baseline, unigrama


def _metodo_avaliacao(tagger) -> Callable[[Sequence[Sentenca]], float]:
    """Resolve o nome do método de avaliação conforme a versão do NLTK.

    Até o NLTK 3.8 chamava-se ``evaluate``; a partir daí, ``accuracy``.
    """
    for nome in ("accuracy", "evaluate"):
        metodo = getattr(tagger, nome, None)
        if callable(metodo):
            return metodo
    raise AttributeError(
        f"{type(tagger).__name__} não expõe `accuracy` nem `evaluate`; "
        "verifique a versão do NLTK instalada."
    )


def acuracia(tagger, teste: Sequence[Sentenca]) -> float:
    """Fração de tokens etiquetados corretamente no conjunto de teste."""
    return float(_metodo_avaliacao(tagger)(teste))


def etiquetar(tagger, tokens: Sequence[str]) -> list[tuple[str, str]]:
    """Aplica um tagger treinado a uma lista de tokens."""
    return list(tagger.tag(list(tokens)))


def contar_etiquetas(sentencas: Sequence[Sentenca]) -> int:
    """Número de etiquetas distintas presentes no corpus carregado."""
    return len({etiqueta for sentenca in sentencas for _, etiqueta in sentenca})


def treinar_e_testar_taggers(
    limite: int | None = LIMITE_PADRAO,
    *,
    proporcao: float = 0.8,
    simplificar: bool = True,
    tokens_exemplo: Sequence[str] | None = None,
) -> tuple[ResultadoTagging, UnigramTagger]:
    """Executa o módulo 5 de ponta a ponta.

    Returns:
        O relatório e o ``UnigramTagger`` treinado — o tagger é devolvido
        porque o módulo 6 precisa dele para etiquetar a sentença que vai
        virar árvore sintática.
    """
    sentencas = carregar_sentencas_etiquetadas(limite, simplificar=simplificar)
    treino, teste = dividir_treino_teste(sentencas, proporcao)
    baseline, unigrama = treinar_taggers(treino)

    exemplo = etiquetar(unigrama, tokens_exemplo) if tokens_exemplo else []

    relatorio = ResultadoTagging(
        sentencas_treino=len(treino),
        sentencas_teste=len(teste),
        acuracia_baseline=acuracia(baseline, teste),
        acuracia_unigrama=acuracia(unigrama, teste),
        exemplo=exemplo,
        etiquetas_distintas=contar_etiquetas(sentencas),
        simplificado=simplificar,
    )
    return relatorio, unigrama


__all__ = [
    "ETIQUETA_PADRAO",
    "LIMITE_PADRAO",
    "ResultadoTagging",
    "acuracia",
    "carregar_sentencas_etiquetadas",
    "contar_etiquetas",
    "dividir_treino_teste",
    "etiquetar",
    "simplificar_etiqueta",
    "treinar_e_testar_taggers",
    "treinar_taggers",
]
