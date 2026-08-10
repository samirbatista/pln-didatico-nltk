"""Pipeline didático de Processamento de Linguagem Natural em português com NLTK.

Seis módulos sequenciais que transformam texto bruto em estrutura linguística:

===  ==========================  ==========================================
Nº   Módulo                      O que demonstra
===  ==========================  ==========================================
1    :mod:`~pln_didatico.recursos`      download e verificação de corpora
2    :mod:`~pln_didatico.tokenizacao`   sentenciação e tokenização
3    :mod:`~pln_didatico.normalizacao`  stopwords e stemming RSLP
4    :mod:`~pln_didatico.lexical`       FreqDist, concordância, colocações
5    :mod:`~pln_didatico.tagging`       PoS tagging com Mac-Morpho
6    :mod:`~pln_didatico.chunking`      sintagmas nominais via RegexpParser
===  ==========================  ==========================================

Uso rápido::

    from pln_didatico import executar_pipeline
    resultado = executar_pipeline()
    print(resultado.tagging.acuracia_unigrama)
"""

from __future__ import annotations

from .chunking import demonstrar_chunking
from .lexical import analisar_estatisticas_lexicais
from .normalizacao import demonstrar_normalizacao
from .pipeline import ResultadoPipeline, executar_pipeline
from .recursos import configurar_ambiente
from .tagging import treinar_e_testar_taggers
from .textos import SENTENCA_EXEMPLO, TEXTO_EXEMPLO
from .tokenizacao import demonstrar_tokenizacao

__version__ = "1.0.0"

__all__ = [
    "ResultadoPipeline",
    "SENTENCA_EXEMPLO",
    "TEXTO_EXEMPLO",
    "__version__",
    "analisar_estatisticas_lexicais",
    "configurar_ambiente",
    "demonstrar_chunking",
    "demonstrar_normalizacao",
    "demonstrar_tokenizacao",
    "executar_pipeline",
    "treinar_e_testar_taggers",
]
