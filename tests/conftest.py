"""Fixtures compartilhadas.

Os testes puramente lógicos rodam em qualquer lugar. Os que dependem de
corpora do NLTK pedem uma fixture que faz ``skip`` quando o recurso não está
em disco — assim a suíte roda numa máquina offline sem virar um mar de erros
vermelhos, e roda completa dentro do contêiner, onde os corpora vêm embutidos
na imagem.
"""

from __future__ import annotations

import pytest

from pln_didatico import textos
from pln_didatico.recursos import por_pacote


def _exigir_ou_pular(*pacotes: str) -> None:
    ausentes = [nome for nome in pacotes if not por_pacote(nome).disponivel()]
    if ausentes:
        pytest.skip(
            f"recurso(s) NLTK ausente(s): {', '.join(ausentes)} — "
            "rode `pln-didatico setup`"
        )


@pytest.fixture(scope="session")
def punkt() -> None:
    """Modelos de sentenciação/tokenização (módulo 2)."""
    _exigir_ou_pular("punkt", "punkt_tab")


@pytest.fixture(scope="session")
def normalizadores() -> None:
    """Stopwords e stemmer RSLP (módulo 3)."""
    _exigir_ou_pular("stopwords", "rslp")


@pytest.fixture(scope="session")
def corpus_macmorpho() -> None:
    """Corpus anotado para PoS tagging (módulo 5)."""
    _exigir_ou_pular("mac_morpho")


@pytest.fixture(scope="session")
def corpus_machado() -> None:
    """Corpus literário (módulo 4 com ``--machado``)."""
    _exigir_ou_pular("machado")


@pytest.fixture
def texto() -> str:
    return textos.TEXTO_EXEMPLO


@pytest.fixture
def tokens_limpos(punkt, normalizadores, texto: str) -> list[str]:
    """Saída típica dos módulos 2+3: tokens em minúsculas, sem stopwords."""
    from pln_didatico.normalizacao import demonstrar_normalizacao
    from pln_didatico.tokenizacao import tokenizar_regexp

    return demonstrar_normalizacao(tokenizar_regexp(texto)).tokens_sem_stopwords


@pytest.fixture
def sentenca_etiquetada() -> list[tuple[str, str]]:
    return list(textos.SENTENCA_ETIQUETADA_EXEMPLO)


@pytest.fixture
def coletor():
    """Substitui o ``print`` da CLI e acumula tudo o que foi escrito."""

    class Coletor:
        def __init__(self) -> None:
            self.linhas: list[str] = []

        def __call__(self, *args) -> None:
            self.linhas.append(" ".join(str(arg) for arg in args))

        @property
        def texto(self) -> str:
            return "\n".join(self.linhas)

    return Coletor()
