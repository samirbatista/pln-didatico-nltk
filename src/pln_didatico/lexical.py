"""Módulo 4 — Exploração estatística e lexical.

Reúne o instrumental clássico do NLTK para "olhar" um texto sem modelo nenhum:

* :class:`nltk.FreqDist` — contagem de ocorrências, palavras mais comuns e
  *hapax legomena* (termos que aparecem exatamente uma vez);
* :class:`nltk.Text` — concordância (KWIC), palavras similares por contexto
  e colocações (bigramas que grudam);
* gráficos de frequência e de dispersão lexical via matplotlib.

Os métodos ``similar`` e ``collocations`` do NLTK **imprimem** em vez de
retornar. Como aqui a camada de lógica precisa devolver dados testáveis, a
saída é capturada e convertida em listas.
"""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import nltk
from nltk.corpus import machado

from .recursos import exigir, por_pacote

#: Romances de Machado de Assis disponíveis no corpus (todos em domínio público).
TITULOS_MACHADO = {
    "romance/marm01.txt": "Ressurreição (1872)",
    "romance/marm02.txt": "A Mão e a Luva (1874)",
    "romance/marm03.txt": "Helena (1876)",
    "romance/marm04.txt": "Iaiá Garcia (1878)",
    "romance/marm05.txt": "Memórias Póstumas de Brás Cubas (1880)",
    "romance/marm06.txt": "Casa Velha (1885)",
    "romance/marm07.txt": "Quincas Borba (1891)",
    "romance/marm08.txt": "Dom Casmurro (1899)",
    "romance/marm09.txt": "Esaú e Jacó (1904)",
    "romance/marm10.txt": "Memorial de Aires (1908)",
}

#: Obra usada quando o corpus Machado entra na análise.
OBRA_PADRAO = "romance/marm08.txt"  # Dom Casmurro


def titulo_da_obra(obra: str) -> str:
    """Nome legível da obra, ou o próprio identificador se for desconhecido."""
    return TITULOS_MACHADO.get(obra, obra)


@dataclass
class ResultadoLexical:
    """Saída do módulo 4."""

    total_tokens: int
    vocabulario: int
    mais_comuns: list[tuple[str, int]]
    hapaxes: list[str]
    concordancia: list[str]
    similares: list[str]
    colocacoes: list[tuple[str, ...]]
    palavra_alvo: str
    graficos: list[Path] = field(default_factory=list)
    fonte: str = "texto de exemplo"
    alvo_solicitado: str | None = None

    @property
    def alvo_substituido(self) -> bool:
        """``True`` quando a palavra pedida não existia e outra foi escolhida."""
        return (
            self.alvo_solicitado is not None
            and self.alvo_solicitado != self.palavra_alvo
        )

    @property
    def riqueza_lexical(self) -> float:
        """Type/token ratio: vocabulário dividido por total de ocorrências.

        Quanto mais perto de 1, menos o texto repete palavras.
        """
        if not self.total_tokens:
            return 0.0
        return self.vocabulario / self.total_tokens


def _capturar(funcao, *args, **kwargs) -> str:
    """Executa ``funcao`` capturando o que ela escreve em ``stdout``."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        funcao(*args, **kwargs)
    return buffer.getvalue().strip()


def distribuicao(tokens: Sequence[str]) -> nltk.FreqDist:
    """Constrói a distribuição de frequências dos tokens."""
    return nltk.FreqDist(tokens)


def mais_comuns(tokens: Sequence[str], n: int = 15) -> list[tuple[str, int]]:
    """As ``n`` palavras mais frequentes, em ordem decrescente."""
    return distribuicao(tokens).most_common(n)


def hapax_legomena(tokens: Sequence[str], limite: int | None = None) -> list[str]:
    """Palavras que ocorrem exatamente uma vez.

    Costumam ser a maior fatia do vocabulário — um bom argumento visual para
    explicar por que a lei de Zipf importa.
    """
    unicos = distribuicao(tokens).hapaxes()
    return unicos[:limite] if limite is not None else unicos


def concordancia(
    tokens: Sequence[str],
    palavra: str,
    linhas: int = 5,
    largura: int = 76,
) -> list[str]:
    """KWIC — ocorrências da palavra com o contexto ao redor."""
    texto = nltk.Text(tokens)
    return [
        ocorrencia.line
        for ocorrencia in texto.concordance_list(palavra, width=largura, lines=linhas)
    ]


def similares(tokens: Sequence[str], palavra: str, n: int = 10) -> list[str]:
    """Palavras que aparecem nos mesmos contextos que ``palavra``.

    Não é semântica de verdade: é distribucional. Em textos curtos o resultado
    costuma ser ruidoso — e observar esse ruído faz parte da aula.
    """
    texto = nltk.Text(tokens)
    saida = _capturar(texto.similar, palavra, num=n)
    if not saida or saida.lower().startswith("no matches"):
        return []
    return saida.split()


def colocacoes(
    tokens: Sequence[str], n: int = 10, janela: int = 2
) -> list[tuple[str, ...]]:
    """Bigramas que ocorrem juntos com mais frequência do que o acaso explicaria."""
    texto = nltk.Text(tokens)
    return [tuple(par) for par in texto.collocation_list(num=n, window_size=janela)]


def plotar_frequencias(
    tokens: Sequence[str],
    caminho: Path | str,
    n: int = 20,
    titulo: str = "Palavras mais frequentes",
) -> Path:
    """Gera um gráfico de barras das ``n`` palavras mais frequentes."""
    itens = mais_comuns(tokens, n)
    destino = Path(caminho)
    destino.parent.mkdir(parents=True, exist_ok=True)

    plt = _pyplot()
    figura, eixo = plt.subplots(figsize=(10, 5))
    if itens:
        palavras = [palavra for palavra, _ in itens]
        contagens = [contagem for _, contagem in itens]
        eixo.bar(palavras, contagens, color="#3b6ea5")
        eixo.set_ylabel("ocorrências")
        # Contagem é discreta: sem isso o eixo mostra "1.75 ocorrências".
        eixo.yaxis.get_major_locator().set_params(integer=True)
        eixo.tick_params(axis="x", rotation=45)
        for rotulo in eixo.get_xticklabels():
            rotulo.set_horizontalalignment("right")
    eixo.set_title(titulo)
    figura.tight_layout()
    figura.savefig(destino, dpi=120)
    plt.close(figura)
    return destino


def plotar_dispersao(
    tokens: Sequence[str],
    alvos: Sequence[str],
    caminho: Path | str,
    titulo: str = "Dispersão lexical",
) -> Path:
    """Gráfico de dispersão: onde cada palavra-alvo cai ao longo do texto.

    Cada traço é uma ocorrência, e o eixo X é a posição no texto. Serve para
    ver se um termo se concentra num trecho ou se espalha pelo todo.
    """
    destino = Path(caminho)
    destino.parent.mkdir(parents=True, exist_ok=True)
    minusculos = [token.lower() for token in tokens]

    plt = _pyplot()
    figura, eixo = plt.subplots(figsize=(10, 0.6 * max(len(alvos), 1) + 2))
    for altura, alvo in enumerate(alvos):
        posicoes = [i for i, token in enumerate(minusculos) if token == alvo.lower()]
        eixo.plot(
            posicoes,
            [altura] * len(posicoes),
            "|",
            markersize=14,
            color="#b5482c",
        )
    eixo.set_yticks(range(len(alvos)))
    eixo.set_yticklabels(alvos)
    eixo.set_ylim(-1, len(alvos))
    eixo.set_xlabel("posição do token no texto")
    eixo.set_title(titulo)
    figura.tight_layout()
    figura.savefig(destino, dpi=120)
    plt.close(figura)
    return destino


def escolher_alvo(
    freq: nltk.FreqDist, alternativa: str = "", tamanho_minimo: int = 5
) -> str:
    """Escolhe uma palavra-alvo que de fato ocorra na distribuição.

    Usado quando a palavra pedida não aparece na fonte — pedir concordância de
    ``linguagem`` num romance do século XIX devolveria uma tela vazia. A
    preferência é por palavras longas: as curtas quase sempre são funcionais e
    dão um KWIC sem graça.
    """
    for palavra, _ in freq.most_common():
        if len(palavra) >= tamanho_minimo and palavra.isalpha():
            return palavra
    return freq.max() if len(freq) else alternativa


def _pyplot():
    """Importa o pyplot garantindo um backend que funcione sem tela.

    O import é adiado para que quem só usa a parte textual do pacote não pague
    o custo de carregar o matplotlib.

    O backend ``inline`` do Jupyter é preservado: forçar ``Agg`` por cima dele
    desligaria os gráficos inline do notebook a partir da primeira chamada a
    :func:`plotar_frequencias` — um efeito colateral global bem desagradável
    para quem está experimentando célula a célula.
    """
    import matplotlib

    if "inline" not in matplotlib.get_backend().lower():
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def corrigir_cp1252(token: str) -> str:
    """Conserta a pontuação tipográfica mal decodificada do corpus Machado.

    O NLTK lê o corpus como ISO-8859-1, mas os arquivos originais usam
    Windows-1252. O resultado é que travessão, aspas curvas e apóstrofo viram
    caracteres de controle invisíveis — o travessão (``0x97``) chega a aparecer
    entre os 15 tokens mais frequentes de *Dom Casmurro* como um token em
    branco. Reinterpretar o byte na tabela certa resolve.

    Tokens que não são representáveis em latin-1, ou cujo byte não existe em
    cp1252, voltam intactos.
    """
    try:
        return token.encode("latin-1").decode("cp1252")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return token


def carregar_machado(
    obra: str = OBRA_PADRAO,
    limite: int | None = 20000,
    *,
    corrigir_encoding: bool = True,
) -> list[str]:
    """Carrega os tokens de uma obra do corpus Machado de Assis.

    Args:
        obra: identificador no corpus (ver :func:`obras_machado`).
        limite: corta nos primeiros ``limite`` tokens para manter a demo ágil;
            ``None`` carrega a obra inteira.
        corrigir_encoding: aplica :func:`corrigir_cp1252` em cada token.
    """
    exigir(por_pacote("machado"))
    palavras = machado.words(obra)
    tokens = list(palavras[:limite] if limite is not None else palavras)
    return [corrigir_cp1252(token) for token in tokens] if corrigir_encoding else tokens


def obras_machado(prefixo: str = "romance/") -> list[str]:
    """Lista os arquivos disponíveis no corpus Machado."""
    exigir(por_pacote("machado"))
    return [arquivo for arquivo in machado.fileids() if arquivo.startswith(prefixo)]


def analisar_estatisticas_lexicais(
    tokens: Sequence[str],
    *,
    palavra_alvo: str = "linguagem",
    corpus_machado: bool = False,
    obra: str = OBRA_PADRAO,
    diretorio_saida: Path | str | None = None,
    palavras_dispersao: Sequence[str] = (),
    top_n: int = 15,
) -> ResultadoLexical:
    """Executa a análise lexical completa do módulo 4.

    Args:
        tokens: tokens a analisar (normalmente já limpos pelo módulo 3).
        palavra_alvo: alvo da concordância e da busca por similares.
        corpus_machado: quando ``True``, troca os tokens pelo corpus literário —
            textos longos dão resultados muito mais ricos em ``similar`` e
            ``collocations``.
        diretorio_saida: onde salvar os PNGs. ``None`` desliga os gráficos.
    """
    fonte = "texto de exemplo"
    if corpus_machado:
        tokens = carregar_machado(obra)
        fonte = f"corpus machado — {titulo_da_obra(obra)}"

    freq = distribuicao(tokens)
    graficos: list[Path] = []

    solicitado = palavra_alvo
    if not freq[palavra_alvo]:
        palavra_alvo = escolher_alvo(freq, alternativa=palavra_alvo)

    if diretorio_saida is not None:
        pasta = Path(diretorio_saida)
        graficos.append(
            plotar_frequencias(
                tokens,
                pasta / "frequencias.png",
                n=20,
                titulo=f"Palavras mais frequentes — {fonte}",
            )
        )
        alvos = list(palavras_dispersao) or [
            palavra for palavra, _ in freq.most_common(5)
        ]
        if alvos:
            graficos.append(
                plotar_dispersao(
                    tokens,
                    alvos,
                    pasta / "dispersao.png",
                    titulo=f"Dispersão lexical — {fonte}",
                )
            )

    return ResultadoLexical(
        total_tokens=len(tokens),
        vocabulario=len(freq),
        mais_comuns=freq.most_common(top_n),
        hapaxes=hapax_legomena(tokens, limite=15),
        concordancia=concordancia(tokens, palavra_alvo),
        similares=similares(tokens, palavra_alvo),
        colocacoes=colocacoes(tokens),
        palavra_alvo=palavra_alvo,
        graficos=graficos,
        fonte=fonte,
        alvo_solicitado=solicitado,
    )


__all__ = [
    "OBRA_PADRAO",
    "TITULOS_MACHADO",
    "ResultadoLexical",
    "analisar_estatisticas_lexicais",
    "carregar_machado",
    "colocacoes",
    "concordancia",
    "corrigir_cp1252",
    "distribuicao",
    "escolher_alvo",
    "hapax_legomena",
    "titulo_da_obra",
    "mais_comuns",
    "obras_machado",
    "plotar_dispersao",
    "plotar_frequencias",
    "similares",
]
