"""Camada de apresentação: transforma os resultados dos módulos em texto didático.

A lógica de PLN vive nos módulos ``tokenizacao``, ``normalizacao``, ``lexical``,
``tagging`` e ``chunking``, e todos eles retornam *dataclasses* — nenhum deles
imprime nada. Toda a formatação fica aqui.

A separação existe por dois motivos: os testes podem verificar valores em vez
de vasculhar ``stdout``, e o notebook pode reaproveitar os mesmos objetos sem
herdar a formatação de terminal.
"""

from __future__ import annotations

import shutil
from typing import Iterable, Sequence

from .chunking import ResultadoChunking
from .lexical import ResultadoLexical
from .normalizacao import ResultadoNormalizacao
from .recursos import RelatorioAmbiente
from .tagging import ResultadoTagging
from .tokenizacao import ResultadoTokenizacao

LARGURA_MAXIMA = 88


def largura() -> int:
    """Largura do terminal, limitada para não esticar demais em telas largas."""
    return min(shutil.get_terminal_size((80, 24)).columns, LARGURA_MAXIMA)


def titulo(texto: str, numero: int | None = None) -> str:
    """Cabeçalho de módulo com moldura."""
    rotulo = f" MÓDULO {numero}: {texto} " if numero is not None else f" {texto} "
    linha = "═" * largura()
    return f"\n{linha}\n{rotulo.center(largura(), '═')}\n{linha}"


def subtitulo(texto: str) -> str:
    return f"\n▸ {texto}\n{'─' * min(len(texto) + 2, largura())}"


def explicacao(texto: str) -> str:
    """Bloco de comentário pedagógico, recuado e marcado."""
    return "\n".join(f"  ⓘ  {linha}" for linha in _quebrar(texto, largura() - 5))


def _quebrar(texto: str, colunas: int) -> list[str]:
    import textwrap

    return textwrap.wrap(texto, colunas) or [""]


def amostra(itens: Sequence, limite: int = 12) -> str:
    """Mostra os primeiros itens e sinaliza quantos ficaram de fora."""
    visiveis = ", ".join(repr(item) for item in itens[:limite])
    resto = len(itens) - limite
    return f"[{visiveis}{f', … +{resto}' if resto > 0 else ''}]"


def tabela(linhas: Iterable[Sequence[str]], cabecalho: Sequence[str]) -> str:
    """Tabela ASCII com colunas dimensionadas pelo conteúdo."""
    dados = [[str(celula) for celula in linha] for linha in linhas]
    colunas = [str(c) for c in cabecalho]
    larguras = [
        max(len(colunas[i]), *(len(linha[i]) for linha in dados)) if dados else len(colunas[i])
        for i in range(len(colunas))
    ]

    def formatar(celulas: Sequence[str]) -> str:
        return "  ".join(celula.ljust(larguras[i]) for i, celula in enumerate(celulas))

    separador = "  ".join("-" * w for w in larguras)
    return "\n".join([formatar(colunas), separador, *(formatar(linha) for linha in dados)])


# --------------------------------------------------------------------------- #
# Módulo 1
# --------------------------------------------------------------------------- #
def formatar_ambiente(relatorio: RelatorioAmbiente) -> str:
    partes = [titulo("INICIALIZAÇÃO E CARGA DE RECURSOS", 1)]
    linhas = []
    for recurso in relatorio.ja_presentes:
        linhas.append(("✓ já presente", recurso.pacote, recurso.descricao))
    for recurso in relatorio.baixados:
        linhas.append(("↓ baixado", recurso.pacote, recurso.descricao))
    for recurso in relatorio.falharam:
        linhas.append(("✗ indisponível", recurso.pacote, recurso.descricao))

    partes.append(tabela(linhas, ("situação", "pacote", "para que serve")))
    if relatorio.pronto:
        partes.append(explicacao(f"Todos os {relatorio.total} recursos estão prontos para uso."))
    else:
        faltando = ", ".join(r.pacote for r in relatorio.falharam)
        partes.append(
            explicacao(
                f"Não foi possível obter: {faltando}. Os módulos que dependem "
                "desses recursos serão pulados; verifique a conexão de rede."
            )
        )
    return "\n".join(partes)


# --------------------------------------------------------------------------- #
# Módulo 2
# --------------------------------------------------------------------------- #
def formatar_tokenizacao(resultado: ResultadoTokenizacao) -> str:
    partes = [titulo("SEGMENTAÇÃO E TOKENIZAÇÃO", 2)]

    partes.append(subtitulo(f"sent_tokenize — {resultado.total_sentencas} sentenças"))
    for i, sentenca in enumerate(resultado.sentencas, 1):
        partes.append(f"  {i:>2}. {sentenca}")

    partes.append(subtitulo(f"word_tokenize — {resultado.total_palavras} tokens"))
    partes.append(f"  {amostra(resultado.palavras, 20)}")

    partes.append(
        subtitulo(f"RegexpTokenizer(r'\\w+') — {len(resultado.palavras_regexp)} tokens")
    )
    partes.append(f"  {amostra(resultado.palavras_regexp, 20)}")

    partes.append(subtitulo("o que o regexp descartou"))
    partes.append(f"  {amostra(sorted(set(resultado.descartados_pelo_regexp)), 20)}")

    partes.append(
        explicacao(
            "O word_tokenize preserva a pontuação como tokens próprios, enquanto o "
            "RegexpTokenizer já entrega a lista limpa. Repare no preço disso: números "
            "decimais como 3,14 e datas como 07/04/2024 são estilhaçados pelo regexp, "
            "porque a vírgula e a barra não casam com \\w. Repare também que 'Dr.' não "
            "encerrou sentença — o Punkt é um modelo treinado, não um split por ponto."
        )
    )
    partes.append(
        explicacao(
            f"Média de {resultado.media_palavras_por_sentenca:.1f} palavras por sentença."
        )
    )
    return "\n".join(partes)


# --------------------------------------------------------------------------- #
# Módulo 3
# --------------------------------------------------------------------------- #
def formatar_normalizacao(resultado: ResultadoNormalizacao) -> str:
    partes = [titulo("FILTRAGEM E NORMALIZAÇÃO MORFOLÓGICA", 3)]

    partes.append(
        subtitulo(
            f"stopwords removidas — {len(resultado.stopwords_removidas)} de "
            f"{len(resultado.tokens_minusculos)} tokens "
            f"({resultado.taxa_reducao_stopwords:.0%})"
        )
    )
    partes.append(f"  {amostra(sorted(set(resultado.stopwords_removidas)), 20)}")

    partes.append(subtitulo(f"tokens sobreviventes — {len(resultado.tokens_sem_stopwords)}"))
    partes.append(f"  {amostra(resultado.tokens_sem_stopwords, 20)}")

    partes.append(subtitulo("palavra → radical (RSLP)"))
    vistos: set[str] = set()
    linhas = []
    for palavra, radical in resultado.pares:
        if palavra in vistos:
            continue
        vistos.add(palavra)
        linhas.append((palavra, "→", radical))
        if len(linhas) >= 15:
            break
    partes.append(tabela(linhas, ("palavra", "", "radical")))

    if resultado.familias:
        partes.append(subtitulo("famílias que colapsaram no mesmo radical"))
        familias = sorted(resultado.familias.items(), key=lambda par: -len(par[1]))
        for radical, palavras in familias[:10]:
            partes.append(f"  {radical:<14} ← {', '.join(palavras)}")

    partes.append(
        explicacao(
            "O RSLP corta sufixos por regras, então o radical nem sempre é uma palavra "
            "real — 'corr' não existe no dicionário. Isso é stemming, não lematização: "
            "o objetivo é só fazer variantes da mesma família caírem no mesmo balde."
        )
    )
    partes.append(
        explicacao(
            f"O stemming encolheu o vocabulário em {resultado.taxa_reducao_vocabulario:.0%}."
        )
    )
    return "\n".join(partes)


# --------------------------------------------------------------------------- #
# Módulo 4
# --------------------------------------------------------------------------- #
def formatar_lexical(resultado: ResultadoLexical) -> str:
    partes = [titulo("EXPLORAÇÃO ESTATÍSTICA E LEXICAL", 4)]
    partes.append(f"\n  fonte: {resultado.fonte}")
    partes.append(
        f"  {resultado.total_tokens} ocorrências · {resultado.vocabulario} palavras "
        f"distintas · riqueza lexical {resultado.riqueza_lexical:.3f}"
    )

    partes.append(subtitulo("FreqDist.most_common()"))
    partes.append(
        tabela(
            [(palavra, str(n)) for palavra, n in resultado.mais_comuns],
            ("palavra", "ocorrências"),
        )
    )

    partes.append(subtitulo(f"hapax legomena — {len(resultado.hapaxes)} primeiros"))
    partes.append(f"  {amostra(resultado.hapaxes, 15)}")

    if resultado.alvo_substituido:
        partes.append(
            explicacao(
                f"'{resultado.alvo_solicitado}' não ocorre nesta fonte; "
                f"a análise de contexto usou '{resultado.palavra_alvo}'."
            )
        )

    partes.append(subtitulo(f"Text.concordance('{resultado.palavra_alvo}') — KWIC"))
    if resultado.concordancia:
        for linha in resultado.concordancia:
            partes.append(f"  {linha}")
    else:
        partes.append(f"  (sem ocorrências de '{resultado.palavra_alvo}')")

    partes.append(subtitulo(f"Text.similar('{resultado.palavra_alvo}')"))
    partes.append(f"  {', '.join(resultado.similares) or '(sem resultados)'}")

    partes.append(subtitulo("Text.collocations()"))
    if resultado.colocacoes:
        for par in resultado.colocacoes:
            partes.append(f"  · {' '.join(par)}")
    else:
        partes.append("  (nenhuma colocação significativa)")

    if resultado.graficos:
        partes.append(subtitulo("gráficos gerados"))
        for caminho in resultado.graficos:
            partes.append(f"  · {caminho}")

    partes.append(
        explicacao(
            "similar() é distribucional, não semântico: ele lista palavras que aparecem "
            "nos mesmos contextos. Em textos curtos o resultado é ruidoso ou vazio — "
            "rode com --machado para ver a diferença que um corpus grande faz."
        )
    )
    return "\n".join(partes)


# --------------------------------------------------------------------------- #
# Módulo 5
# --------------------------------------------------------------------------- #
def formatar_tagging(resultado: ResultadoTagging) -> str:
    partes = [titulo("ETIQUETAGEM MORFOSSINTÁTICA (PoS TAGGING)", 5)]
    partes.append(
        f"\n  treino: {resultado.sentencas_treino} sentenças · "
        f"teste: {resultado.sentencas_teste} sentenças · "
        f"{resultado.etiquetas_distintas} etiquetas distintas"
        f"{' (simplificadas)' if resultado.simplificado else ''}"
    )

    partes.append(subtitulo("acurácia sobre o conjunto de teste"))
    partes.append(
        tabela(
            [
                ("DefaultTagger('N')", f"{resultado.acuracia_baseline:.2%}", "baseline"),
                (
                    "UnigramTagger + backoff",
                    f"{resultado.acuracia_unigrama:.2%}",
                    f"+{resultado.ganho:.2%} ({resultado.ganho_relativo:.1f}×)",
                ),
            ],
            ("etiquetador", "acurácia", "observação"),
        )
    )

    if resultado.exemplo:
        partes.append(subtitulo("sentença de exemplo etiquetada"))
        partes.append(
            "  " + "  ".join(f"{palavra}/{etiqueta}" for palavra, etiqueta in resultado.exemplo)
        )

    partes.append(
        explicacao(
            "O baseline chuta N para tudo e mesmo assim não zera, porque substantivo é a "
            "classe mais comum. O UnigramTagger memoriza a etiqueta mais frequente de "
            "cada palavra vista no treino; o backoff é o que salva as palavras "
            "desconhecidas, que sem ele ficariam sem etiqueta nenhuma."
        )
    )
    return "\n".join(partes)


# --------------------------------------------------------------------------- #
# Módulo 6
# --------------------------------------------------------------------------- #
def formatar_chunking(resultado: ResultadoChunking) -> str:
    partes = [titulo("ANÁLISE SINTÁTICA RASA (CHUNKING)", 6)]

    partes.append(subtitulo("gramática"))
    for linha in resultado.gramatica.strip().splitlines():
        partes.append(f"  {linha.strip()}")

    partes.append(subtitulo("entrada etiquetada"))
    partes.append(
        "  " + "  ".join(f"{palavra}/{etiqueta}" for palavra, etiqueta in resultado.sentenca)
    )

    partes.append(subtitulo("árvore resultante"))
    for linha in resultado.representacao.splitlines():
        partes.append(f"  {linha}")

    partes.append(subtitulo("sintagmas identificados"))
    for sintagma in resultado.sintagmas_nominais:
        partes.append(f"  NP → {sintagma}")
    for sintagma in resultado.sintagmas_preposicionados:
        partes.append(f"  PP → {sintagma}")
    if not resultado.sintagmas_nominais and not resultado.sintagmas_preposicionados:
        partes.append("  (nenhum sintagma casou com a gramática)")

    partes.append(
        explicacao(
            f"{resultado.cobertura:.0%} dos tokens caíram dentro de algum chunk. O que "
            "sobra de fora são verbos, advérbios e pontuação — o chunking é raso de "
            "propósito: agrupa o que é fácil e não tenta montar a árvore inteira."
        )
    )
    return "\n".join(partes)


__all__ = [
    "amostra",
    "explicacao",
    "formatar_ambiente",
    "formatar_chunking",
    "formatar_lexical",
    "formatar_normalizacao",
    "formatar_tagging",
    "formatar_tokenizacao",
    "largura",
    "subtitulo",
    "tabela",
    "titulo",
]
