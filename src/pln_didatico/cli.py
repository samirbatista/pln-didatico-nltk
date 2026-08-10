"""Interface de linha de comando.

Cada subcomando corresponde a um módulo do planejamento, e ``pipeline`` (o
padrão) roda os seis em sequência::

    pln-didatico                       # pipeline completo, texto de exemplo
    pln-didatico tokenizacao           # só o módulo 2
    pln-didatico tagging --completo    # módulo 5 com o Mac-Morpho inteiro
    pln-didatico pipeline --arquivo meu.txt --machado

``main`` recebe ``argv`` e devolve o código de saída, o que torna a CLI
testável sem subprocessos.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from . import apresentacao, textos
from .chunking import GRAMATICA_PADRAO, demonstrar_chunking
from .lexical import analisar_estatisticas_lexicais
from .normalizacao import demonstrar_normalizacao
from .pipeline import executar_pipeline
from .recursos import RECURSOS, RecursoIndisponivelError, configurar_ambiente, por_pacote
from .tagging import LIMITE_PADRAO, etiquetar, treinar_e_testar_taggers
from .tokenizacao import demonstrar_tokenizacao, tokenizar_palavras, tokenizar_regexp

SAIDA_PADRAO = Path("saida")

DESCRICAO = """\
Pipeline didático de Processamento de Linguagem Natural com NLTK.

Cada subcomando isola um módulo do roteiro para que dê para observar uma etapa
de cada vez. Sem subcomando, roda o pipeline inteiro.
"""


#: Valores padrão de todas as opções.
#:
#: Os argumentos são declarados com ``default=SUPPRESS`` e os padrões aplicados
#: depois do parse. Sem isso, um parser-pai compartilhado faria o subcomando
#: sobrescrever com o próprio default o que veio antes dele — ou seja,
#: ``pln-didatico --saida X pipeline`` perderia o ``X``.
PADROES = {
    "texto": None,
    "arquivo": None,
    "saida": SAIDA_PADRAO,
    "sem_graficos": False,
    "sem_download": False,
    "palavra": "linguagem",
    "machado": False,
    "completo": False,
    "limite": LIMITE_PADRAO,
    "tags_originais": False,
}

_SUP = argparse.SUPPRESS


def _opcoes_comuns() -> argparse.ArgumentParser:
    """Opções aceitas tanto antes quanto depois do subcomando."""
    comum = argparse.ArgumentParser(add_help=False)
    comum.add_argument(
        "--texto",
        default=_SUP,
        help="texto a processar (por padrão usa o texto de exemplo embutido)",
    )
    comum.add_argument(
        "--arquivo",
        type=Path,
        default=_SUP,
        help="arquivo .txt a processar; tem precedência sobre --texto",
    )
    comum.add_argument(
        "--saida",
        type=Path,
        default=_SUP,
        help=f"pasta dos gráficos gerados (padrão: {SAIDA_PADRAO})",
    )
    comum.add_argument(
        "--sem-graficos", action="store_true", default=_SUP,
        help="não gerar os PNGs do módulo 4",
    )
    comum.add_argument(
        "--sem-download", action="store_true", default=_SUP,
        help="não acessar a rede; usa apenas o que já está em disco",
    )
    comum.add_argument(
        "--palavra", default=_SUP,
        help="palavra-alvo de concordance() e similar() (padrão: linguagem)",
    )
    return comum


def construir_parser() -> argparse.ArgumentParser:
    comum = _opcoes_comuns()
    parser = argparse.ArgumentParser(
        prog="pln-didatico",
        description=DESCRICAO,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        parents=[comum],
    )

    sub = parser.add_subparsers(dest="comando", metavar="COMANDO")
    sub.add_parser("setup", parents=[comum], help="módulo 1 — recursos do NLTK")
    sub.add_parser("tokenizacao", parents=[comum], help="módulo 2 — sentenciação e tokenização")
    sub.add_parser("normalizacao", parents=[comum], help="módulo 3 — stopwords e stemming RSLP")

    lexical = sub.add_parser("lexical", parents=[comum], help="módulo 4 — FreqDist e classe Text")
    tagging = sub.add_parser("tagging", parents=[comum], help="módulo 5 — Default e UnigramTagger")
    sub.add_parser("chunking", parents=[comum], help="módulo 6 — sintagmas via RegexpParser")
    pipeline = sub.add_parser("pipeline", parents=[comum], help="roda os seis módulos (padrão)")

    for alvo in (lexical, pipeline):
        alvo.add_argument(
            "--machado", action="store_true", default=_SUP,
            help="usar uma obra do corpus Machado em vez do texto de exemplo",
        )
    for alvo in (tagging, pipeline):
        alvo.add_argument(
            "--completo", action="store_true", default=_SUP,
            help="treinar no Mac-Morpho inteiro (~51k sentenças, ~4x mais lento)",
        )
    tagging.add_argument(
        "--limite", type=int, default=_SUP,
        help=f"sentenças usadas quando não for --completo (padrão: {LIMITE_PADRAO})",
    )
    tagging.add_argument(
        "--tags-originais", action="store_true", default=_SUP,
        help="não simplificar as etiquetas compostas do Mac-Morpho (N|AP → N)",
    )

    return parser


def analisar_argumentos(argv: Sequence[str] | None) -> argparse.Namespace:
    """Faz o parse e completa o namespace com os padrões de :data:`PADROES`."""
    args = construir_parser().parse_args(argv)
    for nome, valor in PADROES.items():
        if not hasattr(args, nome):
            setattr(args, nome, valor)
    return args


def _carregar_texto(args: argparse.Namespace) -> str:
    if args.arquivo:
        return args.arquivo.read_text(encoding="utf-8")
    if args.texto:
        return args.texto
    return textos.TEXTO_EXEMPLO


def _diretorio_graficos(args: argparse.Namespace) -> Path | None:
    return None if args.sem_graficos else args.saida


def _tokens_limpos(texto: str) -> list[str]:
    """Atalho módulo 2 → módulo 3, usado pelos subcomandos isolados."""
    return demonstrar_normalizacao(tokenizar_regexp(texto)).tokens_sem_stopwords


def _comando_setup(args: argparse.Namespace, escrever) -> int:
    relatorio = configurar_ambiente(
        RECURSOS, permitir_download=not args.sem_download, silencioso=False
    )
    escrever(apresentacao.formatar_ambiente(relatorio))
    return 0 if relatorio.pronto else 1


def _comando_tokenizacao(args: argparse.Namespace, escrever) -> int:
    escrever(apresentacao.formatar_tokenizacao(demonstrar_tokenizacao(_carregar_texto(args))))
    return 0


def _comando_normalizacao(args: argparse.Namespace, escrever) -> int:
    tokens = tokenizar_regexp(_carregar_texto(args))
    escrever(apresentacao.formatar_normalizacao(demonstrar_normalizacao(tokens)))
    return 0


def _comando_lexical(args: argparse.Namespace, escrever) -> int:
    resultado = analisar_estatisticas_lexicais(
        _tokens_limpos(_carregar_texto(args)),
        palavra_alvo=args.palavra,
        corpus_machado=args.machado,
        diretorio_saida=_diretorio_graficos(args),
        palavras_dispersao=textos.PALAVRAS_DISPERSAO,
    )
    escrever(apresentacao.formatar_lexical(resultado))
    return 0


def _comando_tagging(args: argparse.Namespace, escrever) -> int:
    limite = None if args.completo else args.limite
    tokens = tokenizar_palavras(textos.SENTENCA_EXEMPLO)
    relatorio, _ = treinar_e_testar_taggers(
        limite,
        simplificar=not args.tags_originais,
        tokens_exemplo=tokens,
    )
    escrever(apresentacao.formatar_tagging(relatorio))
    return 0


def _comando_chunking(args: argparse.Namespace, escrever) -> int:
    if por_pacote("mac_morpho").disponivel():
        tokens = tokenizar_palavras(textos.SENTENCA_EXEMPLO)
        _, tagger = treinar_e_testar_taggers(LIMITE_PADRAO)
        sentenca = etiquetar(tagger, tokens)
    else:
        escrever(
            "  (mac_morpho indisponível — usando a sentença de referência etiquetada)"
        )
        sentenca = list(textos.SENTENCA_ETIQUETADA_EXEMPLO)
    escrever(apresentacao.formatar_chunking(demonstrar_chunking(sentenca, GRAMATICA_PADRAO)))
    return 0


def _comando_pipeline(args: argparse.Namespace, escrever) -> int:
    resultado = executar_pipeline(
        _carregar_texto(args),
        permitir_download=not args.sem_download,
        diretorio_saida=_diretorio_graficos(args),
        limite_macmorpho=None if args.completo else LIMITE_PADRAO,
        incluir_machado=args.machado,
        palavra_alvo=args.palavra,
    )

    escrever(apresentacao.formatar_ambiente(resultado.ambiente))
    if resultado.tokenizacao:
        escrever(apresentacao.formatar_tokenizacao(resultado.tokenizacao))
    if resultado.normalizacao:
        escrever(apresentacao.formatar_normalizacao(resultado.normalizacao))
    if resultado.lexical:
        escrever(apresentacao.formatar_lexical(resultado.lexical))
    if resultado.tagging:
        escrever(apresentacao.formatar_tagging(resultado.tagging))
    if resultado.chunking:
        escrever(apresentacao.formatar_chunking(resultado.chunking))

    if resultado.avisos:
        escrever(apresentacao.titulo("AVISOS"))
        for aviso in resultado.avisos:
            escrever(f"  ! {aviso}")

    escrever(
        f"\n{resultado.modulos_executados}/6 módulos executados."
        + (f" {len(resultado.avisos)} aviso(s)." if resultado.avisos else "")
    )
    return 0


COMANDOS = {
    "setup": _comando_setup,
    "tokenizacao": _comando_tokenizacao,
    "normalizacao": _comando_normalizacao,
    "lexical": _comando_lexical,
    "tagging": _comando_tagging,
    "chunking": _comando_chunking,
    "pipeline": _comando_pipeline,
}


def main(argv: Sequence[str] | None = None, escrever=print) -> int:
    """Ponto de entrada testável.

    Args:
        argv: argumentos sem o nome do programa. ``None`` usa ``sys.argv``.
        escrever: função de saída, injetável nos testes.

    Returns:
        Código de saída do processo.
    """
    args = analisar_argumentos(argv)
    comando = COMANDOS[args.comando or "pipeline"]
    try:
        return comando(args, escrever)
    except RecursoIndisponivelError as erro:
        escrever(f"\nERRO: {erro}")
        return 2
    except FileNotFoundError as erro:
        escrever(f"\nERRO: arquivo não encontrado — {erro.filename}")
        return 2


def executar() -> None:
    """Wrapper usado pelo entry point do console."""
    sys.exit(main())


__all__ = [
    "COMANDOS",
    "PADROES",
    "analisar_argumentos",
    "construir_parser",
    "executar",
    "main",
]
