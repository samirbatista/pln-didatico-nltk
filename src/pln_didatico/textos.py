"""Textos de exemplo para que o pipeline rode do início ao fim sem dependências externas.

O texto padrão foi escrito de propósito com armadilhas didáticas:

* abreviações com ponto final (``Dr.``) que **não** encerram sentenças;
* números com vírgula decimal (``3,14``) e datas (``07/04/2024``);
* formas verbais flexionadas da mesma raiz (``correndo``, ``correram``,
  ``correríamos``) para observar o stemmer RSLP;
* uma sentença simples e bem comportada (``O menino leu o livro novo.``)
  que serve de vitrine para o etiquetador e para o chunking.
"""

from __future__ import annotations

TEXTO_EXEMPLO = """\
O Processamento de Linguagem Natural estuda como os computadores conseguem interpretar a \
linguagem humana. Em 1950, o matemático Alan Turing propôs um teste famoso: uma máquina \
seria considerada inteligente se conversasse sem que o interlocutor percebesse a diferença. \
Desde então, pesquisadores vêm construindo modelos cada vez mais sofisticados.

A biblioteca NLTK nasceu com propósito didático e reúne corpora anotados, algoritmos \
clássicos e ferramentas de análise linguística. Os estudantes que corriam atrás de \
bibliotecas fechadas passaram a correr menos: bastava importar o módulo e começar a \
experimentar. Muitos deles correram para os corpora em português.

Neste roteiro vamos segmentar sentenças, tokenizar palavras, remover as chamadas stopwords \
e radicalizar os termos restantes. Depois disso, contaremos frequências, treinaremos um \
etiquetador morfossintático e identificaremos sintagmas nominais. Cada etapa transforma o \
texto bruto em uma representação mais estruturada.

Repare que a pontuação importa. A abreviação Dr. não encerra uma frase, embora termine com \
ponto final. Números como 3,14 e datas como 07/04/2024 também desafiam o tokenizador. O \
menino leu o livro novo e a menina comprou dois cadernos amarelos. Correndo, correram, \
correríamos: as três formas compartilham o mesmo radical."""

#: Sentença curta usada nos módulos 5 e 6 (critério de validação do planejamento).
SENTENCA_EXEMPLO = "O menino leu o livro novo."

#: Etiquetagem de referência da :data:`SENTENCA_EXEMPLO` no padrão Mac-Morpho.
#: Serve de plano B quando os corpora grandes não estão disponíveis.
SENTENCA_ETIQUETADA_EXEMPLO = [
    ("O", "ART"),
    ("menino", "N"),
    ("leu", "V"),
    ("o", "ART"),
    ("livro", "N"),
    ("novo", "ADJ"),
    (".", "PU"),
]

#: Verbos flexionados usados para demonstrar a radicalização RSLP.
VERBOS_FLEXIONADOS = [
    "correndo",
    "correram",
    "correríamos",
    "corredor",
    "estudante",
    "estudando",
    "estudos",
    "linguagem",
    "linguística",
]

#: Palavras acompanhadas ao longo do texto no gráfico de dispersão lexical.
PALAVRAS_DISPERSAO = ["linguagem", "texto", "corpora", "palavras", "sentenças"]
