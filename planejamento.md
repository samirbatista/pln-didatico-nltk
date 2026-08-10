# **Documento de Planejamento de Software (Didático)**

**Projeto:** Pipeline Didático de Processamento de Linguagem Natural com NLTK  
**Linguagem / Plataforma:** Python 3.x / NLTK (*Natural Language Toolkit*)  
**Objetivo:** Implementar uma aplicação modular para demonstrar e observar o funcionamento prático dos principais conceitos e submódulos do NLTK aplicados à língua portuguesa.

## **1\. Visão Geral e Objetivos Pedagógicos**

### **1.1 Objetivo Geral**

Construir um script/notebook estruturado em etapas sequenciais que processe textos em português, permitindo ao estudante visualizar a transformação do dado textual bruto em cada fase do ciclo clássico de PLN.

### **1.2 Objetivos Específicos**

* Demonstrar o gerenciamento e *download* de recursos e *corpora* do NLTK (nltk.download).  
* Observar a diferença prática entre segmentação de sentenças (*sentencizer*) e de palavras (*tokenizers*).  
* Aplicar técnicas de limpeza, remoção de *stopwords* e radicalização (*stemming*) com o algoritmo RSLP.  
* Realizar análises lexicais e de frequência com FreqDist e a classe nltk.Text.  
* Construir e avaliar etiquetadores morfossintáticos (*PoS Taggers*) baseados em regras e unigramas com o corpus *Mac-Morpho*.  
* Definir gramáticas para análise sintática rasa (*Chunking*) usando expressões regulares (RegexpParser).

## **2\. Requisitos e Configuração do Ambiente**

### **2.1 Dependências de Software**

* **Interpretador:** Python 3.9+  
* **Bibliotecas:**  
  * nltk  
  * matplotlib (para gráficos de dispersão e distribuições de frequência)

### **2.2 Recursos do NLTK a serem Carregados**

No início da execução, a aplicação deve verificar e baixar os seguintes pacotes:

* punkt / punkt\_tab (modelos de sentenciação e tokenização)  
* stopwords (dicionário de palavras funcionais em português)  
* rslp (Removedor de Sufixos da Língua Portuguesa)  
* mac\_morpho (corpus anotado em português para treino de PoS tagging)  
* machado (corpus de obras literárias para análise exploratória)

## **3\. Arquitetura do Pipeline Didático**

A aplicação será dividida em **6 módulos sequenciais**, onde a saída de cada etapa serve de entrada (ou comparação) para a seguinte:

\[ Entrada de Texto / Corpus \]  
             │  
             ▼  
   \[ Módulo 1: Setup \] ─────────► Download de recursos NLTK  
             │  
             ▼  
\[ Módulo 2: Pré-processamento \] ─► Sentenciação, Tokenização e Limpeza  
             │  
             ▼  
\[ Módulo 3: Normalização \] ─────► Remoção de Stopwords e Stemming (RSLP)  
             │  
             ▼  
\[ Módulo 4: Análise Lexical \] ──► FreqDist e Métodos da Classe Text  
             │  
             ▼  
 \[ Módulo 5: PoS Tagging \] ─────► DefaultTagger e UnigramTagger (Mac-Morpho)  
             │  
             ▼  
  \[ Módulo 6: Chunking \] ───────► Sintagmas Nominais via RegexpParser

## **4\. Estrutura Modular e Roteiro de Implementação**

### **Módulo 1: Inicialização e Carga de Recursos**

* **Função:** configurar\_ambiente()  
* **Responsabilidade:** Baixar os pacotes necessários sem interromper a execução caso já estejam instalados.  
* **Saída esperada:** Confirmação de recursos prontos no terminal.

### **Módulo 2: Segmentação e Tokenização**

* **Função:** demonstrar\_tokenizacao(texto: str)  
* **Conceitos abordados:**  
  1. *Sentenciação:* nltk.sent\_tokenize(texto, language='portuguese')  
  2. *Tokenização de palavras:* nltk.word\_tokenize(texto, language='portuguese')  
  3. *Tokenização por Expressão Regular:* nltk.RegexpTokenizer(r'\\w+') para eliminar pontuações diretamente.  
* **Observação Didática:** Comparar a saída de sent\_tokenize versus word\_tokenize, notando o tratamento de pontuação e contrações.

### **Módulo 3: Filtragem e Normalização Morfológica**

* **Função:** demonstrar\_normalizacao(tokens: list)  
* **Conceitos abordados:**  
  1. *Filtragem de Stopwords:* Obtenção da lista via stopwords.words('portuguese') e remoção dos termos não informativos.  
  2. *Stemming (Radicalização):* Instanciação do nltk.stem.RSLPStemmer() para reduzir palavras ao radical.  
* **Observação Didática:** Comparar a palavra original, a palavra sem *stopwords* e o radical gerado (ex.: correndo, correram $\\rightarrow$ corr).

### **Módulo 4: Exploração Estatística e Lexical**

* **Função:** analisar\_estatisticas\_lexicais(tokens: list, corpus\_machado: bool)  
* **Conceitos abordados:**  
  1. nltk.FreqDist(tokens): Cálculo do vocabulário, palavras mais frequentes (most\_common()) e palavras raras (*hapax legomena*).  
  2. nltk.Text(tokens): Demonstração dos métodos:  
     * .concordance("palavra"): Exibe ocorrências em contexto (*KWIC \- Key Word in Context*).  
     * .similar("palavra"): Palavras que aparecem em contextos semelhantes.  
     * .collocations(): Bigramas frequentes que ocorrem juntos.  
* **Observação Didática:** Demonstrar como ferramentas simples do NLTK revelam padrões estilísticos e semânticos em um texto.

### **Módulo 5: Etiquetagem Morfossintática (PoS Tagging)**

* **Função:** treinar\_e\_testar\_taggers()  
* **Conceitos abordados:**  
  1. Carregamento das sentenças anotadas do corpus mac\_morpho.tagged\_sents().  
  2. Divisão em conjunto de treino (80%) e conjunto de teste (20%).  
  3. Criação de um *Baseline*: DefaultTagger('N') (etiqueta tudo como substantivo).  
  4. Criação de um *UnigramTagger*: UnigramTagger(treino, backoff=default\_tagger).  
  5. Avaliação da acurácia com .evaluate(teste).  
* **Observação Didática:** Observar o ganho de precisão ao usar o *UnigramTagger* combinado com o mecanismo de *backoff*.

### **Módulo 6: Análise Sintática Rasa (*Chunking*)**

* **Função:** demonstrar\_chunking(sentenca\_etiquetada: list)  
* **Conceitos abordados:**  
  1. Definição de regras de sintagmas nominais usando regex (ex.: \<ART\>?\<ADJ\>\*\<N\>+).  
  2. Criação do analisador com nltk.RegexpParser(gramatica).  
  3. Geração e impressão da árvore sintática resultante.  
* **Observação Didática:** Identificar como o agrupamento de tokens anotados forma unidades sintáticas maiores (*chunks*).

## **5\. Critérios de Validação e Roteiro de Testes**

| Etapa | Entrada de Teste | Critério de Sucesso |
| :---- | :---- | :---- |
| **Tokenização** | Parágrafo com pontuação e números | Separação correta de sentenças e lista limpa de tokens. |
| **Stemming** | Lista de verbos flexionados | Redução correta ao radical segundo as regras do RSLP. |
| **FreqDist** | Texto de teste (\~200 palavras) | Gráfico gerado sem erros e lista de termos mais frequentes correta. |
| **PoS Tagging** | Sentença: *"O menino leu o livro novo."* | Acurácia do *UnigramTagger* calculada sobre o teste $\\ge 75\\%$. |
| **Chunking** | Sentença etiquetada | Identificação clara dos sintagmas nominais (ex.: (NP O/ART menino/N)). |

## **6\. Próximos Passos para a Codificação**

> 1. Criar um arquivo principal estruturado (ex.: pln\_didatico\_nltk.py ou um Jupyter Notebook pln\_didatico\_nltk.ipynb).  
> 2. Implementar cada módulo em funções isoladas com mensagens explicativas (print didáticos) indicando o que está sendo processado.  
> 3. Disponibilizar um texto de exemplo padrão em português para que o usuário execute o código do início ao fim sem dependências externas.