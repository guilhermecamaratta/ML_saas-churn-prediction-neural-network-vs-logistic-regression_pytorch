# Previsão de churn de um SaaS com PyTorch

O projeto simula 120 mil contas empresariais. Cada conta pode ter muitos usuários; os dois números não são intercambiáveis. A pergunta é se uma conta ativa vai encerrar a assinatura sem renovação nos próximos 30 dias.

Os modelos apresentados são **Regressão Logística** e **Rede Neural Artificial (GRU)**. GRU significa **Gated Recurrent Unit**, ou **Unidade Recorrente com Portas**: uma arquitetura de rede neural artificial recorrente que analisa sequências e mantém um estado de memória. A sigla não é o nome de uma regressão.

Para aprender o código e interpretar os resultados, comece por **[ENTENDA_O_PROJETO.md](ENTENDA_O_PROJETO.md)**. Ele explica tensores, janelas, regressão logística, GRU, backpropagation, treino e métricas com exemplos.

## Veja a Rede Neural Artificial funcionando

![Animação da Rede Neural Artificial GRU](assets/rede-neural-gru.gif)

Acompanhe a previsão da **Rede Neural Artificial (GRU — Gated Recurrent Unit, ou Unidade Recorrente com Portas)** da esquerda para a direita. Cada círculo nas duas colunas GRU representa uma unidade de memória selecionada. O brilho mostra a intensidade do estado calculado para aquele dia. As setas curvas indicam que cada camada leva a própria memória para o dia seguinte.

No dia 90, a camada densa recebe os 128 valores da memória final e 58 indicadores da conta. O neurônio de saída produz um escore que, após a calibração, vira uma probabilidade de cancelamento em 30 dias. As conexões e os pulsos ilustram o caminho dos dados. A **Regressão Logística** é o modelo de referência usado na comparação.

O GIF está em `assets/rede-neural-gru.gif`; `6_animar_rede.py` permite gerar novamente. A animação mostra o forward, não o ajuste dos pesos por backpropagation.

## Rede Neural Artificial (GRU) em comparação com a Regressão Logística

![Retas de detecção com cancelamentos reais no eixo X e cancelamentos sinalizados no eixo Y. A inclinação da Rede Neural Artificial (GRU) é 0,4475 e a da Regressão Logística é 0,3261.](assets/comparacao-modelos.png)

A inclinação é o **recall**, a fração dos cancelamentos reais que gerou alerta. Com os limiares escolhidos na validação, a **Rede Neural Artificial (GRU)** sinalizou **2.918 dos 6.520** cancelamentos do teste. A **Regressão Logística** sinalizou **2.126**. Os pontos mostram essas contagens observadas. As retas estimam quantos cancelamentos seriam sinalizados em outros volumes se o recall permanecesse igual. As equações descrevem a detecção no conjunto de contas. Cada modelo calcula separadamente o risco de cada cliente. [Métricas do teste](exemplos/metricas.json)

## Por onde começar

Abra esta pasta no VS Code e selecione `.venv\Scripts\python.exe` como interpretador. As configurações locais também orientam o botão Run e o Code Runner a usar esse ambiente. A versão global do Python permanece como estava.

Leia os arquivos numerados na ordem. O `configuracao.py` reúne os parâmetros; `modelos.py` contém as duas definições. O caminho mais curto para executar tudo é:

```powershell
.\.venv\Scripts\python.exe executar.py
```

O script reutiliza os CSVs e o cache correspondentes à mesma base. Uma nova execução treina novamente os modelos e atualiza os resultados. Para preservar um experimento anterior, copie a pasta `resultados` antes de executar outro treino.

## O que observar em cada etapa

1. **Geração:** as contas têm diferentes planos, segmentos, tamanhos e ritmos de uso. Fins de semana e uso semanal fazem parte da simulação. As operações matemáticas usam tensores e distribuições do PyTorch; Python cuida de argumentos, datas e leitura/escrita dos arquivos.
2. **Preparo:** o script lê os CSVs de verdade. Uma janela contém os 90 dias até a referência. O evento de cancelamento só entra na construção da resposta esperada. Há intervalos entre os períodos para o rótulo de 30 dias não atravessar a divisão.
3. **Treino:** regressão logística e GRU são candidatos independentes. A regressão recebe 58 indicadores; a GRU recebe os mesmos indicadores e o histórico diário ordenado. O PyTorch calcula os gradientes. A melhor época e o modelo final são escolhidos pela validação, sem escolher pelo teste.
4. **Previsão:** contas ativas na última data da base recebem um risco. Essa data pertence ao cenário sintético, não ao calendário atual do computador. A saída ainda não tem rótulo futuro conhecido.
5. **Benchmark:** usa janelas da base e mede treino em CPU/GPU. Exclui a geração e a leitura dos CSVs. A mesma arquitetura e o mesmo tamanho de lote são usados nos dois dispositivos.

## Como interpretar os resultados

Abra `resultados/dashboard.html` no navegador. `previsoes_atuais.csv` tem todas as contas ativas; o painel inclui as 300 maiores previsões e permite filtrar risco e identificador.

- **AP / PR:** maior é melhor; compare com a taxa de churn do período. Um modelo com a mesma probabilidade para todos tem AP igual à proporção de positivos.
- **Brier:** menor é melhor. Ajuda a avaliar o erro das probabilidades.
- **Recall:** proporção dos cancelamentos que o modelo identifica no limiar escolhido.
- **Precisão top 100:** quantas das 100 contas priorizadas em cada data realmente cancelam nos próximos 30 dias.
- **Lift top 100:** relação entre essa precisão e a taxa de churn do período.

A GRU pode perder para a regressão logística. O projeto registra o resultado observado. A rede também tem uma camada não linear na saída, então uma melhora não isola o efeito da memória temporal.

## Último uso e demais variáveis

O último uso é só um dos sinais. Há sessões, ações, minutos, usuários ativos, adoção, integrações, suporte, cobrança e dados da assinatura. Nas contas sem qualquer uso observado desde o início da simulação, `nunca_usou=1`; nesse caso o contador diário é uma proxy de dias desde o cadastro, não a data de uma atividade que não existiu. A previsão final deixa o último uso em branco para essas contas.

Os CSVs de entrada preservam as contagens inteiras. A transformação `log1p` reduz a diferença de escala entre empresas grandes e pequenas. As médias dos indicadores são calculadas nessa escala transformada. Nenhuma variável oculta do simulador, data futura de cancelamento ou identificador vira entrada do modelo.

## Uso da NVIDIA

O ambiente `.venv` usa PyTorch com CUDA 13.2. O driver precisa ser compatível. Não é necessário instalar manualmente um CUDA Toolkit para usar os binários deste projeto.

No teste deste Windows com Python 3.15, a GRU via cuDNN causou uma falha nativa ao encerrar o processo. O projeto usa automaticamente o caminho nativo do `nn.GRU` nessa combinação. O treino continua na NVIDIA com CUDA; não é um cálculo manual da rede em Python. O benchmark mede esse caminho efetivamente utilizado.

No Gerenciador de Tarefas, escolha o gráfico de computação/CUDA disponível para a NVIDIA. O projeto também grava `gpu_gru.csv`, com utilização, memória, temperatura e potência lidas pelo driver. Um pico alto não garante uso constante nem desempenho teórico máximo. A carga depende do lote, arquitetura, leitura dos dados e limites do notebook.

Para testar outro tamanho de lote:

```powershell
.\.venv\Scripts\python.exe 3_treinar_modelos.py --lote 1024
```

Se faltar VRAM, reduza o lote. Para manter a base na RAM e enviar somente os lotes, acrescente `--dados-na-cpu`. Essas mudanças atualizam resultados/modelos ao treinar novamente.

## Publicação

O README principal está em inglês; os comentários do código permanecem em português para acompanhar seu estudo. Os dados grandes, pesos e ambiente não entram no Git. O repositório inclui scripts reprodutíveis, um dicionário, uma amostra pequena dos CSVs, testes e um resumo do experimento. Não há publicação automática.
