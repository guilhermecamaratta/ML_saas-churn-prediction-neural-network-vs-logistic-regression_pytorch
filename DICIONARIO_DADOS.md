# Dicionário dos CSVs

Todos os dados são sintéticos, UTF-8, separados por vírgula, com cabeçalho. Datas seguem `AAAA-MM-DD`; decimais usam ponto. Valores monetários representam reais no cenário fictício. O identificador `C000001` representa uma conta empresarial e não uma pessoa.

As previsões comparam **Regressão Logística** com **Rede Neural Artificial (GRU)**. GRU significa **Gated Recurrent Unit**, ou Unidade Recorrente com Portas, uma arquitetura de rede neural artificial recorrente.

## clientes.csv

| Coluna | Tipo | Significado |
|---|---|---|
| cliente_id | texto | Identificador único; serve para junção e não entra no modelo |
| plano | categoria | essencial, profissional ou empresarial |
| segmento | categoria | agencia, consultoria, tecnologia ou servicos |
| licencas | inteiro | Licenças contratadas; fixas nesta primeira versão |
| mensalidade | decimal | Valor mensal; fixo nesta primeira versão |
| data_cadastro | data | Data de início da conta, anterior ao início do histórico observado |

## uso_diario.csv

Uma linha por conta/dia até seu encerramento, inclusive. Há dias sem atividade, importantes para medir ausência. O histórico inteiro existe no arquivo, mas cada previsão usa somente as linhas anteriores ou iguais à sua referência.

| Coluna | Tipo | Significado |
|---|---|---|
| cliente_id | texto | Conta correspondente |
| data | data | Dia observado |
| usuarios_ativos | inteiro | Usuários que usaram a plataforma naquele dia |
| sessoes | inteiro | Sessões no dia |
| acoes_principais | inteiro | Ações que entregam valor no produto fictício |
| minutos_uso | inteiro | Tempo total de uso da conta |
| recursos_usados | inteiro | Funcionalidades distintas usadas no dia |
| integracoes_ativas | inteiro | Integrações disponíveis para a conta |
| chamados_abertos | inteiro | Novos chamados no dia |
| chamados_resolvidos | inteiro | Chamados resolvidos no dia, incluindo pendências anteriores |
| falhas_pagamento | inteiro 0/1 | Falha observada na tentativa de renovação daquele dia |
| dias_desde_ultimo_uso | inteiro | Diferença em dias entre a data da linha e a última atividade observada; zera com uso |
| nunca_usou | inteiro 0/1 | 1 se nenhum uso foi observado desde o início simulado; nesse caso o contador usa dias desde cadastro como proxy |

## assinaturas.csv

| Coluna | Tipo | Significado |
|---|---|---|
| cliente_id | texto | Conta correspondente |
| data | data | Data efetiva do evento |
| evento | categoria | inicio ou encerramento_sem_renovacao |

É uma tabela retrospectiva de eventos para construir o alvo. O encerramento não é uma feature. A simulação considera planos mensais, uma tentativa de renovação por ciclo e nenhum retorno após churn nesta primeira versão.

## amostras.csv

Uma conta pode aparecer em várias referências. A unidade de previsão é conta + data, não uma linha diária independente.

| Coluna | Significado |
|---|---|
| cliente_id | Conta ativa na referência |
| data_referencia | Último dia disponível para as features |
| data_fim_rotulo | Referência + 30 dias, inclusive |
| divisao | treino, validacao ou teste |
| churn_30d | 1 se a assinatura encerra após a referência e até o fim do horizonte; 0 caso contrário |
| dias_desde_ultimo_uso | Contador conhecido na referência |
| nunca_usou | Indicador que distingue ausência de uso de recência real |

## Os 58 indicadores

- 11 valores do último dia.
- 27 médias: nove contagens comportamentais em janelas de 7, 30 e 90 dias.
- 9 tendências: média dos últimos sete dias menos a média dos sete anteriores.
- 1 fração de dias com uso nos últimos 30 dias.
- 3 indicadores de plano e 4 de segmento (one-hot).
- Licenças, mensalidade e tempo como cliente (3).

Contagens, licenças, valores monetários e tempo passam por `log1p`; a fração ativa e one-hot não. As médias/tendências são calculadas na escala log-transformada. O z-score final usa somente estatísticas do treino. Nomes e ordem são preservados no checkpoint.

A GRU recebe ainda as 11 variáveis diárias em ordem cronológica. O cadastro é fixo nesta versão: upgrades, downgrades, notas de NPS, texto de chamados e duração individual de atendimento não são simulados. Podem entrar em uma evolução com eventos próprios e disponibilidade temporal explícita.

## previsoes_atuais.csv

Contém as contas ativas na última data da base, a data de referência, a data do último uso, dias sem uso, indicador de nunca uso, dias ativos em 30 dias, mensalidade, riscos dos dois modelos, modelo escolhido, risco final, indicador acima do limiar de validação e sinais descritivos. Datas/recência de atividade inexistente ficam vazias quando `nunca_usou=1`.

`risco_regressao_logistica` pertence à **Regressão Logística**; `risco_rede_neural_gru` pertence à **Rede Neural Artificial (GRU — Gated Recurrent Unit)**. `modelo_escolhido` apresenta o nome completo. `identificador_modelo_escolhido` guarda o identificador curto usado pelo código.

Os riscos são probabilidades calibradas no cenário sintético. `sinais_observados` descreve fatos do histórico e não representa atribuição causal ou explicação matemática da previsão.
