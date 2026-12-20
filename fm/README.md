# Benchmark TabICLv2 — condutividade hidráulica saturada (Ksat)

Projeto de experimento local. **Não usa a API da OpenAI, créditos, tokens de IA ou serviços de inferência remota.**
O primeiro uso baixa o checkpoint público do TabICLv2 (cerca de 114 MB), depois a inferência ocorre localmente. Este pacote não contém os pesos do modelo.

## 1. Instalação (Python 3.12 recomendado; Linux)

Descompacte o ZIP, entre na pasta e crie um ambiente isolado:

```bash
cd benchmark_tabicl_menezes
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Versões de TabICL, PyTorch e scikit-learn compatíveis com a execução anterior: 2.2.1, 2.8.0+cpu e 1.10.0. Em Windows, use `.venv\Scripts\activate`. Se tiver GPU e uma instalação PyTorch CUDA compatível, pode usar `--device cuda`; CPU é o padrão. O modelo é baixado uma única vez para o cache Hugging Face. Não precisa de token HF para os pesos públicos. Em ambientes com proxy SOCKS, instale `socksio` se solicitado pelo erro. Consulte https://github.com/soda-inria/tabicl se houver incompatibilidade de versão.

## 2. Verificar plano sem executar o modelo

```bash
python benchmark_tabicl.py --dry-run
```

Deve informar 20 sementes (0 a 19), 13 cenários e 260 experimentos. Cada divisão usa 73 amostras no treino e 32 no teste (70/30). A semente 0 reproduz a *provável* partição de Menezes, inferida em auditoria anterior, não confirmada pelos autores. As 19 outras sementes foram definidas previamente para este benchmark, e não escolhidas por desempenho. A semente **interna do modelo permanece 42** em todas as execuções, para variar somente a divisão.

## 3. Rodar o artigo (TabICLv2, 260 experimentos)

```bash
python benchmark_tabicl.py --device cpu --threads 4 --output results_tabicl
```

A configuração padrão é 8 membros do ensemble, 20 holdouts, 13 cenários. Use `--threads 2` ou 4 conforme o equipamento. Não há tuning com informações do teste. As 260 predições em conjuntos de 32 pontos geram 8.320 linhas; os mesmos IDs de teste são reutilizados para todos os cenários de uma semente. Não execute simultaneamente dois processos para o mesmo diretório. O tempo varia conforme hardware, tamanho de ensemble e cache.

Para continuar uma execução interrompida, repita **exatamente o mesmo comando**. Cada tarefa bem-sucedida é gravada atomicamente em `runs/` e pulada na retomada; falhas vão para `errors/`. A configuração e as versões ficam em manifest.json. Se mudar a configuração, use um novo diretório de saída. O tempo do primeiro fit pode incluir download inicial.

Teste rápido separado do estudo:

```bash
python benchmark_tabicl.py --seeds 0 --scenarios M1,M9,M13 --output teste_rapido
```

Para operar desconectado depois de baixar o modelo, repita o comando com `--offline` (ou informe `--checkpoint /caminho/tabicl-regressor-v2-20260212.ckpt`). Sem pesos/cache local, o modo offline falha em vez de baixar. O checkpoint oficial é https://huggingface.co/jingang/TabICL/blob/main/tabicl-regressor-v2-20260212.ckpt.

## 4. Controles convencionais opcionais — necessários para alegar superioridade

O artigo pode ter o TabICL como eixo central, comparando números publicados de Menezes (descrição) e controles nas mesmas divisões (comparação pareada). Para rodar controles no mesmo protocolo:

```bash
python benchmark_tabicl.py --baselines --baseline-mode tuned --baseline-jobs 2 --threads 4 --output results_comparativo
```

Esse comando roda TabICL mais LR, RF, DT, SVR, ANN e Dummy (1.820 tarefas externas). RF, DT, SVR e ANN têm pequenas grades de ajuste de hiperparâmetros, realizadas por CV interna de 5 folds **apenas no treinamento**; LR/Dummy não exigem ajuste de hiperparâmetros. A ANN é MLP com padronização de X e y dentro do estimador. Trata-se de implementações independentes, não cópias exatas de Menezes (código/hiperparâmetros originais desconhecidos). `--baseline-mode fixed` evita tuning para um piloto rápido. ANN-PCA foi mantida somente na tabela publicada; não é reimplementada neste pacote.

Se desejar uma comparação mais curta, escolha modelos:

```bash
python benchmark_tabicl.py --models TabICL,LR,RF,SVR --baseline-mode tuned --output results_4modelos
```

Para rodar somente os 12 cenários do artigo, use `--scenarios M1,M2,M3,M4,M5,M6,M7,M8,M9,M10,M11,M12`.

## 5. Resultados

- `manifest.json`: configuração, versões, SHA-256 dos dados e do script.
- `splits.csv`: IDs de treino/teste por divisão.
- `runs/*.json`: resultados individuais, IDs, parâmetros escolhidos pelos controles, predições.
- `metrics_by_run.csv`: R² preditivo convencional (1−SSE/SST), RMSE, MAE, viés, número de predições negativas, tempos.
- `predictions.csv`: cada previsão com ID Obs, valor observado, predito e resíduo (predito−observado).
- `summary_holdout.csv`: média, desvio-padrão, mediana, mínimo, máximo, P05 e P95 por modelo e cenário. Quantis descrevem as divisões repetidas, **não são ICs independentes**.
- `comparison_menezes.csv`: melhor R² publicado por cenário, RMSE/MAE do mesmo modelo publicado, comparação descritiva com seed 0, e média/desvio dos holdouts. M13 não tem referência equivalente. A seleção do melhor R² publicado não é uma comparação inferencial; a partição é apenas inferida.
- `paired_comparisons.csv` e `paired_summary.csv`: diferenças pareadas nas mesmas sementes e cenários caso os controles tenham sido executados. Delta positivo significa vantagem do TabICL; fração de vitórias conta diferenças estritamente positivas.
- `spatial_oof_summary.csv`: métricas agrupadas nas 105 predições externas (somente se todos os cinco blocos estiverem completos).
- `errors/`: diagnóstico de falhas. Veja o número de execuções concluídas; não misture resultados incompletos sem informá-lo.

Para regenerar agregados sem treinar:
```bash
python benchmark_tabicl.py --summary-only --output results_tabicl
```

Para gerar boxplots em PNG e PDF:
```bash
python plot_results.py --output results_tabicl
```
Os losangos mostram o modelo de maior R² publicado por Menezes em cada conjunto; são referências descritivas de uma divisão, não distribuições das 20 repetições.

## 6. Validação espacial complementar (opcional)

O script aceita um CSV contendo `Obs,block` com **cinco blocos espaciais confirmados**. Foram fornecidos dois exemplos com os grupos inferidos anteriormente, marcados PROVISORIO, para avaliação exploratória. As coordenadas da base original apresentam formatação problemática; confirmar CRS, casas decimais e geometria dos grupos com os autores antes de tratá-los como definitivos.

```bash
python benchmark_tabicl.py --protocol spatial --spatial-groups groups_east_PROVISORIO.csv --output results_spatial_east
python benchmark_tabicl.py --protocol spatial --spatial-groups groups_north_PROVISORIO.csv --output results_spatial_north
```

Cada execução espacial é independente, cinco blocos x 13 cenários = 65 experimentos. Com `--baselines`, ajuste interno de RF/DT/SVR/ANN usa GroupKFold nos blocos do treino. O TabICL não necessita ajuste interno. O protocolo mede generalização dentro da bacia, não transferência entre bacias.

## 7. Fontes, atribuição e limitações

- **Dados:** Soares, Mauricio Fornalski; Vasconcelos dos Santos, Rodrigo César; Siqueira, Tirzah Moreira; Timm, Luís Carlos; Martins de Menezes Filho, Frederico Carlos (2025), “Propriedades Solo Sanga Ellert”, Mendeley Data V2, DOI **10.17632/hzjsp2yncy.2** (https://data.mendeley.com/datasets/hzjsp2yncy/2), CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). original_ellert.csv é cópia inalterada da fonte. O CO é renomeado OC em memória. SHA-256: 9a427a62f1f18798a818f4b2e302e7615fa522b6c9d2dec539fd94f7f0163fe0. Não use o CSV corrompido do GitHub. A amostra Obs 77 tem φe negativa no original e é preservada; investigar com os autores.
- **Referência:** Menezes Filho et al. (2026), Environmental Earth Sciences 85:106, DOI **10.1007/s12665-026-12835-2**, Tabela 2, página 11. Os 69 valores de modelos/cenários e três métricas foram transcritos para menezes_table2.csv como publicados, inclusive inconsistências reportadas na auditoria (por exemplo M7 ANN-PCA; não são correções).
- **Modelo:** Qu et al. (2026), TabICLv2, arXiv:2602.11139; https://github.com/soda-inria/tabicl e https://tabicl.readthedocs.io/en/latest/. Licença do modelo BSD-3-Clause; pesos públicos. Documentação informa pré-treinamento em tamanhos de treino predominantemente entre 300 e 60 mil e 2 a 100 colunas. M1–M3 e toda a base Ellert estão fora desse intervalo típico; medir desempenho, não presumir superioridade.
- As 20 divisões se sobrepõem e não constituem 20 amostras independentes: não usar teste t comum ou IC 95% ingênuo. Comparações pareadas descritivas; se fizer inferência, pré-especifique métrica principal e comparadores, considere dependência e multiplicidade. Não selecionar retrospectivamente a melhor semente e apresentá-la como desempenho geral. Escolha de cenário/pipeline após avaliar o teste deve ser confirmada externamente.
- Previsões negativas não são truncadas: são contabilizadas. Restrições físicas e transformação do alvo podem constituir experimentos secundários definidos a priori.
- Este novo benchmark foi validado em modo dry-run e smoke tests dos baselines/retomada/exports. O treinamento integral do TabICL foi **deixado para execução local, conforme solicitado**. A versão e assinatura do TabICL foram verificadas e o mesmo checkpoint já foi executado na auditoria anterior.
