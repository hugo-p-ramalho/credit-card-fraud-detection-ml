# Post para LinkedIn · Português

Desenvolvi um projeto de detecção de fraudes em cartões de crédito com Python, a partir de um desafio da Digital Innovation One. A base original contém 492 fraudes em 284.807 transações. Classificar tudo como legítimo produz 99,83% de acurácia e deixa passar todas as fraudes.

Comparei regressão logística, Random Forest e XGBoost com validação cruzada estratificada e precisão média (AP). Reservei o teste antes do ajuste, mantive o pré-processamento dentro do pipeline e escolhi o limiar em um conjunto separado de validação.

No teste reservado, o XGBoost identificou 75 de 95 fraudes e gerou 64 falsos alertas. Isso corresponde a 78,9% de recall, 54,0% de precisão e AP de 0,7901. O repositório inclui análise SHAP, notebook executado, Model Card, GitHub Actions e protótipo local em Streamlit.

https://github.com/hugo-p-ramalho/credit-card-fraud-detection-ml

#CienciaDeDados #MachineLearning #DeteccaoDeFraudes #ExplainableAI
