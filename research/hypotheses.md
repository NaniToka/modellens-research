# 4. Formal Research Hypotheses

| Hypothesis | Proposition | Validation Metric | Target Falsification Condition |
|------------|-------------|-------------------|--------------------------------|
| **H1** | Probability calibration degrades significantly under distribution shift across all model architectures. | ECE, Brier Score, NLL on $D_{\text{IID}}$ vs $D_{\text{shift}}$ | $p > 0.05$ under Wilcoxon signed-rank test across test partitions. |
| **H2** | Local explanation stability is lower for deep neural networks than for tree ensembles under continuous Gaussian perturbations. | Spearman $\rho$, Cosine Similarity | Neural network attribution stability $\ge$ tree attribution stability. |
| **H3** | Distribution shifts induce measurable feature attribution drift even when aggregate test accuracy appears preserved. | Jensen-Shannon divergence, Top-$k$ overlap | Attribution drift $\approx 0$ across shift severities. |
| **H4** | Explanation instability metrics provide complementary predictive signals for error classification beyond confidence alone. | AUROC / AUPRC gain of $D6$ vs $D1$ detector | AUROC difference $\le 0$ with 95% bootstrap CI overlapping zero. |
| **H5** | Combining confidence, uncertainty, and explanation stability improves the risk-coverage trade-off in selective prediction. | Area under Selective Risk-Coverage Curve (AURC) | AURC($D7$) $\ge$ AURC($D1$) under matched coverage rates. |
| **H6** | Stable explanations do not guarantee predictive correctness under shortcut reversal; models can exhibit stable attribution to an inverted spurious feature while experiencing catastrophic prediction failure. | Silent failure rate, Spearman $\rho$, Spurious Attribution Ratio | Explanation stability drops to zero whenever the model errs under shortcut inversion. |
