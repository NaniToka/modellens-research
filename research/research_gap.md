# 7. Research Gap Analysis

Recent literature has separately explored explainability (Lundberg & Lee, 2017), prediction calibration (Guo et al., 2017), and explanation stability under adversarial attacks (Ghorbani et al., 2019; Alvarez-Melis & Jaakkola, 2018). 

However, critical gaps remain unaddressed:
1. **Isolated Evaluation**: Prior studies measure calibration in isolation from explanation behavior, or analyze explanation stability without testing whether instability correlates with prediction error.
2. **The "Stable-Yet-Wrong" Confounder**: Few studies rigorously examine the failure mode where explanations remain completely stable while predictions fail catastrophically due to inverted spurious shortcuts.
3. **Marginal Information Assessment**: While practitioners assume explanation instability is a general indicator of unreliability, there is a lack of rigorous empirical benchmarks testing whether explanation features add predictive value over simple maximum softmax probability or predictive entropy baselines.

ModelLens explicitly isolates and quantifies this marginal information gain across multi-model and multi-explainer suites.
