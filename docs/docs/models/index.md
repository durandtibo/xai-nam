# Model catalog

:book: One page per model of the `xainam.models` package: the paper, the idea and the equation that
produces a prediction. The [user guide](../uguide/models.md) lists the arguments of the models.

All the models are additive. A prediction is an intercept plus one contribution per *term*, where a
term is a feature or a set of features:

```text
prediction = bias + f_1(x_1) + f_2(x_2) + ... + f_n(x_n)
```

The models differ in which terms they have, how each function `f` is built and how it is trained.

| Model                              | Terms                              | A function is made of                  |
| ---------------------------------- | ---------------------------------- | -------------------------------------- |
| [NAM](nam.md)                      | features, optional pairs           | one neural network per term            |
| [MultitaskNAM](multitask_nam.md)   | features                           | subnetworks shared by the tasks        |
| [Ensemble](ensemble.md)            | those of its members               | the average of several models          |
| [BayesNAM](bayes_nam.md)           | features                           | a network with random weights          |
| [EviNAM](evinam.md)                | features, optional pairs           | a network, for distribution parameters |
| [GrandSlamin](grand_slamin.md)     | features and pairs, with gates     | one neural network per term            |
| [NBM](nbm.md)                      | features, optional pairs           | a shared basis of neural networks      |
| [SPAM](spam.md)                    | features and all pairs             | a low-rank polynomial                  |
| [SplineNAM](spline_nam.md)         | features                           | a cubic regression spline              |
| [GPNAM](gp_nam.md)                 | features                           | random Fourier features                |
| [DNAMite](dnamite.md)              | features                           | smoothed embeddings of bins            |
| [NATT](natt.md)                    | numerical features and one group   | neural networks and a transformer      |
| [HONAM](honam.md)                  | all sets of features up to a size  | products of feature representations    |
| [TimeNAM](time_nam.md)             | pairs (feature, time)              | one neural network per term            |
| [ANOVATPNN](anova_tpnn.md)         | features and pairs                 | tensor products of zero-mean bases     |
| [NODEGAM](node_gam.md)             | features                           | oblivious decision trees               |

## Comparing the papers

The papers are listed by date. *Interactions* and *Shape functions* describe what each paper
proposes, which can be more than what `xainam` implements: see the *Differences from the paper*
section of each model page. [MultitaskNAM](multitask_nam.md) and [Ensemble](ensemble.md) come from
the NAM paper.

| Paper                                                                                                                            | Published    | Shape functions                            | Interactions                 | Main strength                            | Main limitation                                   |
| -------------------------------------------------------------------------------------------------------------------------------- | ------------ | ------------------------------------------ | ---------------------------- | ---------------------------------------- | ------------------------------------------------- |
| [NAM](https://arxiv.org/pdf/2004.13912)                                                                                          | NeurIPS 2021 | one network per feature, ReLU or ExU       | none                         | simple and readable                      | many parameters, slow with many features          |
| [NODE-GAM](https://arxiv.org/pdf/2106.01613)                                                                                     | ICLR 2022    | oblivious decision trees                   | pairs (NODE-GA2M)            | sharp jumps, large datasets              | functions are only separated once annealing ends  |
| [NBM](https://arxiv.org/pdf/2205.14120)                                                                                          | NeurIPS 2022 | shared basis of networks                   | pairs (NB2M)                 | far fewer parameters than a NAM          | features share the same basis                     |
| [SPAM](https://arxiv.org/pdf/2205.14108)                                                                                         | NeurIPS 2022 | low-rank polynomial                        | any order                    | scales to many features                  | polynomial shapes, needs bounded inputs           |
| [HONAM](https://arxiv.org/pdf/2209.15409)                                                                                        | arXiv 2022   | products of network representations        | any order                    | parameters grow linearly with the order  | number of terms grows quickly                     |
| [TimeNAM](https://arxiv.org/pdf/2211.07814)                                                                                      | arXiv 2022   | one network of (feature, time) per feature | pairs (TimeNA2M)             | no proportional hazards assumption       | surfaces are harder to read than curves           |
| [SplineNAM](https://arxiv.org/pdf/2302.09275)                                                                                    | arXiv 2023   | cubic splines with learned knots           | one spatial pair             | very few parameters, explicit smoothness | number of knots limits the detail                 |
| [GRAND-SLAMIN](https://proceedings.neurips.cc/paper_files/paper/2023/file/c057cb81b8d3c67093427bf1c16a4e9f-Paper-Conference.pdf) | NeurIPS 2023 | soft decision trees                        | pairs, with hierarchy        | selects terms during training            | gates and penalties to tune                       |
| [GP-NAM](https://arxiv.org/pdf/2402.12518)                                                                                       | AAAI 2024    | random Fourier features                    | pairs (GP-NA2M)              | convex training, few parameters          | one kernel width sets the smoothness of a feature |
| [NATT](https://openreview.net/forum?id=TdJ7lpzAkD)                                                                               | TMLR 2024    | networks, and a transformer for categories | between categorical features | handles categorical features             | the categorical features share one term           |
| [DNAMite](https://arxiv.org/pdf/2411.05923)                                                                                      | ML4H 2024    | smoothed embeddings of bins                | pairs                        | jagged shapes, missing values, survival  | needs binning and a smoothing strength            |
| [BayesNAM](https://arxiv.org/pdf/2411.06367)                                                                                     | arXiv 2024   | networks with random weights               | none                         | uncertainty of the explanations          | several draws to evaluate                         |
| [ANOVA-TPNN](https://arxiv.org/pdf/2502.15215)                                                                                   | ICML 2025    | tensor products of zero-mean bases         | any order                    | unique split between the terms           | number of terms grows quickly                     |
| [EviNAM](https://arxiv.org/pdf/2601.08556)                                                                                       | arXiv 2026   | one network per feature and parameter      | not the focus                | uncertainty in one forward pass          | assumes a form of the distribution                |

Which model to start with:

- A first interpretable baseline: [NAM](nam.md).
- Many features: [NBM](nbm.md), or [SPAM](spam.md) when the interactions matter.
- Interactions: [NAM](nam.md) with `pairs`, [GrandSlamin](grand_slamin.md) to select them,
  [ANOVATPNN](anova_tpnn.md) to separate them from the main effects.
- Jagged functions: [NODEGAM](node_gam.md), [DNAMite](dnamite.md) or a NAM with ExU layers.
- Uncertainty: [BayesNAM](bayes_nam.md) or [EviNAM](evinam.md).

## Reading the equations

- `x_j` is the value of the feature `j`, and `n` the number of features.
- `bias` is a learned intercept, one value per output.
- `prediction` is on the scale of the link function. For a regression it is the predicted value.
  For a binary classification it is a logit, and the probability is `sigmoid(prediction)`.
- With several outputs, the equation applies to each output, with its own `bias`.

In the code, a model returns the `prediction` and the `contributions`, the values of the functions
`f`, of shape `(batch_size, num_terms, num_outputs)`.

Every model is an [`AdditiveModel`][xainam.models.AdditiveModel], so two equations have an extra
detail. A term that was switched off contributes a constant instead of `f`. With
`missing_values=True`, a term whose feature is missing (NaN) contributes a learned value, except in
[DNAMite](dnamite.md), which handles missing values itself.
