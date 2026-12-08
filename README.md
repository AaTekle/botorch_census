# Census Income - CatBoost with Bayesian Hyperparameter Optimization ([BoTorch](https://github.com/meta-pytorch/botorch))

This project predicts whether a person earns more than 50K a year and ranks people by that chance. A typical use is a bank choosing which customers to contact when their income is unknown. The model's settings are tuned with Bayesian optimization in 20 training runs.

* **Dataset**: [adult-census-income](https://huggingface.co/datasets/scikit-learn/adult-census-income) (Hugging Face): 32,561 people from the 1994 US Census, 14 features, target: income above 50K or not.
* **Model**: [CatBoost](https://catboost.ai) gradient-boosted decision trees.
* **Tuned hyperparameters**: [learning rate](https://en.wikipedia.org/wiki/Learning_rate), tree depth, [L2 leaf regularization](https://developers.google.com/machine-learning/crash-course/overfitting/regularization), random strength.
* **Search method**: Bayesian optimization (Gaussian process + Log Expected Improvement) with BoTorch.
* **Metric**: [ROC-AUC](https://developers.google.com/machine-learning/crash-course/classification/roc-and-auc).

| Best validation ROC-AUC | Test ROC-AUC | Evaluations |
|---|---|---|
| 0.928654 | 0.924493 | 20 (5 random + 15 Bayesian optimization) |

## Glossary

### Business terms

| Term | Meaning |
|---|---|
| High earner | A person with yearly income above 50K (1994 US dollars). Label 1. |
| Base rate | Share of high earners in the data: 24.1%. |
| Score | The model's predicted probability that a person is a high earner. |
| Cut-off | The score above which a person is treated as a high earner. |
| Precision | Of the people selected, the share who are high earners. |
| Recall | Of all high earners, the share selected. |
| Lift | Precision divided by the base rate. Lift 3 = three times as many high earners as a random pick. |
| Protected attribute | A trait such as race or sex that many laws bar from use in some decisions. |
| Survey weight | The number of people in the population that one survey row represents. |

### ML terminology

| Term | Meaning |
|---|---|
| Hyperparameter | A setting chosen before training, such as the learning rate. |
| ROC-AUC | Probability that a random positive row scores above a random negative row. 0.5 = random, 1.0 = perfect. |
| Training, validation, test set | Data to fit the model, to compare settings, and to report one final score. |
| Stratified split | A split that keeps the same share of positives in every part. |
| Gradient boosting | Builds trees one at a time; each new tree corrects the errors of the earlier ones. |
| Log-odds | $\log(p / (1 - p))$ for a probability $p$. |
| Oblivious tree | A tree that uses the same split for every node on a level. |
| Early stopping | Stop adding trees once the validation score stops improving. |
| Target leakage | A row's own label leaking into its features, inflating scores. |
| Bayesian optimization | A search that uses all past results to choose the next point to try. |
| Gaussian process (GP) | A model that predicts a value at any point and how uncertain that prediction is. |
| Kernel | A function that sets how similar the objective is at two points. |
| Prior | What the GP assumes about its own settings before seeing data. |
| Marginal likelihood | How well a GP with given settings explains the observed data. |
| MAP estimate | Settings that maximize marginal likelihood times prior. |
| Expected Improvement (EI) | The average amount by which a point is expected to beat the best score so far. |
| Exploration, exploitation | Trying uncertain points, and trying points predicted to score well. |
| L-BFGS-B | A gradient-based optimizer that respects lower and upper bounds. |
| Sobol points | Quasi-random points spread evenly over a box. |
| Standard error | The typical size of random error in a measured score. |

### Symbols

**Search problem**

| Symbol | Meaning | In code |
|---|---|---|
| $\eta$ (eta) | Learning rate | `learning_rate` |
| $d$ | Tree depth | `depth` |
| $\lambda$ (lambda) | L2 leaf regularization | `l2_leaf_reg` |
| $s$ | Random strength | `random_strength` |
| $\theta$ (theta) | All four hyperparameters $(\eta, d, \lambda, s)$ | `params` |
| $\mathbf{x}$ | Normalized hyperparameters: 4 numbers in [0, 1] | `candidate` |
| $x_1, \dots, x_4$ | Coordinates of $\mathbf{x}$ | `x[0]` to `x[3]` |
| $[0,1]^4$ | The search box | `bounds` |
| $\theta(\mathbf{x})$ | Hyperparameters decoded from $\mathbf{x}$ | `decode_parameters(x)` |
| $f(\mathbf{x})$ | Validation ROC-AUC of CatBoost trained with $\theta(\mathbf{x})$ | `objective(x)` |
| $\mathbf{x}^\star$, $\theta^\star$ | Best point found, and its hyperparameters | `best_params` |

**Data and ROC-AUC**

| Symbol | Meaning | In code |
|---|---|---|
| $\mathbf{r}$ | One data row (one person) | a row of `X` |
| $y_i$ | Label of row $i$: 1 if income is above 50K, else 0 | `y` |
| $\hat{p}_i$ | Score of row $i$ | `probabilities` |
| $n_+$, $n_-$ | Number of positive and negative rows | |
| $\mathbb{1}(\cdot)$ | 1 if the condition is true, else 0 | |

**CatBoost**

| Symbol | Meaning | In code |
|---|---|---|
| $T$ | Number of trees | at most `CATBOOST_ITERATIONS` |
| $\mathrm{tree}_t(\mathbf{r})$ | Output of tree $t$ for row $\mathbf{r}$ | |
| $F_T(\mathbf{r})$, $F_0$ | Log-odds score after $T$ trees, and the starting score | |
| $\mathcal{L}$ | Log loss | `loss_function="Logloss"` |
| $g_i$, $h_i$ | First and second derivative of the log loss for row $i$ | |
| $R_j$ | Rows in leaf $j$ | |
| $w_j$ | Output value of leaf $j$ | |
| $S$, $\tilde{S}$ | Split score, before and after adding noise | |
| $\xi$ (xi) | Noise added to a split score | |
| $\rho_t$ (rho) | Standard deviation of that noise at tree $t$ | |
| $c_i$, $\hat{c}_i$ | Category of row $i$, and its numeric encoding | |
| $P$, $a$ | Prior value and its weight in the encoding | |

**Bayesian optimization**

| Symbol | Meaning | In code |
|---|---|---|
| $n_0$, $N$ | Random starting runs (5) and BO iterations (15) | `INITIAL_SAMPLES`, `BO_ITERATIONS` |
| $n$ | Runs so far | `len(train_X)` |
| $\mathbf{x}_i$, $X$ | Point of run $i$, and all points tried | `train_X` |
| $v_i$, $\mathbf{v}$ | Validation AUC of run $i$, and all AUCs | `train_Y` |
| $\bar{v}$, $\mathrm{sd}(\mathbf{v})$ | Mean and standard deviation of the AUCs | |
| $\tilde{v}_i$, $\tilde{\mathbf{v}}$ | Standardized AUCs (mean 0, standard deviation 1) | |
| $v^\star$ | Best AUC so far | `best_auc` |
| $\mathcal{GP}(m, k)$ | Gaussian process with constant mean $m$ and kernel $k$ | `SingleTaskGP` |
| $k(\mathbf{x}, \mathbf{x}')$ | Kernel: similarity of $f$ at two points | |
| $\ell_j$ (ell) | Lengthscale of coordinate $j$ | |
| $\varepsilon_i$, $\sigma^2$ | GP noise and its variance | |
| $\psi$ (psi) | GP settings $(m, \ell_1, \dots, \ell_4, \sigma^2)$ | |
| $K$, $K_\psi$ | Kernel matrix $K_{ij} = k(\mathbf{x}_i, \mathbf{x}_j)$, and $K + \sigma^2 I$ | |
| $I$, $\mathbf{1}$ | Identity matrix, vector of ones | |
| $\mathbf{k}_n(\mathbf{x})$ | Kernel values between $\mathbf{x}$ and each point tried | |
| $\mu_n(\mathbf{x})$ (mu) | Predicted AUC at $\mathbf{x}$ | |
| $\sigma_n(\mathbf{x})$ (sigma) | Uncertainty at $\mathbf{x}$ (standard deviation) | |
| $\mathrm{EI}(\mathbf{x})$ | Expected Improvement at $\mathbf{x}$ | `LogExpectedImprovement` (log of EI) |
| $z$ | $(\mu_n(\mathbf{x}) - v^\star) / \sigma_n(\mathbf{x})$ | |
| $\Phi$, $\varphi$ (phi) | Standard normal CDF and density | |
| $\mathbf{x}_{\text{new}}$ | Next point to try | `candidate` |

**General notation**

| Symbol | Meaning |
|---|---|
| $\arg\max_{\mathbf{x}} f(\mathbf{x})$ | The $\mathbf{x}$ that gives the largest $f(\mathbf{x})$ |
| $\mathbb{E}[\cdot]$ | Expected value |
| $\sim$ | "Is distributed as" |
| $\mathcal{N}(\text{mean}, \text{variance})$ | Normal distribution |
| $i$, $j$ | Index numbers (row, leaf, coordinate or run) |
| $\sum$ | Sum |
| $\operatorname{round}(\cdot)$ | Round to the nearest whole number |
| $\log$, $\log_{10}$ | Natural and base-10 logarithm |
| $e$, $\pi$ | 2.718... and 3.14159... |
| $A^\top$, $A^{-1}$, $\lvert A \rvert$ | Transpose, inverse and determinant of a matrix $A$ |
| $O(n^3)$ | Cost that grows with the cube of $n$ |
---

## 1. Problem

**Business problem.** A bank can contact only some of its customers, and most have not reported their income. About 1 in 4 people is a high earner. The bank needs a model that ranks likely high earners first, with good settings found in few training runs.

**What is measured.** Each person is a high earner (1) or not (0). The model scores each person, and the bank contacts the top-scored people. Because the bank uses a ranking, the search maximizes ROC-AUC: it measures ranking quality, needs no cut-off, and is not distorted by the 24.1% base rate. Accuracy is not used, because predicting "not a high earner" for everyone is already 75.9% accurate.

```math
\mathbf{x}^\star = \arg\max_{\mathbf{x} \in [0,1]^4} f(\mathbf{x}), \qquad
f(\mathbf{x}) = \text{validation ROC-AUC of CatBoost trained with } \theta(\mathbf{x})
```

$f$ has no closed form or gradient, and each evaluation trains a full model, so the search is limited to 20 evaluations.

```math
\mathrm{AUC} = \frac{1}{n_+ n_-} \sum_{i:\, y_i = 1} \ \sum_{j:\, y_j = 0} \left[ \mathbb{1}(\hat{p}_i > \hat{p}_j) + \tfrac{1}{2}\,\mathbb{1}(\hat{p}_i = \hat{p}_j) \right]
```

AUC is the share of positive-negative pairs in which the positive row has the higher score. Ties count as half.

**Example.** Two high earners (A: 0.90, B: 0.40) and three others (C: 0.60, D: 0.30, E: 0.10) form 6 pairs. A beats all three; B beats D and E. AUC = 5/6 = 0.83. The tuned model's test AUC of 0.924 means a high earner outscores another person about 92 times in 100.

---

## 2. Data

Training, validation and test use separate rows, so the final score reflects performance on unseen data. Some fields need extra handling: missing job details, protected attributes and a census survey weight. The data is from 1994.

**Fields.** The target is `income`: `<=50K` → 0, `>50K` → 1 (7,841 of 32,561 rows, 24.1%).

| Group | Fields | Note |
|---|---|---|
| Work | `workclass`, `occupation`, `hours.per.week` | Missing values marked `?` |
| Education | `education`, `education.num` | Same information twice |
| Money | `capital.gain`, `capital.loss` | Mostly 0 |
| Household | `marital.status`, `relationship` | `relationship` reveals sex and marital status (Husband, Wife) |
| Personal | `age`, `sex`, `race`, `native.country` | Protected attributes |
| Survey design | `fnlwgt` | Census survey weight |

6 fields are numeric (`age`, `fnlwgt`, `education.num`, `capital.gain`, `capital.loss`, `hours.per.week`) and 8 are categorical.

The code uses all fields, which is fine for a learning exercise. For credit, housing, insurance or hiring decisions, many laws (for example, the US Equal Credit Opportunity Act for credit) forbid treating people differently by race, sex, national origin, marital status or age.

**Cleaning and split.**

* Rows with a label other than `<=50K` or `>50K` are dropped.
* `fillna("Unknown")` only replaces empty cells. Missing `workclass`, `occupation` and `native.country` values are stored as `?`, so `?` stays as its own category.
* Two stratified splits (80/20, then 75/25 of the 80%) keep the 24.1% base rate in every part.

| Part | Rows | Share | Used for |
|---|---|---|---|
| Train | 19,536 | 60% | Fitting CatBoost during the search |
| Validation | 6,512 | 20% | Early stopping, and the score $f$ the search maximizes |
| Test | 6,513 | 20% | One final score after the search |

The validation score is biased upward because it was used to choose the model. The test score is the unbiased estimate.

**Example.** The first rows of the source file:

| age | workclass | education | occupation | capital.loss | hours.per.week | income |
|---|---|---|---|---|---|---|
| 90 | ? | HS-grad | ? | 4,356 | 40 | <=50K |
| 82 | Private | HS-grad | Exec-managerial | 4,356 | 18 | <=50K |
| 66 | ? | Some-college | ? | 4,356 | 40 | <=50K |

* The `?` rows belong to people aged 90 and 66 who may be retired, so `?` carries information. Keeping `?` as a category retains 2,399 rows (7.4%) that would otherwise be dropped.
* The file is not in random order (these rows all have large `capital.loss`). `train_test_split` shuffles before splitting, so this does not affect the split.

---

## 3. Model: CatBoost

The four tuned settings control model complexity: too low underfits, too high overfits. CatBoost handles categorical features directly, and 8 of the 14 fields are categorical.

CatBoost adds up many small trees on the log-odds scale and turns the sum into a probability:

```math
F_T(\mathbf{r}) = F_0 + \eta \sum_{t=1}^{T} \mathrm{tree}_t(\mathbf{r}), \qquad \hat{p}(\mathbf{r}) = \frac{1}{1 + e^{-F_T(\mathbf{r})}}
```

Each new tree corrects the current errors, using the slope $g_i$ and curvature $h_i$ of the log loss for each row:

```math
\mathcal{L} = -\sum_i \left[ y_i \log \hat{p}_i + (1 - y_i) \log (1 - \hat{p}_i) \right], \qquad
g_i = \hat{p}_i - y_i, \qquad h_i = \hat{p}_i (1 - \hat{p}_i)
```

| Parameter | Symbol | Range | Scale | Controls |
|---|---|---|---|---|
| `learning_rate` | $\eta$ | 0.01 to 0.30 | log | How much each tree adds. Smaller needs more trees. |
| `depth` | $d$ | 4 to 10 | integer | Levels per tree: $2^d$ leaves, up to $d$ features combined. |
| `l2_leaf_reg` | $\lambda$ | 1 to 30 | log | How strongly leaf values are pulled toward 0. |
| `random_strength` | $s$ | 0 to 5 | linear | Noise added when choosing splits. |

**Depth.** CatBoost grows oblivious trees: every node on a level uses the same split. Deeper trees capture more feature interactions but fit noise more easily.

**L2 leaf regularization.** Each leaf value is a Newton step over the rows $R_j$ in the leaf:

```math
w_j = -\frac{\sum_{i \in R_j} g_i}{\sum_{i \in R_j} h_i + \lambda}
```

A larger $\lambda$ shrinks leaf values, most of all in leaves with few rows. For example, with $\sum g_i = -1.2$ and $\sum h_i = 0.6$, the leaf value is 0.75 at $\lambda = 1$ and 0.04 at $\lambda = 30$.

**Random strength.** Noise is added to each candidate split's score:

```math
\tilde{S} = S + \xi, \qquad \xi \sim \mathcal{N}(0, \rho_t^2)
```

$\rho_t$ grows with $s$ and shrinks as trees are added; $s = 0$ means no noise. This reduces overfitting to small differences between split scores.

**Categorical features.** After shuffling the rows, CatBoost encodes row $i$ from the rows before it only:

```math
\hat{c}_i = \frac{\sum_{j < i} \mathbb{1}(c_j = c_i)\, y_j + aP}{\sum_{j < i} \mathbb{1}(c_j = c_i) + a}
```

This is the average label of earlier rows with the same category, pulled toward a prior $P$. A row's own label is never used, which prevents target leakage.

**Fixed settings.** `Logloss` loss, `AUC` metric, at most 500 trees, early stopping after 50 rounds without improvement. With `eval_set` given, `use_best_model` defaults to `True`, so the model keeps its best round. `random_seed=42`.

---

## 4. Search space encoding

`decode_parameters` maps each coordinate of $\mathbf{x} \in [0,1]^4$ to a hyperparameter value:

```math
\begin{aligned}
\eta &= 0.01 \cdot 30^{x_1} && \in [0.01,\ 0.30] \\
d &= \operatorname{round}(4 + 6 x_2) && \in \lbrace 4, \dots, 10 \rbrace \\
\lambda &= 30^{x_3} && \in [1,\ 30] \\
s &= 5 x_4 && \in [0,\ 5]
\end{aligned}
```

* **Log scale for $\eta$ and $\lambda$.** Going from 0.01 to 0.02 matters about as much as going from 0.1 to 0.2. On a log scale, $\eta$ values from 0.01 to 0.03 take 32% of the axis; on a linear scale only 6.9%.
* **Rounding for $d$.** Depth must be a whole number, so $f$ is flat within each depth value. Depths 4 and 10 each cover 1/12 of the $x_2$ axis; depths 5 to 9 cover 1/6 each.

**Example.** The best run (14) came from $x_1 \approx 0.859$, $x_2 \le 1/12$, $x_3 = 0$, $x_4 = 1$, which decodes to $\eta = 0.1857$, $d = 4$, $\lambda = 1$, $s = 5$. Three of the four values sit at the edge of their range (Section 7).

---

## 5. Bayesian optimization

Each run trains a full model. A grid with 5 values per setting would need $5^4 = 625$ runs; this project uses 20. Bayesian optimization chooses each new run from all previous results.

For each untried point, the GP gives a predicted AUC $\mu_n$ and an uncertainty $\sigma_n$. Expected Improvement combines the two, so the search tries both points predicted to score well and points with little data nearby.

### 5.1 The loop

```
Input: objective f, n0 = 5 random points, N = 15 iterations

1. Draw x_1, ..., x_n0 uniformly at random from [0,1]^4; evaluate v_i = f(x_i).
2. Repeat N times:
   a. Fit a Gaussian process to all pairs (x_i, v_i).                  (5.2)
   b. Set v* = max_i v_i.
   c. Pick x_new = the point in [0,1]^4 with the highest log EI.       (5.3, 5.4)
   d. Evaluate v_new = f(x_new).
   e. Add (x_new, v_new) to the data.
3. Return θ* = θ(x_i) for the i with the highest v_i.
```

The GP is rebuilt each iteration and uses 64-bit floats, because its matrix factorization can fail in 32-bit when the noise is small.

### 5.2 Gaussian process

`SingleTaskGP` with BoTorch 0.18 defaults. The AUCs are first standardized, $\tilde{v}_i = (v_i - \bar{v}) / \mathrm{sd}(\mathbf{v})$, because they differ only in the third decimal. Predictions are converted back to AUC units.

```math
f \sim \mathcal{GP}(m,\ k), \qquad \tilde{v}_i = f(\mathbf{x}_i) + \varepsilon_i, \qquad \varepsilon_i \sim \mathcal{N}(0, \sigma^2)
```

```math
k(\mathbf{x}, \mathbf{x}') = \exp\left( -\frac{1}{2} \sum_{j=1}^{4} \frac{(x_j - x'_j)^2}{\ell_j^2} \right)
```

Nearby points get a kernel value near 1 (similar AUC expected), distant points near 0. A large $\ell_j$ means AUC barely changes with hyperparameter $j$. CatBoost with a fixed seed is deterministic, but the noise term $\sigma^2$ is still needed for the jumps at depth boundaries and small variations the smooth kernel cannot fit.

`fit_gpytorch_mll` fits $\psi = (m, \ell_1, \dots, \ell_4, \sigma^2)$ with L-BFGS-B, maximizing the log marginal likelihood plus the log prior:

```math
\log p(\tilde{\mathbf{v}} \mid X, \psi) = -\frac{1}{2} (\tilde{\mathbf{v}} - m\mathbf{1})^\top K_\psi^{-1} (\tilde{\mathbf{v}} - m\mathbf{1}) - \frac{1}{2} \log \lvert K_\psi \rvert - \frac{n}{2} \log 2\pi,
\qquad K_\psi = K + \sigma^2 I
```

The first term measures fit to the data; the second penalizes short lengthscales (overly complex fits). Priors: $\log \ell_j \sim \mathcal{N}(\sqrt{2} + \tfrac{1}{2}\log 4,\ 3)$, $\log \sigma^2 \sim \mathcal{N}(-4,\ 1)$, with $\ell_j \ge 0.025$ and $\sigma^2 \ge 10^{-4}$. With at most 20 points, the priors stabilize the six settings.

Prediction at $\mathbf{x}$, with $\mathbf{k}_n(\mathbf{x}) = [k(\mathbf{x}, \mathbf{x}_1), \dots, k(\mathbf{x}, \mathbf{x}_n)]^\top$:

```math
\mu_n(\mathbf{x}) = m + \mathbf{k}_n(\mathbf{x})^\top K_\psi^{-1} (\tilde{\mathbf{v}} - m\mathbf{1}), \qquad
\sigma_n^2(\mathbf{x}) = k(\mathbf{x}, \mathbf{x}) - \mathbf{k}_n(\mathbf{x})^\top K_\psi^{-1} \mathbf{k}_n(\mathbf{x})
```

$\mu_n$ is a weighted mix of observed AUCs, weighted toward nearby points. $\sigma_n$ is near 0 at tried points and grows away from them. The $O(n^3)$ cost is small compared with one CatBoost fit.

### 5.3 Expected Improvement

With $v^\star$ the best AUC so far:

```math
\mathrm{EI}(\mathbf{x}) = \mathbb{E}\left[\max(f(\mathbf{x}) - v^\star, 0)\right] = \sigma_n(\mathbf{x}) \left[ z\,\Phi(z) + \varphi(z) \right], \qquad
z = \frac{\mu_n(\mathbf{x}) - v^\star}{\sigma_n(\mathbf{x})}
```

EI rises with $\mu_n$ through $z\Phi(z)$ (exploitation) and with $\sigma_n$ through $\varphi(z)$ (exploration).

`LogExpectedImprovement` returns $\log \mathrm{EI}$, computed so it stays accurate when EI is tiny (Ament et al., 2023). Plain EI rounds to 0 far from good points, leaving the optimizer no gradient. The log does not change which point is best. `best_f = train_Y.max()` is in AUC units, matching the GP's predictions.

### 5.4 Finding the next point

`optimize_acqf` (`q=1`) maximizes $\log \mathrm{EI}$ over $[0,1]^4$:

1. Compute $\log \mathrm{EI}$ at 256 Sobol points (`raw_samples=256`).
2. Pick 10 of them as starting points, favoring higher values (`num_restarts=10`).
3. Run L-BFGS-B from each start inside the bounds, using PyTorch gradients.
4. Return the best point.

Several starts are needed because $\log \mathrm{EI}$ has many peaks.

### 5.5 Example: the first seven runs

| Run | Phase | $\eta$ | $d$ | $\lambda$ | $s$ | AUC | Best so far |
|---|---|---|---|---|---|---|---|
| 1 | random | 0.0122 | 4 | 1.52 | 0.26 | 0.916533 | 0.916533 |
| 2 | random | 0.0599 | 7 | 25.76 | 4.64 | 0.923398 | 0.923398 |
| 3 | random | 0.0133 | 5 | 1.71 | 1.88 | 0.912387 | 0.923398 |
| 4 | random | 0.1756 | 9 | 3.61 | 3.06 | 0.924071 | 0.924071 |
| 5 | random | 0.0135 | 8 | 8.33 | 2.19 | 0.914309 | 0.924071 |
| 6 | BO 1 | 0.1774 | 9 | 25.57 | 4.67 | 0.925731 | 0.925731 |
| 7 | BO 2 | 0.3000 | 6 | 1.00 | 5.00 | 0.927517 | 0.927517 |

Run 6 combined the learning rate and depth of run 4 with the regularization and random strength of run 2, and beat both. Run 7 was at the edge of the box, far from earlier runs, and set a new best.

---

## 6. Final model and test score

The best validation score is optimistic because it is the highest of 20 scores on the same rows. The test set gives an unbiased estimate because it was not used to choose the model.

1. $\theta^\star$ is the configuration with the highest validation AUC.
2. A new model with $\theta^\star$ is trained on training + validation rows (26,048) for all 500 trees, without early stopping.
3. The test set (6,513 rows) is scored once.

**Precision and lift at top k.** Run this after the test evaluation. It prints precision, recall and lift for the top 10%, 20% and 30% of test rows by score:

```python
scored = pd.DataFrame({"high_earner": y_test.values, "score": test_probabilities})
scored = scored.sort_values("score", ascending=False).reset_index(drop=True)
base_rate = scored["high_earner"].mean()

for share in (0.10, 0.20, 0.30):
    top = scored.head(int(len(scored) * share))
    precision = top["high_earner"].mean()
    reached = top["high_earner"].sum() / scored["high_earner"].sum()
    print(f"Top {share:.0%}: precision {precision:.1%}, "
          f"high earners reached {reached:.1%}, lift {precision / base_rate:.2f}")
```

---

## 7. Results

**Best configuration** (run 14, Bayesian optimization iteration 9):

| $\eta$ | $d$ | $\lambda$ | $s$ | Validation AUC | Test AUC |
|---|---|---|---|---|---|
| 0.1857 | 4 | 1.0 | 5.00 | 0.928654 | 0.924493 |

**Top 5 configurations (validation)**

| Run | $\eta$ | $d$ | $\lambda$ | $s$ | ROC-AUC |
|---|---|---|---|---|---|
| 14 | 0.1857 | 4 | 1.0 | 5.00 | 0.928654 |
| 12 | 0.3000 | 4 | 1.0 | 4.83 | 0.928203 |
| 16 | 0.3000 | 4 | 1.0 | 0.00 | 0.928144 |
| 20 | 0.1530 | 4 | 1.0 | 0.00 | 0.927716 |
| 18 | 0.2092 | 4 | 1.0 | 5.00 | 0.927523 |

![Validation ROC-AUC per evaluation and best value so far](optimization_progress.png)

**Findings**

1. **Gain over random start.** Best AUC rose from 0.924071 (best of 5 random runs) to 0.928654 (+0.0046). No 20-run random search was run for comparison.
2. **Best settings are at the edge of the search range.** 14 of 15 proposals have a coordinate at 0 or 1: $\eta = 0.30$ in 8, $\lambda = 1$ in 10. All top 5 use $\lambda = 1$ and $d = 4$, both lower limits. Better settings likely lie outside the box.
3. **Low learning rates were limited by the tree cap.** The three lowest scores all have $\eta \approx 0.012$ to $0.013$; 500 trees are likely too few at that rate.
4. **Top runs are within noise.** One validation AUC has a standard error of about 0.0035 to 0.0046 (binormal simulation; Hanley-McNeil). The top 5 differ by at most 0.0011, so treat them as equally good.
5. **Test is below validation by 0.0042** (about one standard error), as expected after picking the best of 20 scores on the same rows.

**Top 20% vs random selection.** Selecting 2,000 of 10,000 people:

| Approach | High earners reached | Precision | Cost per high earner (at USD 5 per contact) |
|---|---|---|---|
| Random | about 480 | 24% | about USD 21 |
| Top 2,000 by score | about 1,590 | about 80% | about USD 6 |

The model row is an estimate from the AUC alone, assuming normally distributed scores in each class; the snippet in Section 6 measures the real figures. The USD 5 contact cost is an example.

**Next steps.** Widen the search box rather than add runs inside it: the last six runs gave no gain.

---

## 8. Data and Model Limitations

| Type | Issue | Effect |
|---|---|---|
| Score bias | Validation rows are used for early stopping, picking the best round, and as $f$. | Validation AUC is too optimistic. |
| Score bias | The final model builds all 500 trees; tuned models stopped early. | The final model differs from the one scored. |
| Search coverage | Best settings sit on the limits for $\lambda$, $d$ and $\eta$. | Better settings may lie outside the box. |
| Search coverage | Depth is rounded from a continuous value. | The GP treats a step function as smooth. |
| Search coverage | The 5 starting points are uniform random. | They may not cover the search space evenly. |
| Noise | All scores come from one validation split. | Differences below about 0.004 AUC cannot be distinguished. |
| Compliance | The model uses protected attributes, and `relationship` stands in for sex and marital status. | May be unlawful for credit, housing, insurance or hiring decisions. |
| Data fit | `fnlwgt` is a census survey weight. | Not available in real customer data. |
| Data fit | The data is from 1994. | Incomes and jobs have changed; 50K then is roughly twice that today. |

---
## References

* Prokhorenkova, L. et al. (2018). *CatBoost: unbiased boosting with categorical features.* NeurIPS.
* Jones, D. R., Schonlau, M., Welch, W. J. (1998). *Efficient Global Optimization of Expensive Black-Box Functions.* Journal of Global Optimization.
* Rasmussen, C. E., Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning.* MIT Press.
* Balandat, M. et al. (2020). *BoTorch: A Framework for Efficient Monte-Carlo Bayesian Optimization.* NeurIPS.
* Ament, S. et al. (2023). *Unexpected Improvements to Expected Improvement for Bayesian Optimization.* NeurIPS.
* Hvarfner, C., Hellsten, E. O., Nardi, L. (2024). *Vanilla Bayesian Optimization Performs Great in High Dimensions.* ICML.
* Hanley, J. A., McNeil, B. J. (1982). *The meaning and use of the area under a receiver operating characteristic (ROC) curve.* Radiology.
