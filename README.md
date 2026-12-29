# Dimensionality reduction performance of optimised kernel-based methods: a comparative study

Companion repository for the IEEE Access manuscript of the same title.

## Authors

**Thanh Do Van**<sup>1,2</sup>, **Loi Ngo Thanh**<sup>2</sup>

1. Institute of Theoretical and Applied Research, Duy Tan University, Hanoi, 100000, Vietnam  
2. School of Computer Science and Artificial Intelligence, Duy Tan University, Da Nang, 550000, Vietnam  

Corresponding authors: Thanh Do Van (dovanthanh2@duytan.edu.vn); Loi Ngo Thanh (ngothanhloi@dtu.edu.vn).

This study received no specific grants from the public, commercial, or not-for-profit funding agencies.

---

## Abstract

Kernel methods represent a pivotal branch of nonlinear dimensionality reduction, with Kernel Principal Component Analysis (KPCA) as the most prominent and widely used method. These methods extend linear techniques into higher-dimensional feature spaces through the kernel trick. They are highly sensitive to the choice of kernel, with the optimal kernel identified through trial and error. More recently, a kernel-based linear Principal Component Analysis (KTPCA) has been introduced. Unlike KPCA, it does not use the kernel trick and enables efficient dimensionality reduction across datasets of arbitrary structure.

This study systematically compares KTPCA with KPCA across four dimensions: data quality preservation (compression, geometric structures, and predictive accuracy), scalability, computational complexity, and interpretability. Experiments on ten large real-world datasets, using six identically defined kernels, demonstrate that KTPCA tends to achieve better dimensionality reduction performance than KPCA. Practical guidelines for applying KTPCA in forecasting tasks are provided, and a dedicated framework is validated in large-scale applications. Notably, results on the CIFAR-10 dataset highlight KTPCA’s potential in image reconstruction. These findings establish KTPCA as a robust and scalable approach, offering actionable insights for integrating dimensionality reduction into machine learning systems across predictive and image reconstruction domains.

**Index Terms—** Big data, Dimensionality reduction, Optimised kernel-based method, Principal Component Analysis, Time Series Prediction, Image recognition.

---

## Methodology

Let the dataset $\mathbf{X}$ be an $m \times n$ matrix

$$\mathbf{X} = [\mathbf{X}_1,\mathbf{X}_2,\ldots,\mathbf{X}_n] = (x_{ij}), \qquad i=1,\ldots,m,\; j=1,\ldots,n,$$

where $m$ and $n$ are the number of observations and data vectors, respectively. A data point is denoted $\boldsymbol{\chi}_i \in \mathbb{R}^{n}$. Dimensionality reduction seeks a mapping $\mathcal{R}:\mathbb{R}^{n}\to\mathbb{R}^{d}$ with $d \ll n$ such that $\mathcal{R}(\mathbf{X})$ retains the essential information of $\mathbf{X}$.

### PCA, KPCA and KTPCA

When $\mathbf{X}$ is mean-centred, PCA constructs the covariance matrix, retains the leading $d$ eigenvectors in $\mathbf{E}\in\mathbb{R}^{n\times d}$, and forms the reduced representation $\boldsymbol{\Omega}=\mathbf{X}\mathbf{E}$. The cumulative eigenvalue ratio of the first $d$ principal components is

$$\mathrm{CER}(d)=\frac{\sum_{i=1}^{d}\lambda_i}{\sum_{i=1}^{n}\lambda_i}\cdot 100, \qquad d=1,\ldots,n-1.$$

Within PCA, this quantity corresponds to the cumulative explained variance ratio.

KPCA is a nonlinear extension of PCA. A kernel $\kappa:\mathbb{R}^{n}\times\mathbb{R}^{n}\to\mathbb{R}$ is defined on data points, the kernel matrix $\mathbf{K}$ is $m\times m$, and the centred kernel $\widetilde{\mathbf{K}}=\mathbf{HKH}$ is decomposed. The reduced coordinates of a new observation are obtained from the training kernel principal components. In KPCA, CER quantifies the proportion of variance explained in the induced feature space and does not correspond to variance explained in the original data space. Under appropriate centring and normalisation, KPCA with a linear kernel is mathematically equivalent to PCA.

KTPCA, introduced in [16], is similar to PCA except that the covariance matrix is replaced by a kernel matrix. After mean-centring, kernels are defined on data vectors, $\kappa:\mathbb{R}^{m}\times\mathbb{R}^{m}\to\mathbb{R}$, and the Gram matrix is $n\times n$. The reduced representation remains a linear projection $\boldsymbol{\Omega}=\mathbf{X}\mathbf{E}$ with $\mathbf{E}\in\mathbb{R}^{n\times d}$. When the kernel is the inner product, the kernel matrix becomes the covariance matrix and KTPCA reduces to PCA. Although KTPCA exploits a kernel to drive nonlinear projection directions, dimensionality reduction is ultimately performed by linear projection in the original data space. For a nonlinear kernel, CER does not correspond to the cumulative proportion of variance explained in the original dataset; it remains a useful criterion for determining the number of latent factors retained in predictive tasks.

### Kernels, Gaussian scale and normalisation

The comparison uses six kernels with consistently defined parameters: three polynomial kernels $\mathrm{PL}_1$, $\mathrm{PL}_2$ and $\mathrm{PL}_3$, and three Gaussian kernels $\mathrm{GA}_1$, $\mathrm{GA}_2$ and $\mathrm{GA}_3$. $\mathrm{PL}_1$ is the inner product. The polynomial kernels are $\mathrm{PL}_2(0.5,2,0.5)$ and $\mathrm{PL}_3(0.5,3,0.5)$ for all datasets. For KPCA,

$$
\rho^{2}=c\cdot\rho^{2}_{\mathrm{kpca}}=c\cdot\frac{1}{m}\sum_{i=1}^{m}\min_{i\neq j}\|\boldsymbol{\chi}_i-\boldsymbol{\chi}_j\|^{2}.
$$

For KTPCA,

$$
\rho^{2}=c\cdot\rho^{2}_{\mathrm{ktpca}}=c\cdot\frac{1}{n}\sum_{i=1}^{n}\min_{i\neq j}\|\mathbf{X}_i-\mathbf{X}_j\|^{2}.
$$

$\mathrm{GA}_1$ uses $c=1$; $\mathrm{GA}_2$ and $\mathrm{GA}_3$ use $0.90$ and $1.10$ of the dataset-derived $\rho^{2}_{\mathrm{kpca}}$ or $\rho^{2}_{\mathrm{ktpca}}$.

Before dimensionality reduction, the training datasets are standardised. For KPCA and KTPCA the appropriate approaches are Z-score standardisation and mean-centring, with statistics computed exclusively from the training block. The study compares the two methods under both approaches for compression and geometric-structure preservation. For forecasting accuracy, one normalisation is used after those results have been examined.

### Evaluation criteria

Data quality preservation is assessed by:

- **compression**, the number of retained latent factors at a CER threshold of $75\%$ or $95\%$;
- **global geometry**, MDS Stress ($M$), Spearman’s rank correlation ($S$) and Pearson distance correlation ($P$);
- **local geometry**, Trustworthiness $T(h)$;
- **forecast accuracy**, out-of-sample RMSE and the Diebold–Mariano test on one-step-ahead forecast errors.

Scalability is assessed by out-of-sample extension. Computational complexity is $O(m^{3})$ for KPCA and $O(mn^{2})$ for KTPCA. Interpretability is assessed by the relation of latent factors to the original predictors: KTPCA factors are linear combinations of the normalised original predictors, whereas KPCA factors are related to those predictors indirectly through the kernel matrix.

The ten empirical datasets are CPI, VN30, VNI, Appliances Energy (AE), Air Quality (AQ), Residential Building (RB), Dow Jones (DJI), S&P 500 (S&P), Nasdaq and Superconductivity (SC).

---

## Case study: VN30

Section IV of the manuscript proposes a KTPCA application framework for forecasting (FORECAST). The framework is validated on the daily VN30 Index. The VN30 dataset comprises $366$ observations and $34$ original variables, excluding the target. Training data are mean-centred and the CER threshold is fixed at $75\%$. The six kernels are those of Section III-B2.

Two forecasting models are considered.

1. **Second-order Taylor expansion.** Parameters are estimated by bidirectional stepwise selection. Out-of-sample forecasts use one-step-ahead prediction in an expanding window. At CER $75\%$, PCA retains $14$ latent factors on the training set.
2. **LSTM.** The VN30 index is converted to daily returns. KTPCA is applied exclusively to mean-centred training predictors, with the kernel matrix constructed across predictors. The smallest number of eigenvectors whose eigenvalues account for at least $75\%$ of the total sum of eigenvalues is retained. The LSTM input comprises contemporaneous and lagged factor vectors, with lag lengths $5$ and $10$ (sequences of length $6$ and $11$). The architecture is one LSTM layer with $d$ hidden units, a two-neuron ReLU dense layer and a linear output. Lag length, batch size and learning rate are chosen by minimising validation RMSE under an expanding window, with early stopping and a maximum of $100$ epochs. Test predictors are centred with the combined training–validation mean and projected onto the fixed KTPCA eigenvectors.

Kernel comparison in the FORECAST framework uses the Diebold–Mariano test on out-of-sample forecast-error vectors. When the test does not reject equality, out-of-sample RMSE is used as a supplementary criterion. In the LSTM application reported in Table 15, none of the pairwise model comparisons yields a statistically significant difference.

The executable VN30 LSTM pipeline of this repository is documented in [`src-cs-vn30/README-CS-VN30.md`](src-cs-vn30/README-CS-VN30.md).

---

## Limitations

The manuscript states that other dimensionality-reduction methods, including t-SNE, UMAP and autoencoders, are beyond the scope of the present analysis. CER has different interpretations in PCA, KPCA and KTPCA; it is used as a consistent operational criterion for latent-factor selection, not as a measure with an identical statistical interpretation across methods. A high CER does not necessarily guarantee low out-of-sample forecast error. For image reconstruction, assessing quality at fixed CER thresholds may not yield an equitable comparison of kernels, because the associated dimensionality budgets differ; CER may not be a suitable screening criterion for the optimal kernel in that application.

**Image case study (CIFAR-10).** Section V applies KTPCA to vectorised CIFAR-10 training images and reconstructs images from the corresponding test set. The image source code is **not submitted** with this repository. CIFAR-10 numerical tables and figures in the manuscript are not reproduced here.

This repository currently provides:

- the intrinsic KPCA–KTPCA comparison pipeline on the ten tabular datasets (`src/`);
- the VN30 KTPCA–LSTM forecasting case study (`src-cs-vn30/`).

It does not include the CIFAR-10 reconstruction code, and it does not re-implement every numerical table of Section III (in particular the second-order Taylor forecasting comparison on all ten datasets).

---

## Conclusion

Although the cumulative eigenvalue ratio (CER) has different interpretations in PCA, KPCA and KTPCA, it provides a practical criterion for selecting the number of latent factors retained for subsequent predictive modelling. In PCA, CER represents the cumulative proportion of variance explained, whereas in KPCA and KTPCA it serves as a method-specific measure of the cumulative contribution of retained eigenvalues.

This study systematically compares KPCA and KTPCA across data quality preservation, scalability, computational complexity and interpretability. Experiments on ten large-scale real-world datasets using six kernel configurations indicate that KTPCA generally achieves better dimensionality-reduction performance than KPCA under identical kernel specifications and CER thresholds, although the extent of its advantage varies across evaluation criteria and experimental settings. For data compression, KTPCA achieves better performance than KPCA under the evaluated Gaussian kernels and generally performs better under polynomial kernels, with some exceptions. KTPCA also tends to preserve global and local geometric structures more effectively than KPCA, although this advantage is not universal. In forecasting experiments using mean-centred data, models constructed from KTPCA-reduced datasets generally achieve higher out-of-sample accuracy than their KPCA-based counterparts.

The study also proposes a framework for applying KTPCA to forecasting tasks involving large-scale datasets, evaluated with a second-order Taylor expansion and an LSTM network. In addition, KTPCA is applied to dimensionality reduction of vectorised CIFAR-10 training images, followed by reconstruction of images from the corresponding test set. Under the evaluated configurations, the number of retained latent factors may provide a more informative criterion than CER alone for screening kernel configurations for image reconstruction.

Future work could extend the comparison to t-SNE, UMAP and autoencoders and investigate the applicability of KTPCA to a broader range of downstream tasks, particularly interpretable image recognition.

---

## Repository layout

| Path | Role |
|------|------|
| `src/` | Intrinsic PCA / KPCA / KTPCA evaluation on the ten tabular datasets |
| `src-cs-vn30/` | VN30 KTPCA–LSTM forecasting case study |
| [`docs/Kernel_Mathematical-Algorithms_v1.0.md`](docs/Kernel_Mathematical-Algorithms_v1.0.md)  | KTPCA implementation protocol |
| `data/NEW_WAY/` | Tabular workbooks |
| [`CITATION.cff`](CITATION.cff) | Citation metadata |
| [`Glossary.md`](Glossary.md) | This glossary defines the precise meaning of key terms used throughout
the project. |
| `LICENSE` | MIT licence |

Configuration and execution of the two code trees are documented in the subdirectory guidelines. Do not treat this file as a substitute for those instructions.

- Intrinsic KPCA / KTPCA pipeline: [`src/README_KTPCA-KPCA.md`](src/README_KTPCA-KPCA.md)
- VN30 LSTM case study: [`src-cs-vn30/README-CS-VN30.md`](src-cs-vn30/README-CS-VN30.md)

Run commands from the repository root, which contains `data/`.

---

## Citation

If you use this repository, cite the IEEE Access article once the DOI is assigned, and `CITATION.cff`.

```
Thanh Do Van and Loi Ngo Thanh,
"Dimensionality reduction performance of optimised kernel-based methods: a comparative study,"
IEEE Access.
```

The earlier KTPCA method paper cited by the manuscript is:

```
D. V. Thanh and N. M. Hai,
"Kernel-based dimension reduction method for time series nowcasting,"
IEEE Access, vol. 12, pp. 173223–173242, 2024.
```

---

## Licence

MIT License. See `LICENSE`.
