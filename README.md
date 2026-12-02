# Explainable AI for Sentiment Analysis

A notebook-based study of **model interpretability and explanation faithfulness** for a pretrained DistilBERT sentiment classifier. The project compares feature-attribution methods, tests whether highlighted words meaningfully affect predictions, and examines how predictions respond to controlled changes in text.

The implementation is in [`Explainable_AI.ipynb`](Explainable_AI.ipynb) and is designed to run in Google Colab or a Python notebook environment.

## Project Goals 

The notebook investigates:

1. **Local explanations:** How do LIME, SHAP, and word-level occlusion explain the model's sentiment predictions?
2. **Agreement:** To what extent do explanation methods identify the same influential words?
3. **Faithfulness:** Does removing words marked as important change the model's prediction more than removing random words?
4. **Sensitivity:** How do controlled name and country substitutions affect sentiment scores?
5. **Comparison with a lexicon:** How do VADER sentiment scores and word-level signals compare with DistilBERT and its explanations?
6. **Additional analysis:** Confidence and calibration, conformal prediction, explanation stability, negation sensitivity, counterfactual examples, and aggregate word-cloud visualizations.

## Dataset and Model

- **Dataset:** Stanford Sentiment Treebank (SST-2), loaded from Hugging Face Datasets using `stanfordnlp/sst2`.
- **Split used:** The validation split (872 sentences).
- **Labels:** `0 = negative`, `1 = positive`.
- **Classifier:** `distilbert/distilbert-base-uncased-finetuned-sst-2-english`, loaded through the Hugging Face Transformers text-classification pipeline.
- **Execution device:** CPU (`device=-1`) as configured in the notebook.

The notebook evaluates the classifier on the selected SST-2 validation sentences and reports its accuracy, the majority-class baseline, and the proportion of high-confidence predictions.

## Methods

### Explanation methods

- **LIME:** Generates local word-level explanations for a reproducible sample of 50 sentences.
- **SHAP:** Uses Partition SHAP with a whitespace text masker on 30 sentences from the same sample.
- **Occlusion:** Removes one word at a time and measures the change in positive-class probability.
- **Agreement analysis:** Compares top-word sets using Jaccard overlap.

### Faithfulness and robustness tests

- **Deletion test:** Compares the change in positive sentiment probability after removing LIME- or SHAP-important words with the change after removing random non-important words.
- **Label-flip analysis:** Measures how often deletion changes the predicted class.
- **Controlled substitutions:** Tests sentiment-bearing and neutral sentence pairs with names or countries swapped.
- **VADER comparison:** Compares VADER compound sentiment scores and word-level valence signals with DistilBERT predictions and explanations.
- **Further diagnostics:** Includes cumulative deletion, confidence-versus-faithfulness analysis, a reliability diagram with expected calibration error (ECE), split conformal prediction, global SHAP visualization, LIME stability, negation sensitivity, and single-word counterfactual analysis.

## Figures and Outputs

The notebook saves plots to a `figures/` directory, generally in both **PNG** (for viewing) and **PDF** (for reports or posters).

The figure set includes:

- LIME word frequency and SHAP explanations for positive, negative, and uncertain examples
- LIME/SHAP/occlusion comparison and explanation overlap
- Important-word versus random-word deletion and label-flip comparisons
- Name/country substitution effects
- VADER versus model/explanation overlap
- Additional diagnostics (Figures 9–16)
- LIME, SHAP, consensus, and VADER word clouds (Figures 17–20)

The notebook also prints a summary of the main numerical results. Exact values are produced when the notebook is executed; they are not hard-coded in this README.

## Requirements

The notebook uses Python and the following libraries:

- `numpy`
- `pandas`
- `torch`
- `transformers`
- `datasets`
- `shap`
- `lime`
- `scipy`
- `scikit-learn`
- `matplotlib`
- `vaderSentiment`
- `wordcloud`

Install the dependencies in a notebook cell or terminal:

```bash
pip install numpy pandas torch transformers datasets shap lime scipy scikit-learn matplotlib vaderSentiment wordcloud
```

The notebook downloads the SST-2 dataset and pretrained model the first time they are needed. An internet connection is therefore required for the initial run.

## How to Run

### Google Colab

1. Upload `Explainable_AI.ipynb` to Google Colab.
2. Select a Python runtime. The notebook is configured to run on CPU; a GPU is not required by its current pipeline configuration.
3. Install the dependencies using the command above.
4. **Define the random seed before running the analysis cells.** The notebook references `SEED` but does not define it in the uploaded version. Add this near the beginning:

   ```python
   SEED = 42
   ```

5. Run the notebook cells in order, from the environment/version check through the main analysis.
6. Run the additional-analysis cell (Figures 9–16) after the summary cell, as indicated in the notebook.
7. Run the word-cloud cell (Figures 17–20) after the additional-analysis cell.
8. Retrieve the generated `figures/` directory from the notebook environment.

### Local Jupyter

1. Create and activate a Python environment.
2. Install the required packages.
3. Open the notebook in Jupyter.
4. Add `SEED = 42` before the first cell that uses it.
5. Execute the cells in order.

Some notebook cells use the Colab/Jupyter shell syntax `!pip install`; if running outside an IPython notebook, install packages from the terminal instead.

## Reproducibility

- Random sampling and several randomized procedures use `SEED`.
- The notebook uses fixed sample sizes for LIME and SHAP.
- Model and dataset versions may change over time if upstream Hugging Face assets are updated.
- LIME and SHAP explanations are approximate and depend on their sampling/masking settings.
- Results are specific to the SST-2 validation split and the selected pretrained classifier.

For more rigorous reproducibility, record the package versions printed by the first notebook cell and pin the model and dataset revisions.

## Important Notes and Limitations

- This is an **explainability experiment**, not a production sentiment-analysis application.
- Feature attribution indicates how a method associates input words with a model output; it does not establish causal understanding or human-like reasoning.
- Deletion tests can create unnatural or grammatically altered sentences, which may affect model behavior.
- Name/country substitution tests are limited to the templates and substitutions defined in the notebook; they are not a comprehensive fairness audit.
- High confidence does not necessarily imply correctness or faithful explanations.
- The notebook contains computationally intensive explanation steps. Runtime depends on hardware, package versions, and model download/cache status.

## Repository Structure

```text
.
├── Explainable_AI.ipynb   # Analysis and experiments
├── README.md              # Project documentation
└── figures/               # Generated PNG and PDF plots (created at runtime)
```

## Acknowledgements

This project uses the SST-2 dataset and pretrained DistilBERT model available through Hugging Face, along with open-source explainability and sentiment-analysis libraries including LIME, SHAP, and VADER.
