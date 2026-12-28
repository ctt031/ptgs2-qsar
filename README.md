# PTGS2 (COX-2) Bioactivity Prediction App

A **Streamlit** web application that predicts the inhibitory potency (pIC<sub>50</sub>) of
query molecules against **PTGS2 / COX-2** — a candidate target in podocyte injury — using a
Random Forest model built on **15 two-dimensional descriptors**, and reports a
**three-criteria applicability-domain verdict** alongside every prediction.

Built as the computational companion to *"An Integrative Bioinformatics and Computational
Analysis of Potential Molecular Targets and Mechanisms of Abelmoschus manihot (L.) Medik.
in Podocyte Injury"* (Section 3.5).

> **Intended use:** computational triage only. Predictions do not replace experimental
> measurement and should not be used to rank close analogues. See [Limitations](#-limitations).

---

## 🚀 Features

- Enter a **single SMILES** string → pIC<sub>50</sub>, IC<sub>50</sub>, 95% prediction interval, 2D structure, and the full domain verdict.
- Upload a **CSV of SMILES** → batch prediction, sortable in the browser, exportable as CSV.
- Automatic descriptor calculation with **RDKit** (985 descriptors reduced to the 15 used by the model) — no Java, no PaDEL, no external service.
- **Three-criteria applicability domain**: leverage (Williams plot), 5-NN standardised distance, and a class-conditional rule based on Bemis–Murcko scaffold classes.
- Every number in the interface is read from `models/` and `results/` at start-up — **nothing is hard-coded**.
- Bilingual interface (English / Chinese) via the sidebar, for figure screenshots in either language.
- Runs fully offline; no account, API key or server required.

---

## 📂 Project Structure

```
├── app.py                              # Streamlit application (single + batch modes)
├── requirements.txt                    # runtime dependencies
├── scripts/
│   └── ptgs2_feat.py                   # 2D descriptor computation (985 dims)
├── models/
│   ├── ptgs2_rf.joblib.gz              # fitted Random Forest, gzipped (~16 MB; decompressed on first run)
│   └── ptgs2_rf_meta.json              # h*, 5-NN threshold, 15 selected descriptors
├── results/
│   ├── ptgs2_model_summary.json        # metrics for RF / XGBoost / PLS
│   └── ptgs2_scaffold_class_table.csv  # per-class size and internal CV R²
├── data/
│   ├── ptgs2_desc_train.csv.gz         # curated PTGS2 training set, 3,247 compounds (gzipped CSV)
│   └── example_query.csv               # the 18 query compounds of the manuscript
├── LICENSE                             # MIT (code)
└── LICENSE-DATA                        # CC BY 4.0 (model weights, tables)
```

---

## 🛠️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/ctt031/ptgs2-qsar.git
cd ptgs2-qsar
```

### 2. Create and activate an environment

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

### 1. Run the app

```bash
streamlit run app.py
```

The interface opens at <http://localhost:8501>.

### 2. Predict a single molecule

Paste a SMILES string into the text box and press **Predict**. You get the predicted
pIC<sub>50</sub>, the corresponding IC<sub>50</sub> in µM, a 95% prediction interval
(*t*(0.975, 2582) · RMSE · √(1 + *h*) ≈ ±1.35 log units), the molecular structure, and the
three domain criteria with the underlying leverage and 5-NN values.

### 3. Predict a batch

Upload a CSV with a `SMILES` column (an optional `name` column is carried through), or
paste SMILES line by line. Results are sortable and downloadable as CSV, with the three
criteria in separate columns (`AD_h`, `AD_knn`, `AD_class`) so each can be checked
independently.

---

## 📊 Example Input Format

`data/example_query.csv` contains the eighteen query structures of the manuscript — the
fifteen *A. manihot* constituents plus three reference inhibitors. Running the app on this
file reproduces the published predictions exactly.

```csv
name,SMILES
Celecoxib,Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1
Quercetin,O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12
Rutin,C[C@@H]1O[C@@H](OC[C@H]2O[C@@H](Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)[C@H](O)[C@@H](O)[C@@H]2O)[C@H](O)[C@H](O)[C@H]1O
```

---

## 📚 Training Set

`data/ptgs2_desc_train.csv.gz` is the curated training set used to fit the model: 3,247
human PTGS2 inhibitors retrieved from ChEMBL release 33 and PubChem, with activity
expressed as pIC50. Each row contains the SMILES string, the pIC50 value and the 985
RDKit 2D descriptors computed by `scripts/ptgs2_feat.py`. Decompress with
`gzip -d data/ptgs2_desc_train.csv.gz` before reading.

The bioactivity records are derived from public sources (ChEMBL 33, CHEMBL230; PubChem);
see `LICENSE-DATA` for the terms that apply to this file.

---

## 📈 Model Performance

| Item | Value |
|---|---|
| Target | PTGS2 / COX-2 (ChEMBL `CHEMBL230`, UniProt `P35354`) |
| Training / test | 2,598 / 649 compounds (Kennard–Stone 8:2) |
| Descriptors | 985 → 894 → **15** (variance + collinearity filter, RF importance, RFE) |
| Algorithm | Random Forest, 500 trees |
| Test R² / RMSE | **0.631** / **0.689** log units |
| 5-fold CV Q² | **0.434** |
| Scaffold-split R² | 0.201 (RMSE 0.879) |
| Y-randomisation (30 runs) | mean Q² −0.080, best −0.045 |

Screened alternatives on the same split and features: XGBoost R² 0.614 / Q² 0.409;
PLS R² 0.094 / Q² 0.068.

---

## ⚠️ Limitations

- **Flavonoids are under-represented.** They are less than 3% of the reference library and
  the chromone class has an internal cross-validated R² of 0.156 (53 training members), so all
  fifteen constituents are flagged as **class extrapolations**. Their predictions are
  class-level estimates; differences between close analogues are not resolvable.
- **Cross-scaffold performance is weak** (R² 0.201 under a Murcko split). A query from a
  chemotype absent from the training set should be read as a potency tier, not a rank.
- **The prediction interval covers test residuals only**, not model bias.
- The model addresses a single endpoint (PTGS2 inhibition) and says nothing about COX-1
  selectivity, ADMET properties or in vivo activity.

---

## 📖 Data Sources & References

- **Bioactivity data** — ChEMBL 33, target `CHEMBL230` (human IC<sub>50</sub> only; non-human
  orthologues, cell-/tissue-/blood-based assays, censored relations and values outside
  1 pM–10 mM removed; replicates averaged), supplemented by a PubChem retrieval of 1,844
  PTGS2 assays → 3,247 curated compounds (pIC<sub>50</sub> 4.00–10.70, median 6.17, SD 1.13).
- **Descriptors** — 217 RDKit physicochemical/topological descriptors, a 512-bit ECFP4
  fingerprint (chirality on), and a 256-bit Gobbi 2D pharmacophore fingerprint.
- **RDKit** — <https://www.rdkit.org/> · **scikit-learn** — <https://scikit-learn.org/> ·
  **Streamlit** — <https://streamlit.io/>
- **ChEMBL** — <https://www.ebi.ac.uk/chembl/> · **PubChem** — <https://pubchem.ncbi.nlm.nih.gov/>

The full analysis pipeline (data curation, feature selection, both splitting regimes,
Y-randomisation, assay-format sensitivity, figure and table generation) is published
separately, so that this repository stays small enough to deploy.

---

## 📄 License

- **Code** (`app.py`, `scripts/`) — MIT, see [`LICENSE`](LICENSE).
- **Model weights, tables and example data** — CC BY 4.0, see [`LICENSE-DATA`](LICENSE-DATA).

Citation metadata is in [`CITATION.cff`](CITATION.cff). If you use this model, please cite
the article and the archived software release.

## 👨‍💻 Authors and contact

Toutou Chen¹, Weiqing Qian¹, Xiaohan Cao¹, Yuyang Su¹, Meng Zhu¹,³, Ziyu Gao¹,²,
Yan Liao¹, Huixue Zhao²\*, Xiaocan Lei¹\*

¹ Clinical Anatomy and Reproductive Medicine Application Institute, Hengyang Medical School,
University of South China, Hengyang 421001, Hunan, China
² Clinical Microbiology Laboratory, Affiliated Hengyang Hospital of Hunan Normal University
& Hengyang Central Hospital, Hengyang 421001, Hunan, China
³ School of Stomatology, Hunan University of Chinese Medicine, Changsha 410208, Hunan, China

Chen and Qian contributed equally; Zhao and Lei are the corresponding authors.
Questions about the model or requests for re-analysis should be addressed to the
corresponding authors. Bug reports and feature requests are welcome as GitHub issues.
