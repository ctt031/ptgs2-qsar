"""PTGS2 (COX-2) pIC50 predictor — interactive Streamlit front end for the final 2D-QSAR model.

Run:  streamlit run app.py

The numbers displayed are read from results/ and models/ at start-up; nothing is hard-coded.
Applicability domain follows the three-criteria cascade of the manuscript:
    (1) leverage  h <= h*
    (2) 5-NN standardised distance <= training 95th percentile
    (3) class-conditional rule  n_class < 100  and  R2_within_class < 0.3  -> class-extrapolation
"""
import gzip
import json
import os
import shutil
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import pairwise_distances

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
from ptgs2_feat import featurize  # noqa: E402

RDLogger.DisableLog("rdApp.*")
HERE = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="PTGS2 (COX-2) pIC50 predictor", page_icon="🧪", layout="wide")

CHROMONE = Chem.MolFromSmarts("O=c1ccoc2ccccc12")
CLASS_MIN_N, CLASS_MAX_R2 = 100, 0.30

T = {
    "zh": {
        "title": "PTGS2（COX-2）抑制剂活性预测",
        "sub": "2D-QSAR · 随机森林 · 15 个核心描述符 · 参考库 {n} 个化合物（ChEMBL CHEMBL230 / UniProt P35354）",
        "model": "模型信息",
        "r2": "测试集 R²", "q2": "5 折交叉验证 Q²", "rmse": "RMSE（log 单位）",
        "hstar": "杠杆阈值 h*", "n_tr": "训练集 n", "n_te": "测试集 n",
        "warn": ("预测值仅用于计算筛选，不替代实验测定。黄酮类在参考库中占比不足 3%，"
                 "其预测应视为类水平估计，同系物之间的细小差异不可分辨。"),
        "tab1": "单分子预测", "tab2": "批量预测",
        "smi": "输入 SMILES", "run": "预测",
        "pIC50": "预测 pIC₅₀", "ic50": "预测 IC₅₀", "pi": "95% 预测区间", "ad": "适用性域",
        "in": "域内", "out": "域外",
        "bad": "SMILES 无法解析，请检查结构。",
        "ad_table": "适用性域三级判据",
        "crit1": "① 杠杆 h ≤ h*", "crit2": "② 5-NN 标准化距离", "crit3": "③ 类条件判据",
        "val": "实测 / 阈值", "res": "结果", "pass": "通过", "fail": "触发",
        "picaveat": ("区间为 t(0.975, {dof}) · RMSE · √(1 + h) 的近似下限："
                     "它只涵盖测试残差，不含模型偏差，实际不确定性更大。"),
        "outmsg": "该分子落在适用性域外，预测值属外推，仅供方向性参考。",
        "preset": "载入预设集合", "area": "每行一个条目：SMILES,名称（名称可省略）",
        "brun": "批量预测", "download": "下载 CSV",
        "bnote": "按预测 pIC₅₀ 降序。判读时请结合「适用性域」列：域外结果不应作为结论。",
        "upload": "或上传 CSV（需含 SMILES 列，可选 name 列）",
        "empty": "没有可解析的条目。",
        "foot": ("数据来源：ChEMBL CHEMBL230 / UniProt P35354 · 建模流程见 scripts/ptgs2_qsar.py · "
                 "全部数值为计算预测"),
        "class": "所属化学类", "nclass": "类内成员数（参考库）", "r2class": "类内交叉验证 R²",
        "unseen": "该类未在参考库中出现",
        "notassessed": "样本不足，未单独评估",
        "mol": "结构",
        "scale": "log IC₅₀ 参考带",
        "cmp": "参照抑制剂（塞来昔布）",
        "adnote": ("本应用对任何查询都执行三条判据。正文表 2 中三个参照药物按 ①② 评定"
                   "（标 † 者），因为不对其类内次序作推断；其余 15 个成分为三条判据的合成结果。"),
    },
    "en": {
        "title": "PTGS2 (COX-2) inhibitor activity prediction",
        "sub": "2D-QSAR · random forest · 15 descriptors · reference library of {n} compounds (ChEMBL CHEMBL230 / UniProt P35354)",
        "model": "Model",
        "r2": "Test R²", "q2": "5-fold CV Q²", "rmse": "RMSE (log units)",
        "hstar": "Leverage threshold h*", "n_tr": "Training n", "n_te": "Test n",
        "warn": ("Predictions are for computational triage only and do not replace measurement. "
                 "Flavonoids make up <3% of the reference library, so their predictions should be read "
                 "as class-level estimates; fine differences between congeners are not resolvable."),
        "tab1": "Single molecule", "tab2": "Batch prediction",
        "smi": "SMILES", "run": "Predict",
        "pIC50": "Predicted pIC₅₀", "ic50": "Predicted IC₅₀", "pi": "95% prediction interval",
        "ad": "Applicability domain",
        "in": "inside", "out": "outside",
        "bad": "The SMILES string could not be parsed.",
        "ad_table": "Applicability domain — three criteria",
        "crit1": "① Leverage h ≤ h*", "crit2": "② 5-NN standardised distance",
        "crit3": "③ Class-conditional rule",
        "val": "Observed / threshold", "res": "Result", "pass": "pass", "fail": "triggered",
        "picaveat": ("The interval is a lower approximation, t(0.975, {dof}) · RMSE · √(1 + h): it "
                     "covers test-set residual error only and excludes model bias."),
        "outmsg": "This molecule lies outside the applicability domain; the value is an extrapolation.",
        "preset": "Load a preset set", "area": "One entry per line: SMILES,name (name optional)",
        "brun": "Predict batch", "download": "Download CSV",
        "bnote": "Sorted by predicted pIC₅₀. Read the applicability-domain column: an outside-domain value is not a result.",
        "upload": "or upload a CSV (needs a SMILES column, optional name column)",
        "empty": "No parseable entries.",
        "foot": ("Data: ChEMBL CHEMBL230 / UniProt P35354 · modelling pipeline in scripts/ptgs2_qsar.py · "
                 "all values are computational predictions"),
        "class": "Chemical class", "nclass": "Class members (library)",
        "r2class": "Within-class CV R²", "unseen": "class absent from the reference library",
        "notassessed": "too few members to assess",
        "mol": "Structure", "scale": "log IC₅₀ reference band",
        "cmp": "Reference inhibitor (celecoxib)",
        "adnote": ("Every query is assessed against all three criteria here. In Table 2 the three "
                   "reference drugs (marked †) are scored on ① and ② only, because no within-class "
                   "ordering is inferred from them; the fifteen constituents are scored on all three."),
    },
}

PRESET = {
    "Abelmoschus manihot (15) + controls (3)": [
        ("Hyperoside", "OC[C@H]1O[C@@H](Oc2c(-c3cc(O)c(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)[C@H](O)[C@@H](O)[C@@H]1O"),
        ("Isoquercitrin", "OC[C@H]1O[C@@H](Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)[C@H](O)[C@@H](O)[C@@H]1O"),
        ("Rutin", "C[C@@H]1O[C@@H](OC[C@H]2O[C@@H](Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)[C@H](O)[C@@H](O)[C@@H]2O)[C@H](O)[C@H](O)[C@H]1O"),
        ("Quercetin", "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"),
        ("Myricetin", "O=c1c(O)c(-c2cc(O)c(O)c(O)c2)oc2cc(O)cc(O)c12"),
        ("Dihydromyricetin", "O=C1CC(c2ccc(O)c(O)c2)Oc2cc(O)cc(O)c21"),
        ("Celecoxib", "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1"),
        ("Rofecoxib", "CS(=O)(=O)c1ccc(C2=C(c3ccccc3)C(=O)OC2)cc1"),
        ("Indomethacin", "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1"),
    ]
}


@st.cache_resource
def load_bundle():
    path = os.path.join(HERE, "models", "ptgs2_rf.joblib")
    if not os.path.exists(path):
        # The repository ships the fitted model gzipped (models/ptgs2_rf.joblib.gz)
        # so that every file stays under hosting file-size limits. Decompress once
        # on first run; nothing else in the app depends on the file name.
        gz = path + ".gz"
        if not os.path.exists(gz):
            raise FileNotFoundError(
                "model bundle not found: expected 'models/ptgs2_rf.joblib' "
                "or 'models/ptgs2_rf.joblib.gz'")
        with gzip.open(gz, "rb") as src, open(path, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return joblib.load(path)


@st.cache_resource
def load_meta():
    with open(os.path.join(HERE, "results", "ptgs2_model_summary.json"), encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_classes():
    tab = pd.read_csv(os.path.join(HERE, "results", "ptgs2_scaffold_class_table.csv"))
    tab = tab.set_index("scaffold")
    chrom = tab.loc["CHROMONE_SMARTS"]
    return tab.drop(index="CHROMONE_SMARTS"), chrom


def murcko(smi):
    m = Chem.MolFromSmiles(smi)
    return MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m is not None else ""


def class_block(smi, classes, chrom):
    """Return (label, n_members, R2_class) for the query's chemical class."""
    m = Chem.MolFromSmiles(smi)
    if m is not None and m.HasSubstructMatch(CHROMONE):
        return "chromone (flavone/flavonol)", int(chrom["n_train"]), float(chrom["R2_cv"])
    scaf = murcko(smi)
    if scaf in classes.index:
        row = classes.loc[scaf]
        return scaf, int(row["n_train"]), (float(row["R2_cv"]) if pd.notna(row["R2_cv"]) else None)
    return scaf, 0, None


def predict(bundle, smiles):
    row = featurize(smiles, bundle["feat_cols"])
    if row is None:
        return None
    X = row[bundle["keep_cols"]].values
    sel = [bundle["keep_cols"].index(c) for c in bundle["sel_cols"]]
    Xs = X[:, sel]

    pred = float(bundle["model"].predict(Xs)[0])
    Z = bundle["model"].named_steps["sc"].transform(Xs)
    dZ = Z - bundle["Zmu"]
    h = float(np.einsum("ij,jk,ik->i", dZ, bundle["XtX_inv"], dZ)[0])
    knn = float(np.sort(pairwise_distances(Z, bundle["Ztr"]), axis=1)[0, :5].mean())
    pi = bundle["t_value"] * bundle["rmse_test"] * np.sqrt(1.0 + h)

    return {"pIC50": pred, "IC50_uM": 10 ** (6 - pred),
            "PI_low": pred - pi, "PI_high": pred + pi, "PI": pi,
            "leverage": h, "knn_dist": knn}


def judge(r, bundle, classes, chrom, smiles):
    _, n_cls, r2_cls = class_block(smiles, classes, chrom)
    c1 = r["leverage"] <= bundle["h_star"]
    c2 = r["knn_dist"] <= bundle["knn_thr"]
    c3 = not (n_cls < CLASS_MIN_N and (r2_cls is None or r2_cls < CLASS_MAX_R2))
    r.update({"pass1": c1, "pass2": c2, "pass3": c3, "n_class": n_cls, "r2_class": r2_cls,
              "in_AD": bool(c1 and c2 and c3)})
    return r


def main():
    bundle, meta, (classes, chrom) = load_bundle(), load_meta(), load_classes()

    with st.sidebar:
        lang = st.radio("语言 / Language", ["中文", "English"], horizontal=True)
        t = T["zh" if lang == "中文" else "en"]

    st.title(t["title"])
    st.caption(t["sub"].format(n=meta["n_total"]))

    m = meta["metrics"][meta["best_model"]]
    with st.sidebar:
        st.header(t["model"])
        c = st.columns(2)
        c[0].metric(t["r2"], f"{m['R2_test']:.2f}")
        c[1].metric(t["q2"], f"{m['Q2_CV']:.2f}")
        c[0].metric(t["rmse"], f"{m['RMSE_test']:.3f}")
        c[1].metric(t["hstar"], f"{bundle['h_star']:.4f}")
        st.caption(f"{t['n_tr']} = {meta['n_train']} · {t['n_te']} = {meta['n_test']}")
        st.divider()
        st.warning(t["warn"])

    tab1, tab2 = st.tabs([t["tab1"], t["tab2"]])

    with tab1:
        smi = st.text_input(t["smi"], value="O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12")
        if st.button(t["run"], type="primary"):
            r = predict(bundle, smi)
            if r is None:
                st.error(t["bad"])
            else:
                judge(r, bundle, classes, chrom, smi)
                c = st.columns(4)
                c[0].metric(t["pIC50"], f"{r['pIC50']:.2f}")
                c[1].metric(t["ic50"], f"{r['IC50_uM']:.1f} μM")
                c[2].metric(t["pi"], f"{r['PI_low']:.2f} – {r['PI_high']:.2f}")
                c[3].metric(t["ad"], t["in"] if r["in_AD"] else t["out"])

                left, right = st.columns([1, 2])
                with left:
                    mol = Chem.MolFromSmiles(smi)
                    if mol is not None:
                        Draw.MolToFile(mol, os.path.join(HERE, "_query.png"), size=(420, 320))
                        st.image(os.path.join(HERE, "_query.png"), caption=t["mol"])
                with right:
                    nm, n_cls, r2_cls = class_block(smi, classes, chrom)
                    st.markdown(f"**{t['ad_table']}**")
                    rows = [
                        (t["crit1"], f"h = {r['leverage']:.4f} / {bundle['h_star']:.4f}",
                         t["pass"] if r["pass1"] else t["fail"]),
                        (t["crit2"], f"d = {r['knn_dist']:.2f} / {bundle['knn_thr']:.2f}",
                         t["pass"] if r["pass2"] else t["fail"]),
                        (t["crit3"], f"n = {n_cls} / {CLASS_MIN_N}, "
                                     f"R² = {('—' if r2_cls is None else f'{r2_cls:.3f}')} / {CLASS_MAX_R2}",
                         t["pass"] if r["pass3"] else t["fail"]),
                    ]
                    st.dataframe(pd.DataFrame(rows, columns=["", t["val"], t["res"]]),
                                 hide_index=True, width="stretch")
                    st.caption(f"{t['class']}: {nm} · {t['nclass']} = {n_cls} · "
                               f"{t['r2class']} = "
                               f"{('— ' + t['notassessed']) if r2_cls is None else f'{r2_cls:.3f}'}")
                    st.caption(t["picaveat"].format(dof=bundle["dof"]))
                if not r["in_AD"]:
                    st.info(t["outmsg"])

    with tab2:
        name = st.selectbox(t["preset"], list(PRESET.keys()))
        text = st.text_area(t["area"], value="\n".join(f"{s},{n}" for n, s in PRESET[name]),
                            height=210)
        up = st.file_uploader(t["upload"], type=["csv"], accept_multiple_files=False)
        if st.button(t["brun"], type="primary"):
            recs = []
            if up is not None:
                df = pd.read_csv(up)
                smi_col = next((c for c in df.columns if c.lower() == "smiles"), df.columns[0])
                nm_col = next((c for c in df.columns if c.lower() in ("name", "compound", "名称")), None)
                for _, x in df.iterrows():
                    recs.append((str(x[smi_col]),
                                 str(x[nm_col]) if nm_col else str(x[smi_col])[:28]))
            else:
                for line in text.strip().splitlines():
                    if not line.strip():
                        continue
                    parts = [p.strip() for p in line.split(",")]
                    recs.append((parts[0], parts[1] if len(parts) > 1 else parts[0][:28]))

            out = []
            for smi, nm in recs:
                r = predict(bundle, smi)
                if r is None:
                    out.append({"#": len(out) + 1, "name": nm, "SMILES": smi,
                                "pIC50": None, "status": "parse error"})
                    continue
                judge(r, bundle, classes, chrom, smi)
                out.append({"#": len(out) + 1, "name": nm, "SMILES": smi,
                            "pIC50": round(r["pIC50"], 2),
                            "IC50_uM": round(r["IC50_uM"], 1),
                            "PI95_low": round(r["PI_low"], 2),
                            "PI95_high": round(r["PI_high"], 2),
                            "h": round(r["leverage"], 4),
                            "knn_dist": round(r["knn_dist"], 2),
                            "AD_h": "Y" if r["pass1"] else "N",
                            "AD_knn": "Y" if r["pass2"] else "N",
                            "AD_class": "Y" if r["pass3"] else "N",
                            "AD": "inside" if r["in_AD"] else "outside",
                            "class_n": r["n_class"],
                            "class_R2": None if r["r2_class"] is None else round(r["r2_class"], 3)})
            if not out:
                st.info(t["empty"])
            else:
                df = pd.DataFrame(out).sort_values("pIC50", ascending=False, na_position="last")
                st.dataframe(df, hide_index=True, width="stretch")
                st.download_button(t["download"], df.to_csv(index=False).encode("utf-8-sig"),
                                   "ptgs2_predictions.csv", "text/csv")
                st.caption(t["bnote"])
                st.caption(t["adnote"])
                ok = df.dropna(subset=["pIC50"])
                if len(ok) > 1:
                    st.bar_chart(ok.set_index("name")["pIC50"], height=320)

    st.divider()
    st.caption(t["foot"])


if __name__ == "__main__":
    main()
