#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_port_detector.py - addestra il rilevatore di flood sulle statistiche di porta OpenFlow

Input : data/raw/port_samples.csv   (prodotto da experiments/collect_port_data.py)
Output: ml/port_detector.json       (modello per il controller, inferenza in puro Python)
        results/port_detector_report.json (metriche per la tesi)

Valutazione: GroupKFold per SCENARIO (campioni dello stesso scenario mai sia in train sia in test).
Modelli confrontati: soglia sul solo rx_mbps (baseline), regressione logistica, albero (prof. 3),
random forest (30 alberi, prof. 4). Si esporta l'albero se la sua F1 e' entro 0,01 dalla
migliore (preferenza per il modello piu' semplice), altrimenti la random forest.
Uso: python3 ml/train_port_detector.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
CSV = os.path.join(ROOT, "data", "raw", "port_samples.csv")
OUT_MODEL = os.path.join(HERE, "port_detector.json")
OUT_REPORT = os.path.join(ROOT, "results", "port_detector_report.json")
ALL_FEATURES = ['rx_mbps', 'tx_mbps', 'rx_kpps', 'ack_ratio', 'avg_pkt_b', 'd_rx_mbps']   # quelle che il controller calcola
# Il modello usa solo feature in bit/s e il rapporto di direzione. rx_kpps e avg_pkt_b sono ESCLUSE: in Mininet
# il TSO/GSO fa contare i segmenti TCP aggregati (~13 KB per "pacchetto"), quindi separerebbero TCP e UDP per un
# effetto del banco di prova che su una rete reale non c'e'.
FEATURES = ['rx_mbps', 'tx_mbps', 'ack_ratio', 'd_rx_mbps']


def export_trees(estimators, name):
    trees = []
    for est in estimators:
        t = est.tree_
        val = t.value[:, 0, :]
        classes = list(est.classes_)
        p1 = (val[:, classes.index(1)] / val.sum(axis=1)).tolist() if 1 in classes else [0.0] * t.node_count
        trees.append({'left': t.children_left.tolist(), 'right': t.children_right.tolist(),
                      'feature': t.feature.tolist(), 'threshold': t.threshold.tolist(), 'p1': p1})
    return {'model': name, 'features': FEATURES, 'trees': trees}


def predict_json(model, X):
    out = []
    for x in X:
        acc = 0.0
        for t in model['trees']:
            n = 0
            while t['left'][n] != -1:
                n = t['left'][n] if x[t['feature'][n]] <= t['threshold'][n] else t['right'][n]
            acc += t['p1'][n]
        out.append(acc / len(model['trees']))
    return np.array(out)


def main():
    if not os.path.exists(CSV):
        sys.exit("Manca %s: esegui prima experiments/collect_port_data.py" % CSV)
    df = pd.read_csv(CSV)
    n_all = len(df)
    df = df[df['label'] >= 0].reset_index(drop=True)
    X, y, g = df[FEATURES].values, df['label'].values, df['scenario'].values
    XA = df[ALL_FEATURES].values
    print("Campioni: %d (esclusi %d ambigui); positivi (flood): %d; scenari: %d" %
          (len(df), n_all - len(df), int(y.sum()), len(set(g))))
    if y.sum() < 20 or (y == 0).sum() < 20:
        sys.exit("Dati insufficienti.")

    models = {
        'soglia_rx': None,
        'logistica': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight='balanced')),
        'albero_d3': lambda: DecisionTreeClassifier(max_depth=3, class_weight='balanced', random_state=0),
        'foresta_30x4': lambda: RandomForestClassifier(n_estimators=30, max_depth=4, class_weight='balanced',
                                                       random_state=0),
    }
    gkf = GroupKFold(n_splits=min(5, len(set(g))))
    res = {k: {'y': [], 'p': [], 'kind': []} for k in models}
    for tr, te in gkf.split(X, y, g):
        for name, mk in models.items():
            if name == 'soglia_rx':       # soglia sul solo rx_mbps scelta sul train (massimizza la F1)
                cands = np.unique(np.round(X[tr, 0], 1))
                best = max(cands, key=lambda c: f1_score(y[tr], (X[tr, 0] >= c).astype(int), zero_division=0))
                pred = (X[te, 0] >= best).astype(int)
            else:
                m = mk().fit(X[tr], y[tr])
                pred = m.predict(X[te])
            res[name]['y'] += list(y[te]); res[name]['p'] += list(pred); res[name]['kind'] += list(df['kind'].values[te])
    report = {'n_samples': int(len(df)), 'n_positive': int(y.sum()), 'n_scenarios': int(len(set(g))),
              'cv': 'GroupKFold per scenario', 'models': {}}
    print("\n%-14s %9s %9s %9s" % ("modello", "precision", "recall", "F1"))
    f1s = {}
    for name in models:
        yy, pp, kk = np.array(res[name]['y']), np.array(res[name]['p']), np.array(res[name]['kind'])
        pr, rc, f1 = (precision_score(yy, pp, zero_division=0), recall_score(yy, pp, zero_division=0),
                      f1_score(yy, pp, zero_division=0))
        f1s[name] = f1
        fp_by_kind = {str(k): int(((pp == 1) & (yy == 0) & (kk == k)).sum()) for k in sorted(set(kk))}
        report['models'][name] = {'precision': pr, 'recall': rc, 'f1': f1, 'falsi_positivi_per_tipo': fp_by_kind}
        print("%-14s %9.3f %9.3f %9.3f    falsi positivi per tipo: %s" % (name, pr, rc, f1,
              {k: v for k, v in fp_by_kind.items() if v}))

    # controllo: con tutte e sei le feature (incluse quelle sensibili al TSO/GSO)
    report['con_sei_feature'] = {}
    print("\nPer confronto, con tutte e sei le feature (incluse rx_kpps e avg_pkt_b, sensibili al TSO/GSO):")
    for name in ('logistica', 'albero_d3', 'foresta_30x4'):
        yy, pp = [], []
        for tr, te in gkf.split(XA, y, g):
            m = models[name]().fit(XA[tr], y[tr])
            pp += list(m.predict(XA[te])); yy += list(y[te])
        yy, pp = np.array(yy), np.array(pp)
        r_ = {'precision': precision_score(yy, pp, zero_division=0), 'recall': recall_score(yy, pp, zero_division=0),
              'f1': f1_score(yy, pp, zero_division=0), 'falsi_positivi': int(((pp == 1) & (yy == 0)).sum())}
        report['con_sei_feature'][name] = r_
        print("%-14s %9.3f %9.3f %9.3f    falsi positivi: %d" % (name, r_['precision'], r_['recall'], r_['f1'],
                                                                 r_['falsi_positivi']))
    t6 = DecisionTreeClassifier(max_depth=3, class_weight='balanced', random_state=0).fit(XA, y)
    imp6 = dict(zip(ALL_FEATURES, t6.feature_importances_.tolist()))
    report['con_sei_feature_importanze_albero'] = imp6
    print("Importanze dell'albero a sei feature:", {k: round(v, 3) for k, v in imp6.items() if v > 0})

    best = max(f1s['albero_d3'], f1s['foresta_30x4'])
    pick = 'albero_d3' if f1s['albero_d3'] >= best - 0.01 else 'foresta_30x4'
    final = models[pick]().fit(X, y)
    model = export_trees([final] if pick == 'albero_d3' else list(final.estimators_), pick)
    # controllo: l'inferenza in puro Python deve coincidere con scikit-learn
    pj = predict_json(model, X)
    ps = final.predict_proba(X)[:, list(final.classes_).index(1)]
    diff = float(np.max(np.abs(pj - ps)))
    assert diff < 1e-6, "inferenza JSON diversa da sklearn: %g" % diff
    report['export'] = {'model': pick, 'max_abs_diff_vs_sklearn': diff}
    imp = dict(zip(FEATURES, final.feature_importances_.tolist()))
    report['feature_importances'] = imp
    if pick == 'albero_d3':
        from sklearn.tree import export_text
        report['tree_text'] = export_text(final, feature_names=FEATURES)
        print("\nAlbero esportato:\n" + report['tree_text'])
    print("Modello esportato: %s (verifica inferenza JSON vs sklearn: differenza %.1e)" % (pick, diff))
    print("Importanza delle feature:", {k: round(v, 3) for k, v in imp.items()})
    with open(OUT_MODEL, "w") as f:
        json.dump(model, f)
    os.makedirs(os.path.dirname(OUT_REPORT), exist_ok=True)
    with open(OUT_REPORT, "w") as f:
        json.dump(report, f, indent=2)
    print("Scritti:", OUT_MODEL, OUT_REPORT)


if __name__ == "__main__":
    main()
