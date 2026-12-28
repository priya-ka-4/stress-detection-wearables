"""Leave-one-subject-out evaluation: the test person is never seen in training."""
import sys, json, numpy as np, pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, balanced_accuracy_score

df = pd.read_csv(sys.argv[1]); out = sys.argv[2]
feats = [c for c in df.columns if c not in ('subject','label','condition')]
groups = df.subject.values; y = df.label.values

def per_subject_z(X):
    # Standardize each person's features against their own recording (no labels used).
    return X.groupby(groups).transform(lambda c: (c - c.mean())/(c.std()+1e-9))

imp = lambda m: make_pipeline(SimpleImputer(strategy='median'), m)
models = {
 'Majority baseline': imp(DummyClassifier()),
 'Decision tree (depth 5)': imp(DecisionTreeClassifier(max_depth=5, random_state=0)),
 'KNN (k=5)': imp(make_pipeline(StandardScaler(), KNeighborsClassifier(5))),
 'Logistic regression': imp(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))),
 'Random forest': imp(RandomForestClassifier(400, min_samples_leaf=3, random_state=0, n_jobs=-1)),
 'Extra trees': imp(ExtraTreesClassifier(400, min_samples_leaf=3, random_state=0, n_jobs=-1)),
 'Gradient boosting': imp(HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)),
}
res = []
for setting, X in [('raw features', df[feats]), ('per-person normalized', per_subject_z(df[feats]))]:
    for name, m in models.items():
        pred = np.zeros(len(y)); prob = np.zeros(len(y)); per = {}
        for tr, te in LeaveOneGroupOut().split(X, y, groups):
            m.fit(X.iloc[tr], y[tr]); pred[te] = m.predict(X.iloc[te])
            prob[te] = m.predict_proba(X.iloc[te])[:,1] if hasattr(m,'predict_proba') else pred[te]
            per[groups[te][0]] = accuracy_score(y[te], pred[te])
        r = dict(setting=setting, model=name, accuracy=accuracy_score(y,pred), balanced_acc=balanced_accuracy_score(y,pred),
                 f1=f1_score(y,pred), auc=roc_auc_score(y,prob) if len(set(prob))>2 else 0.5,
                 worst_person=min(per.values()), best_person=max(per.values()))
        res.append(r); print({k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items()}, flush=True)
pd.DataFrame(res).to_csv(out, index=False)
