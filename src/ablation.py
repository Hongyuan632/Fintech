"""派生特征逐个删除消融（只用训练集 5 折 CV，逻辑回归 C=0.1）。运行：python -m src.ablation"""
import src.preprocessing as pp  # 临时替换 feature_lists 以指定派生特征子集
from src.feature_engineering import ENGINEERED
from src.data_loader import load_split
from src.train import CV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
import numpy as np
tr=load_split("train"); X=tr.drop(columns="target"); y=tr.target
orig=pp.feature_lists
def run(eng):
    pp.feature_lists=lambda use_eng:(["LIMIT_BAL","AGE"]+pp.BILL_AMT+pp.PAY_AMT+list(eng), pp.PAY_STATUS)
    s=cross_val_score(pp.make_pipeline("lr",True,LogisticRegression(C=0.1,max_iter=5000)),X,y,cv=CV,scoring="roc_auc")
    return s.mean(), s
full,fs=run(ENGINEERED); raw,rs=run([])
print(f"full {full:.4f}  raw {raw:.4f}")
for f in ENGINEERED:
    m,s=run([e for e in ENGINEERED if e!=f]); d=fs-s
    print(f"-{f:14s} {m:.4f}  drop {full-m:+.4f}  folds_worse {int((d>0).sum())}/5")
for keep in (["late_recent","max_late","n_late"],["late_recent","max_late","pay_ratio1","util1","pay_amt_mean"]):
    m,_=run(keep); print("only",keep,f"{m:.4f}")
