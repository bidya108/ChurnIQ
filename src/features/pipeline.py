
import pandas as pd
from loguru import logger
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from src.features.engineer import add_engineered_features, ENGINEERED_NUMERICAL, ENGINEERED_CATEGORICAL, BINARY_FLAGS

def build_preprocessor():
    num_pipe = Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler())])
    cat_pipe = Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("encoder",OneHotEncoder(drop="first",sparse_output=False,handle_unknown="ignore"))])
    return ColumnTransformer([("num",num_pipe,ENGINEERED_NUMERICAL),("cat",cat_pipe,ENGINEERED_CATEGORICAL),("bin","passthrough",BINARY_FLAGS)],remainder="drop",verbose_feature_names_out=True)

def build_full_pipeline(estimator, use_smote=True):
    steps = [("preprocessor",build_preprocessor())]
    if use_smote: steps.append(("smote",SMOTE(k_neighbors=5,random_state=42)))
    steps.append(("model",estimator))
    return ImbPipeline(steps=steps)

def split_data(df, target="Churn", test_size=0.15, val_size=0.15, seed=42):
    df = add_engineered_features(df)
    X = df.drop(columns=[c for c in ["customerID",target] if c in df.columns])
    y = df[target]
    X_tv,X_test,y_tv,y_test = train_test_split(X,y,test_size=test_size,stratify=y,random_state=seed)
    X_train,X_val,y_train,y_val = train_test_split(X_tv,y_tv,test_size=val_size/(1-test_size),stratify=y_tv,random_state=seed)
    logger.info(f"Split -> train:{len(X_train):,} val:{len(X_val):,} test:{len(X_test):,}")
    return X_train,X_val,X_test,y_train,y_val,y_test
