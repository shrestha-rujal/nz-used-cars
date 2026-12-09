from sklearn.base import BaseEstimator, TransformerMixin


class EngineFiller(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        non_electric = X["fuel_type"] != "Electric"
        self.median_ = X.loc[non_electric, "engine_cc"].median()
        return self

    def transform(self, X):
        engine = X["engine_cc"].astype(float).copy()
        engine[X["fuel_type"] == "Electric"] = 0
        engine = engine.fillna(self.median_)
        return engine.to_frame()

    def get_feature_names_out(self, names=None):
        return ["engine_cc"]


def join_make_model(X):
    return (X["make"] + " " + X["model"]).to_frame()


def make_model_names(transfomer, names):
    return ["make_model"]


def find_car(text, df):
    def clean(s): return s.str.lower().str.replace(r"[\s\-]", "", regex=True)
    key = clean(df["make"] + df["model"])
    q = "".join([ch for ch in text.lower() if ch.isalnum()])
    hits = df[key.str.contains(q, regex=False)]
    return (hits.groupby(["make", "model"]).size().rename("cars")
            .reset_index().sort_values("cars", ascending=False))
