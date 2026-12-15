import sys 
import pandas as pd
import io

from src.artifacts import loadEngine
from src.clean import loadData, validateFeatures, FEATURE_COLUMNS
from src.features import addFeatures, selectFeatures

class TooManyTransactions(ValueError):
    """Raised when number of transactions exceeds the maximum allowed"""


def readTransactions(raw: bytes, max_rows: int) -> pd.DataFrame:
    """Parse an uploaded csv file into a DataFrame"""

    try:
        df = pd.read_csv(io.BytesIO(raw))
    except (pd.errors.ParserError, pd.errors.EmptyDataError,UnicodeDecodeError) as e:
        raise ValueError(f"Failed to parse CSV: {e}") from e

    if len(df) == 0:
        raise ValueError("No transactions found in the uploaded file")

    if len(df) > max_rows:
        raise ValueError(f"Maximum number of transactions allowed: {max_rows}, but got {len(df)}")

    df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].apply(pd.to_numeric,errors="coerce")
    validateFeatures(df)

    return df


def predictProba(engine,df: pd.DataFrame) -> pd.DataFrame:

    if len(df) == 0:
        return pd.DataFrame({"Fraud probability": [],"Predicted class": []},index=df.index)

    validateFeatures(df)
    df = addFeatures(df)
    X = selectFeatures(df)

    result = pd.DataFrame(
        {
            "Fraud probability": engine.predict_proba(X)[:,1],
            "Predicted class": engine.predict(X)
        },
        index=df.index
    )

    return result


if __name__  == "__main__":

    name,in_path,out_path = sys.argv[1:4]
    engine,meta = loadEngine(name=name)

    df = loadData(in_path)
    result = predictProba(engine,df=df)

    if "id" in df.columns:
        result.insert(0,"id",df["id"])

    result.to_csv(out_path,index=False)
    print(f"Scored {len(result)} rows with {name}; flagged {int(result['Predicted class'].sum())} as fraud")

    