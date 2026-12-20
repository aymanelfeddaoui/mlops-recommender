import pandas as pd
from src.data.load_data import preprocess


def test_preprocess_supprime_doublons_et_normalise(tmp_path):
    df = pd.DataFrame({
        "user_id": [1, 1, 2],
        "movie_id": [10, 10, 20],
        "rating": [5, 5, 3],
        "timestamp": [1, 1, 2],
    })
    config = {"data": {"processed_path": str(tmp_path / "out.csv")}}

    result = preprocess(df, config)

    assert len(result) == 2
    assert result["rating_normalized"].max() <= 1.0
