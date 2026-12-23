"""Unit and integration tests for Heart Disease Prediction pipeline and app."""

import pandas as pd

from src.config import ALL_FEATURES, BEST_MODEL_PATH, FEATURE_SCHEMA, MODEL_METADATA_PATH
from src.models.predictor import load_model_bundle, predict_with_explanation
from src.preprocessing.pipeline import (
    build_preprocessor,
    load_and_validate_dataset,
    split_data,
    validate_user_input,
)


def _sample_valid_payload() -> dict:
    """Build a valid input payload from FEATURE_SCHEMA defaults."""
    payload = {}
    for feat, spec in FEATURE_SCHEMA.items():
        if spec["type"] in ("int", "float"):
            payload[feat] = spec["default"]
        else:
            payload[feat] = spec["options"][spec["default"]]
    return payload


def test_dataset_loading_and_split() -> None:
    """Verify dataset loads cleanly and stratified split preserves class ratios."""
    df, X, y = load_and_validate_dataset()
    assert len(df) == 10000
    assert list(X.columns) == ALL_FEATURES
    assert set(y.unique()) == {0, 1}

    X_train, X_test, y_train, y_test = split_data(X, y)
    assert len(X_train) == 8000
    assert len(X_test) == 2000
    assert abs(y_train.mean() - y_test.mean()) < 0.01


def test_preprocessor_no_missing_values() -> None:
    """Verify ColumnTransformer handles missing values and produces numeric output."""
    _, X, y = load_and_validate_dataset()
    X_train, X_test, _, _ = split_data(X, y)

    preprocessor = build_preprocessor()
    X_train_tr = preprocessor.fit_transform(X_train)

    X_test_with_na = X_test.copy()
    X_test_with_na.iloc[0, 0] = None
    X_test_with_na.iloc[1, 8] = None
    X_test_tr = preprocessor.transform(X_test_with_na)

    assert X_train_tr.shape[0] == len(X_train)
    assert X_test_tr.shape[0] == len(X_test)
    assert not pd.DataFrame(X_test_tr).isna().any().any()


def test_input_validation_valid_and_invalid() -> None:
    """Verify input validation accepts valid inputs and rejects missing/out-of-range values."""
    valid_payload = _sample_valid_payload()
    ok, errors, df_row = validate_user_input(valid_payload)
    assert ok is True
    assert errors == []
    assert list(df_row.columns) == ALL_FEATURES

    # Missing field
    missing_payload = valid_payload.copy()
    missing_payload["age"] = None
    ok_missing, err_missing, _ = validate_user_input(missing_payload)
    assert ok_missing is False
    assert any("Age" in e for e in err_missing)

    # Out-of-range numeric field
    bad_range = valid_payload.copy()
    bad_range["age"] = 150
    ok_range, err_range, _ = validate_user_input(bad_range)
    assert ok_range is False
    assert any("between" in e for e in err_range)

    # Invalid categorical code
    bad_cat = valid_payload.copy()
    bad_cat["chest_pain_type"] = 99
    ok_cat, err_cat, _ = validate_user_input(bad_cat)
    assert ok_cat is False
    assert len(err_cat) == 1


def test_model_bundle_and_prediction() -> None:
    """Verify saved model & metadata load and produce valid prediction + SHAP explanation."""
    assert BEST_MODEL_PATH.exists()
    assert MODEL_METADATA_PATH.exists()

    model, metadata = load_model_bundle()
    assert "model_name" in metadata
    assert "test_metrics" in metadata

    ok, errors, input_df = validate_user_input(_sample_valid_payload())
    assert ok and not errors

    result = predict_with_explanation(model, input_df)
    assert result["prediction"] in (0, 1)
    assert 0.0 <= result["probability"] <= 1.0
    assert result["risk_label"] in ("Low Risk", "Moderate Risk", "High Risk")
    assert not result["contributions"].empty


def test_dashboard_modules_importable() -> None:
    """Verify all 6 Streamlit page modules import cleanly."""
    from src.app import styles
    from src.app.pages import (
        about,
        data_analysis,
        explainable_ai,
        home,
        model_performance,
        predict,
    )

    for mod in (styles, home, predict, data_analysis, model_performance, explainable_ai, about):
        assert mod is not None
