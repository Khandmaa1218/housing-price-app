from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "trained_model.pkl"
LE_BAIRLAL_PATH = BASE_DIR / "le_bairlal.pkl"
LE_DUUREG_PATH = BASE_DIR / "le_duureg.pkl"

app = Flask(__name__)
app.config["SECRET_KEY"] = "house-price-secret-key"

# Загвар болон encoder-уудыг ачаална
model = joblib.load(MODEL_PATH)
le_bairlal = joblib.load(LE_BAIRLAL_PATH)
le_duureg = joblib.load(LE_DUUREG_PATH)

# Вэб форм дээр авах түгээмэл талбарууд
FORM_FIELDS = {
    "bairlal": "Байрлал",
    "duureg": "Дүүрэг",
    "talbai": "Талбай (м²)",
    "uruu": "Өрөөний тоо",
    "davhar": "Хэдэн давхарт",
    "niit_davhar": "Нийт давхар",
    "ashiglaltand_orson_on": "Ашиглалтад орсон он",
}

# Хэрэв model.feature_names_in_ байхгүй бол энэ дарааллаар оролдож ашиглана
FALLBACK_FEATURE_ORDER = [
    "bairlal",
    "duureg",
    "talbai",
    "uruu",
    "davhar",
    "niit_davhar",
    "ashiglaltand_orson_on",
]

# Талбарын өөр нэршлүүдийг дэмжинэ
ALIASES = {
    "bairlal": ["bairlal", "location"],
    "duureg": ["duureg", "district"],
    "talbai": ["talbai", "area", "size", "m2", "sqm"],
    "uruu": ["uruu", "rooms", "room"],
    "davhar": ["davhar", "floor"],
    "niit_davhar": ["niit_davhar", "total_floor", "total_floors", "building_floors"],
    "ashiglaltand_orson_on": ["ashiglaltand_orson_on", "year", "built_year", "completion_year"],
}


def get_model_features() -> list[str]:
    """Загварын яг ашигладаг feature нэрсийг авна."""
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    return FALLBACK_FEATURE_ORDER


def find_form_value(source: dict[str, Any], key: str, default: Any = 0) -> Any:
    """Ижил утгатай талбарын нэрүүдээс утга хайж олно."""
    for name in ALIASES.get(key, [key]):
        if name in source and str(source[name]).strip() != "":
            return source[name]
    return default


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(str(value).replace(",", "").strip())
    except Exception:
        return default



def encode_value(encoder: Any, value: str) -> int:
    """LabelEncoder-д байхгүй утга орж ирвэл ойлгомжтой алдаа өгнө."""
    classes = list(getattr(encoder, "classes_", []))
    if value not in classes:
        raise ValueError(
            f"'{value}' гэсэн утга сургасан ангилалд байхгүй байна. Сонгож болох утгууд: {', '.join(classes)}"
        )
    return int(encoder.transform([value])[0])


@app.route("/", methods=["GET", "POST"])
def index():
    predicted_price = None
    error_message = None

    # Формын утгыг POST хийсний дараа хадгалж үлдээхийн тулд dict болгон авч байна
    form_values = {
        "bairlal": request.form.get("bairlal", ""),
        "duureg": request.form.get("duureg", ""),
        "talbai": request.form.get("talbai", ""),
        "uruu": request.form.get("uruu", ""),
        "davhar": request.form.get("davhar", ""),
        "niit_davhar": request.form.get("niit_davhar", ""),
        "ashiglaltand_orson_on": request.form.get("ashiglaltand_orson_on", ""),
    }

    if request.method == "POST":
        try:
            feature_names = get_model_features()
            row: dict[str, Any] = {}

            # Ангиллын талбаруудыг encoder ашиглан тоон утга болгоно
            raw_bairlal = str(find_form_value(form_values, "bairlal", "")).strip()
            raw_duureg = str(find_form_value(form_values, "duureg", "")).strip()

            if not raw_bairlal or not raw_duureg:
                raise ValueError("Байрлал болон дүүргийг заавал сонгоно уу.")

            encoded_map = {
                "bairlal": encode_value(le_bairlal, raw_bairlal),
                "duureg": encode_value(le_duureg, raw_duureg),
                "talbai": safe_float(find_form_value(form_values, "talbai")),
                "uruu": safe_float(find_form_value(form_values, "uruu")),
                "davhar": safe_float(find_form_value(form_values, "davhar")),
                "niit_davhar": safe_float(find_form_value(form_values, "niit_davhar")),
                "ashiglaltand_orson_on": safe_float(find_form_value(form_values, "ashiglaltand_orson_on")),
            }

            # Загвар ямар feature-үүд шаардаж байгааг харж мөрөө бүрдүүлнэ
            for feature in feature_names:
                value = None

                # alias-аар тааруулж утга оноох
                for canonical_key, aliases in ALIASES.items():
                    if feature in aliases or feature == canonical_key:
                        value = encoded_map.get(canonical_key, 0)
                        break

                # Хэрэв яг нэрээрээ таараагүй бол хоосон биш default 0 өгнө
                if value is None:
                    value = 0

                row[feature] = value

            input_df = pd.DataFrame([row], columns=feature_names)
            prediction = model.predict(input_df)[0]
            predicted_price = float(np.asarray(prediction).item())

        except Exception as exc:
            error_message = str(exc)

    return render_template(
        "index.html",
        predicted_price=predicted_price,
        error_message=error_message,
        form_values=form_values,
        bairlal_options=list(getattr(le_bairlal, "classes_", [])),
        duureg_options=list(getattr(le_duureg, "classes_", [])),
        form_fields=FORM_FIELDS,
    )


@app.route("/about")
def about():
    feature_names = get_model_features()
    return render_template("about.html", feature_names=feature_names)


if __name__ == "__main__":
    app.run(debug=True)
