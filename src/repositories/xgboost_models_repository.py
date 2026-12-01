from pathlib import Path

import joblib
import pandas as pd
from xgboost import XGBRegressor

from src.domain.exceptions.exceptions import ModelsUnavailableException


class XGBoostModelsRepository:
    def __init__(
        self, models_dir: str, source: str, models_count: int = 7
    ) -> None:
        directory = Path(models_dir)
        schema_path = directory / 'feature_schema.joblib'
        model_paths = {
            day: directory / f'model_day_{day}_with_{source}.json'
            for day in range(1, models_count + 1)
        }
        for path in (schema_path, *model_paths.values()):
            if not path.is_file():
                raise ModelsUnavailableException(
                    f'Не найден файл {path}. '
                    'Укажите каталог комплекта моделей в API_MODELS_DIR.'
                )
        schema = joblib.load(schema_path)
        self.feature_columns: list[str] = schema['feature_columns']
        self._models: dict[int, XGBRegressor] = {}
        self.models_count = models_count

        for day, path in model_paths.items():
            model = XGBRegressor()
            model.load_model(path)
            self._models[day] = model

    def predict(self, day: int, data: pd.DataFrame) -> float:
        model = self._models[day]
        data = data[self.feature_columns]
        return float(model.predict(data)[0])
