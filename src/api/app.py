from datetime import datetime
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

from src.api.schemas.response import WeatherResponse
from src.domain.exceptions.exceptions import (
    BaseWeatherException,
    InsufficientHistoryException,
    InvalidCityException,
    ModelsUnavailableException,
    NoDataException,
)
from src.repositories.config import get_engine, settings
from src.repositories.sqlalchemy_weather_repository import (
    SqlAlchemyWeatherRepository,
)
from src.repositories.xgboost_models_repository import XGBoostModelsRepository
from src.use_cases.prediction import WeatherUseCase

app = FastAPI(title='Weather Forecast')

WEATHER_EXCEPTION_STATUS = {
    InvalidCityException: 404,
    NoDataException: 404,
    InsufficientHistoryException: 422,
    ModelsUnavailableException: 503,
}


@app.exception_handler(BaseWeatherException)
def handle_weather_exception(
    request: Request, exc: BaseWeatherException
) -> JSONResponse:
    status_code = WEATHER_EXCEPTION_STATUS.get(type(exc), 400)
    return JSONResponse(status_code=status_code, content={'detail': str(exc)})


engine = get_engine()
WR = SqlAlchemyWeatherRepository(engine=engine)


FRONTEND_FILE = (
    Path(__file__).resolve().parents[2] / 'web' / 'WeatherForecast.html'
)


def get_weather_use_case() -> WeatherUseCase:
    return WeatherUseCase(WR)


@lru_cache(maxsize=1)
def get_models_repository(models_dir: Path) -> XGBoostModelsRepository:
    return XGBoostModelsRepository(models_dir=str(models_dir), source='db')


@app.get('/', include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(FRONTEND_FILE)


@app.get('/weather', response_model=WeatherResponse)
def weather(
    city: str,
    time: datetime,
    wus: WeatherUseCase = Depends(get_weather_use_case),  # noqa: B008
) -> WeatherResponse:
    time = wus.to_naive_local(city, time)
    if time <= wus.now_in_city(city):
        points = wus.get_from_archive(city, time)
    else:
        if wus.models is None:
            models = get_models_repository(settings.api_models_dir)
            wus = WeatherUseCase(wus.repo, models)
        points = wus.predict(city, time)
    return WeatherResponse(
        time=[p.ts for p in points],
        temp=[p.temperature for p in points],
    )
