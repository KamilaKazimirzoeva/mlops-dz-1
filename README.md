# Проект
Модель предсказывает цену жилья по характеристикам объявлния
Данные: s3://mlops26-course-bucket/prepared/listings.csv
# Структура
- 01_read_data.ipynb - чтение данных из S3 и проверка локальной копии data/listings.csv
- 01_training.ipynb- обучение модели и оценка на тестовой выборке
- 02_pipeline.ipynb- сбор пайплайна, сохранение и загрузка модели
- train.py- обучение модели в контейнере
- app.py - API для прогноза цены
- Dockerfile.train и Dockerfile.api - образы для обучения и API
- compose.yaml - запуск контейнеров и volume для model.pkl
- requirements.txt - зависимости Python

Чтобы проверить локальную копию в 01_read_data.ipynb надо скачать listings.csv из S3 и положить в папку data/ под именем listings.csv.

# Запуск
Склонировать репо в папку mlops-project. Перед запуском задать переменные окружения AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY.

В папке проекта выполнить:

    docker compose up --build
# Пример запроса

    curl -X POST http://127.0.0.1:8000/predict \
      -H "Content-Type: application/json" \
      -d '{
        "latitude": 51.52,
        "longitude": -0.14,
        "accommodates": 2,
        "neighbourhood_cleansed": "Westminster",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt"
      }'

## проект часть 2

сравнение 2 запусков в MLflow в 03_mlflow.ipynb
Тесты:pip install -r requirements-test.txt
python -m pytest -q
Стримлит: pip install -r requirements-streamlit.txt
streamlit run streamlit_app.py

Можно загрузить 2 csv со столбцом prediction:базовую выборку и новую
