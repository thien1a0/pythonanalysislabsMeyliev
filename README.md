# Лабораторные работы по анализу данных на Python

Решения заданий из материалов в папке «Задания»: NumPy, pandas, хранение и SQL, Apache Arrow/Dask/Modin, визуализация и оптимизация. Код написан в виде отдельных последовательных скриптов с функцией `run()`, как в лабораторных примерах.

## Запуск на другом компьютере

1. Установите Python 3.10 или новее и Git.
2. Скачайте проект:

   ```bash
   git clone https://github.com/thien1a0/pythonanalysislabsMeyliev.git
   cd pythonanalysislabsMeyliev
   ```

3. Создайте и активируйте виртуальное окружение:

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```

4. Установите библиотеки:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. Запустите нужную работу из корня проекта:

   ```bash
   python numpy_labs.py
   python pandas_labs.py
   python storage_labs.py
   python database_labs.py
   python arrow_labs.py
   python visualization_labs.py
   python optimization_labs.py
   ```

Файлы с результатами создаются в `outputs/`; NumPy memory-map — в текущем каталоге. Часть библиотек (Dask, Modin, DuckDB, HDF5) может иметь ограничения по ОС/версии Python. Для ускорения установки базовых работ допускается установка только необходимых пакетов: `numpy pandas scipy matplotlib seaborn plotly bokeh pyarrow sqlalchemy openpyxl tables`.

Для компиляции Cython-задания нужен установленный C-компилятор (Windows: Visual Studio Build Tools с C++ workload). В корне проекта выполните:

```bash
python setup.py build_ext --inplace
python numpy_labs.py
```

## Файлы работ

- `numpy_labs.py` — точность float, индексация, broadcasting, memory-map и разреженные матрицы.
- `pandas_labs.py` — базовые операции pandas и полный конвейер обработки заказов.
- `storage_labs.py` — CSV, JSON, Parquet, HDF5 и сравнение форматов.
- `database_labs.py` — SQLite/SQLAlchemy, фильтрация, chunking, запись, индексы, DuckDB и ETL.
- `arrow_labs.py` — Arrow, партиционированный Parquet, Dask и Modin.
- `visualization_labs.py` — статические и интерактивные графики.
- `optimization_labs.py` — задачи оптимизации SciPy.
- `cython_sum.pyx` — Cython-функция для задания по ускорению циклов.
- `orders.csv`, `Students.db`, `SQL.txt` — исходные учебные данные из папки заданий.

В заданиях, ссылающихся на данные с предыдущих занятий, используются детерминированные демонстрационные данные, чтобы примеры можно было запустить независимо. Задание NumPy 5 содержит `.pyx`-исходник; его компиляция зависит от наличия C-компилятора и соответствующего toolchain для Python.
