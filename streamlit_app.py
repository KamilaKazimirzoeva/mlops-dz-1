import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
def read_predictions(file):
    data = pd.read_csv(file)
    if "prediction" not in data:
        raise ValueError(f"{file.name}: нужен столбец prediction")
    values = pd.to_numeric(data["prediction"], errors="coerce").to_numpy(dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError(f"{file.name}: в prediction должны быть числа без пропусков")
    return values

def main():
    st.title("Сравнение  прогнозов")
    st.write("Загрузите 2 csv со столбцом prediction.")
    left, right = st.columns(2)
    base_file = left.file_uploader("Базовая выборка", type="csv", key="base")
    new_file = right.file_uploader("Новая выборка", type="csv", key="new")
    if base_file is None or new_file is None:
        return

    try:
        base = read_predictions(base_file)
        new = read_predictions(new_file)
    except ValueError as error:
        st.error(str(error))
        return

    summary = pd.DataFrame({
        "Базовая": pd.Series(base).describe(),
        "Новая": pd.Series(new).describe(),
    }).rename(index={"count": "объявлений", "mean": "среднее", "std": "стандартное отклонение",
        "min": "минимум", "25%": "25%", "50%": "медиана", "75%": "75%", "max": "максимум"})
    st.dataframe(summary.round(2))

    # общие интервалы и доли, чтоб сравнить выборки разн размера
    names = ["Базовая", "Новая"]
    colors = ["#2563a6", "#d66c24"]
    samples = [base, new]
    bins = np.histogram_bin_edges(np.concatenate(samples), bins=30)
    fig, ax = plt.subplots(figsize=(8, 3.5) )
    for values, name, color in zip(samples, names, colors):
        ax.hist(values, bins=bins, weights =np.full(len(values), 100 / len(values)),
                histtype="step", label=name, color=color, linewidth=2)
    ax.set(title="Распределение прогнозов", xlabel="Прогноз цены", ylabel="Доля, %")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.boxplot(samples, tick_labels=names)
    ax.set(title="Медианы, разброс и выбросы", ylabel="Прогноз цены")
    st.pyplot(fig)
    plt.close(fig)
if __name__ == "__main__":
    main()
