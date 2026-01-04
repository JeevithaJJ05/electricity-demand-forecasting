from django.shortcuts import render, redirect
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ================= DATASET PREVIEW PAGE =================
def dataset_view(request):
    df = pd.read_csv("cleaned_electricity.csv")

    context = {
        'table': df.to_html(index=False),
        'rows': df.shape[0],
        'columns': df.shape[1]
    }
    return render(request, 'dataset.html', context)


# ================= MAIN DASHBOARD =================
def home(request):

    df = pd.read_csv("cleaned_electricity.csv")
    df.rename(columns={'date': 'Date', 'nswdemand': 'Demand'}, inplace=True)
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

    df['Hour'] = df['Date'].dt.hour
    df['DayOfWeek'] = df['Date'].dt.dayofweek

    action = request.GET.get('action')
    context = {'action': action}

    # -------- C1 & C2 --------
    if action == 'data':
        context['missing'] = df.isnull().sum().to_dict()
        context['duplicates'] = df.duplicated().sum()

    # -------- C4 --------
    elif action == 'demand':
        plt.figure()
        plt.plot(df['Demand'])
        plt.title("Electricity Demand Over Time")
        plt.savefig("dashboard/static/c4.png")
        plt.close()
        context['show_c4'] = True

    # -------- C5 --------
    elif action == 'pattern':
        plt.figure()
        df.groupby('Hour')['Demand'].mean().plot()
        plt.savefig("dashboard/static/c5_hour.png")
        plt.close()

        pivot = df.pivot_table(values='Demand', index='Hour', columns='DayOfWeek', aggfunc='mean')
        plt.figure()
        sns.heatmap(pivot, cmap='YlOrRd')
        plt.savefig("dashboard/static/c5_heatmap.png")
        plt.close()

        context['show_c5'] = True

    # -------- C6 --------
    elif action == 'anomaly':
        mean = df['Demand'].mean()
        std = df['Demand'].std()
        df['Anomaly'] = abs(df['Demand'] - mean) > (2 * std)

        plt.figure()
        plt.plot(df['Date'], df['Demand'], label="Normal")
        plt.scatter(
            df[df['Anomaly']]['Date'],
            df[df['Anomaly']]['Demand'],
            color='red',
            label="Anomaly"
        )
        plt.legend()
        plt.title("Anomaly Detection")
        plt.savefig("dashboard/static/c6.png")
        plt.close()

        context['show_c6'] = True

    # -------- C7 --------
    elif action == 'baseline':
        X = df[['Hour', 'DayOfWeek']]
        y = df['Demand']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

        model = DummyRegressor(strategy='mean')
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)

        plt.figure()
        plt.plot(y_test.values)
        plt.plot(y_pred)
        plt.savefig("dashboard/static/c7.png")
        plt.close()

        context['show_c7'] = True
        context['mae'] = round(mae, 4)

    # -------- C8 --------
    elif action == 'ml':
        X = df[['Hour', 'DayOfWeek']]
        y = df['Demand']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

        model = RandomForestRegressor()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        context['mae'] = round(mean_absolute_error(y_test, y_pred), 4)
        context['rmse'] = round(np.sqrt(mean_squared_error(y_test, y_pred)), 4)
        context['r2'] = round(r2_score(y_test, y_pred), 4)

        plt.figure()
        plt.plot(y_test.values)
        plt.plot(y_pred)
        plt.savefig("dashboard/static/c8.png")
        plt.close()

        context['show_c8'] = True

    return render(request, 'home.html', context)
