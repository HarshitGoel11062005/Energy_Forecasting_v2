# ⚡ Smart AI-Based Energy Consumption Forecasting and Optimization

An interactive **Streamlit** app that analyses historical energy consumption, forecasts future usage,
discovers daily usage patterns with K-Means, and generates actionable optimization suggestions.

**Live app:** _add your Streamlit URL here after deploying_

## Features
- **Data**: demo data, your own CSV/Excel upload (auto-detects datetime and energy columns), or the UCI household power dataset
- **Preprocessing**: resamples to hourly, interpolates gaps, adds time features
- **EDA**: time series, hourly/daily/monthly profiles, weekday vs weekend, hour × day heatmap, distribution
- **Forecasting**: Gradient Boosting (fast, default) or the original stacked **LSTM** (if TensorFlow is installed); compared against a "same hour yesterday" baseline with MAE / RMSE / MAPE; 1–14 day forecast, downloadable as CSV
- **Pattern discovery**: K-Means on daily 24-hour profiles, PCA visualisation, silhouette score
- **Optimization suggestions**: peak/off-peak hours, shiftable load, and rule-based recommendations per cluster

## Project structure
```
app.py                          Streamlit UI
energy_core.py                  Data, models, clustering, suggestions (no UI code)
legacy_energy_forecasting.py    Original script version (LSTM + file outputs)
data/sample_energy_data.csv     Example file to try the upload feature
requirements.txt                Dependencies for deployment
requirements-lstm.txt           Optional: adds TensorFlow for the LSTM model
.streamlit/config.toml          Streamlit settings
```

## Run locally
```bash
git clone https://github.com/<your-username>/Energy_Forecasting.git
cd Energy_Forecasting
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
For the LSTM option use `pip install -r requirements-lstm.txt` (Python 3.9–3.12).

## Deploy on Streamlit Community Cloud
1. Push this repo to GitHub.
2. Go to <https://share.streamlit.io>, sign in with GitHub, click **Create app**.
3. Select the repository, branch `main`, and main file path `app.py`.
4. Click **Deploy**. You get a public `*.streamlit.app` URL.

## Using your own data
Upload a CSV/Excel file with a date/time column and a numeric consumption column (at least 14 days,
hourly or finer). See `data/sample_energy_data.csv` for the format.

## Original script
```python
from legacy_energy_forecasting import EnergyForecasting
EnergyForecasting().run_complete_analysis()   # needs tensorflow, matplotlib, seaborn
```

## License
MIT
