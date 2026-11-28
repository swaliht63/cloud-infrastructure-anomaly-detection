# Cloud Ops Forecasting and Anomaly Detection

An advisory system for forecasting cloud-service metrics and flagging unusual
behavior. It does not make infrastructure changes.

## Initial scope

- Metrics: CPU utilization, memory utilization, request rate, and latency
- Sampling interval: 5 minutes
- Forecast horizon: 1 hour (12 steps)
- Initial data: reproducible synthetic data
- Evaluation: chronological holdout and baseline comparison

## Local setup

Create and activate a Python virtual environment, then install dependencies:

```powershell
python -m pip install -r requirements.txt
