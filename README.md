

# 🚀 Artemis II Trajectory Tracker & Analysis Pipeline

## Overview
A Python-based data engineering pipeline that ingests, processes, and analyses trajectory data for NASA’s Artemis II mission. The system continuously monitors upstream data sources, transforms raw ephemeris files into structured datasets, and generates analytical insights including spacecraft distance, velocity profiles, and Earth–Moon trajectory visualisations.

It integrates with NASA JPL Horizons APIs to enrich mission data with lunar positional vectors, enabling accurate computation of closest Moon approaches and relative motion analysis. The solution produces CSV outputs, statistical summaries, and high-quality plots, along with optional AI-generated human-readable reports.

---

## Features
- Automated data ingestion from NASA sources  
- ETL pipeline for parsing and transforming OEM ephemeris data  
- Distance and velocity calculations using time-series data  
- Integration with JPL Horizons API for Moon position tracking  
- Interpolation for precise Earth–Moon relative positioning  
- Detection of closest Moon approach  
- Generation of multiple visualisations:
  - Distance vs time  
  - 2D trajectory plots  
  - Moon-relative flight path  
- Statistical summaries and anomaly insights  
- Optional AI-generated human-readable summaries  
- Continuous monitoring for upstream data updates  

---

## Tech Stack
- **Languages:** Python  
- **Libraries:** pandas, numpy, matplotlib, requests  
- **Data Processing:** Time-series analysis, interpolation, ETL  
- **APIs:** NASA JPL Horizons  
- **Optional AI:** Groq (LLM-based summaries)  
- **Formats:** CSV, ASC, ZIP  

---

## Installation

```bash
git clone https://github.com/your-username/artemis-tracker.git
cd artemis-tracker
python tracker.py
```
---

## Outputs

The pipeline generates:

latest.csv → structured trajectory data
summary.txt → statistical analysis
human_summary.txt → AI-generated report
distance_plot.png → distance trend
trajectory_plot.png → Earth–Moon trajectory
moon_frame_plot.png → Moon-relative trajectory

**Check my website:** https://nandagokula.co.uk/artemis-ii-tracker/

---

## Example Insights
Spacecraft distance ranges from near-Earth orbit to ~Moon distance (~384,000 km)
Velocity trends align with translunar injection and cruise phases
Automatically identifies closest lunar flyby point
Visualises outbound and return trajectories

---

## Deployment Ideas
Schedule using cron or Apache Airflow
Containerise using Docker
Deploy on AWS (EC2 / Lambda / Batch)
Store outputs in S3 for analytics pipelines

---

## Future Enhancements
Real-time dashboard (Streamlit / React)
Integration with data warehouses (Redshift / BigQuery)
Alerting for trajectory anomalies
Historical mission comparisons
Spark-based scaling for large datasets

---

## Contributing

Contributions are welcome! Please open an issue or submit a pull request.
