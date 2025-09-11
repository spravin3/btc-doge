# BTC-DOGE Macro & High-Frequency Analysis

This repository provides robust, business-friendly scripts for analyzing the relationship between global liquidity (M2, M3, etc.) and cryptocurrency prices (BTC, DOGE), including high-frequency (5-min) lead/lag analysis and event studies.

## Quick Start

1. **Download Data**
   - Navigate to the `data_scripts/` folder.
   - Run the scripts inside this folder to download and prepare all required datasets. Example:
     ```bash
     cd data_scripts
     python binance_doge.py
     python binance_mins.py
     # ...run other scripts as needed
     ```
   - This will generate all necessary CSV files in the `datasets/` directory.

2. **Run Analysis**
   - Move to the root or `analysis/` folder.
   - Run any analysis script of interest, for example:
     ```bash
     python analysis/m2.py
     python analysis/doge_lead_stats_2021.py
     python analysis/doge_lead_charts_2021.py
     # ...and others
     ```
   - Each script will output results to the terminal and save visualizations as PNG files in the project root or `analysis/` folder.

3. **Review Results**
   - Open the generated PNG files for visual insights.
   - For deeper dives, review the terminal output and any markdown reports (e.g., `correlation_report.md`).

## Structure
- `data_scripts/` — Scripts to download and preprocess all data
- `datasets/` — All raw and processed data files (CSV)
- `analysis/` — Main analysis scripts and notebooks
- PNG/MD files — Output visualizations and reports

## Requirements
- Python 3.8+
- See each script for required packages (install via `pip install -r requirements.txt` if available)

## Notes
- For FRED API access, set your API key in a `.env` file at the project root.
- For high-frequency analysis, ensure you have all 5-min Binance data downloaded.

---

For questions or contributions, please open an issue or pull request.
