#!/usr/bin/env python3
"""
Convert Binance feather files to DPM crypto portfolio CSV format.

This script reads all Binance feather files from data/binance/ and converts them
to the DPM crypto portfolio CSV schema used in DPM/data/crypto_portfolio.csv.

Usage:
    python convert_feather_to_csv.py
"""

import pandas as pd
import os
from pathlib import Path
from datetime import datetime


def load_binance_data(binance_dir: str = "../data/binance") -> dict:
    """Load all Binance feather files and return as dictionary of DataFrames."""
    data = {}
    binance_path = Path(binance_dir)

    if not binance_path.exists():
        raise FileNotFoundError(f"Binance data directory not found: {binance_dir}")

    feather_files = list(binance_path.glob("*_USDT-1d.feather"))

    if not feather_files:
        raise FileNotFoundError(f"No feather files found in {binance_dir}")

    print(f"Found {len(feather_files)} feather files:")

    for file_path in feather_files:
        # Extract symbol from filename (e.g., BTC_USDT-1d.feather -> BTC)
        symbol = file_path.stem.replace("_USDT-1d", "")

        try:
            df = pd.read_feather(file_path)
            data[symbol] = df
            print(f"  Loaded {symbol}: {len(df)} rows, date range {df['date'].min().date()} to {df['date'].max().date()}")
        except Exception as e:
            print(f"  Error loading {file_path}: {e}")

    return data


def convert_to_dpm_format(binance_data: dict) -> pd.DataFrame:
    """Convert Binance data to DPM crypto portfolio CSV format."""

    # Get all unique dates across all symbols
    all_dates = set()
    for symbol, df in binance_data.items():
        all_dates.update(df['date'].dt.date)

    # Create sorted list of dates
    sorted_dates = sorted(all_dates)

    # Initialize result DataFrame with Date column
    result = pd.DataFrame({'Date': sorted_dates})

    # Add USDT column (always 1.0)
    result['USDT'] = 1.0

    # Process each symbol
    for symbol, df in binance_data.items():
        # Convert date column to date only (remove time component)
        df_copy = df.copy()
        df_copy['date_only'] = df_copy['date'].dt.date

        # Create mapping from date to close price
        price_map = df_copy.set_index('date_only')['close'].to_dict()

        # Map prices to result DataFrame
        result[symbol] = result['Date'].map(price_map)

        print(f"  Added {symbol}: {result[symbol].notna().sum()} price points")

    # Forward fill missing values (carry last known price forward)
    for symbol in binance_data.keys():
        result[symbol] = result[symbol].ffill()

    # Drop rows where all price columns are NaN (before any data is available)
    price_columns = [col for col in result.columns if col != 'Date']
    result = result.dropna(subset=price_columns, how='all')

    return result


def main():
    """Main conversion function."""
    print("Converting Binance feather files to DPM crypto portfolio CSV format...")

    # Load Binance data
    binance_data = load_binance_data()

    if not binance_data:
        print("No data loaded. Exiting.")
        return

    print(f"\nConverting {len(binance_data)} symbols to DPM format...")

    # Convert to DPM format
    dpm_data = convert_to_dpm_format(binance_data)

    # Create output directory if it doesn't exist
    output_dir = Path("data")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check if output file already exists to prevent overwriting
    output_path = output_dir / "crypto_portfolio.csv"
    if output_path.exists():
        print(f"\nWARNING: Output file already exists: {output_path}")
        print("This script will not overwrite existing files to prevent data loss.")
        print("Please:")
        print("1. Backup the existing file if needed")
        print("2. Remove or rename the existing file")
        print("3. Run this script again")
        return

    # Save to CSV
    dpm_data.to_csv(output_path, index=False)

    print(f"\nConversion complete!")
    print(f"Output saved to: {output_path}")
    print(f"Shape: {dpm_data.shape}")
    print(f"Date range: {dpm_data['Date'].min()} to {dpm_data['Date'].max()}")
    print(f"Symbols: {[col for col in dpm_data.columns if col != 'Date']}")


if __name__ == "__main__":
    main()