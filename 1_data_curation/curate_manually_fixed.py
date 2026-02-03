#!/usr/bin/env python3
"""
Fixed version of manual curation tool
"""

import pandas as pd
import os
import numpy as np
from pathlib import Path

def load_existing_data():
    """Load existing device data if available"""
    csv_path = Path('1_data_curation/published_data/compiled_devices.csv')
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        print(f"Loaded {len(df)} existing devices")
        return df
    else:
        print("No existing data found. Creating new dataset.")
        # Create new dataframe with correct structure
        data = {
            'device_id': [],
            'material_system': [],
            'nanowire_length_nm': [],
            'nanowire_diameter_nm': [],
            'superconductor_thickness_nm': [],
            'T1_ms': [],
            'T2_ms': [],
            'majorana_gap_meV': [],
            'magnetic_field_T': [],
            'gate_voltage_V': [],
            'disorder_parameter_meV': [],
            'paper_reference': [],
            'year': [],
            'fabrication_lab': [],
            'notes': []
        }
        return pd.DataFrame(data)

def add_device_manually(df):
    """Add a new device entry manually"""
    print("\n" + "="*60)
    print("ADD NEW DEVICE ENTRY")
    print("="*60)
    
    device_id = input("Device ID (e.g., MSR_2023_01): ").strip()
    
    # Check if device already exists
    if not df.empty and 'device_id' in df.columns and device_id in df['device_id'].values:
        print(f"Device {device_id} already exists!")
        return df
    
    entry = {'device_id': device_id}
    
    # Collect data fields
    fields = [
        ('material_system', 'Material system (e.g., InAs/Al, Ge/Sn): '),
        ('nanowire_length_nm', 'Nanowire length (nm): '),
        ('nanowire_diameter_nm', 'Nanowire diameter (nm): '),
        ('superconductor_thickness_nm', 'Superconductor thickness (nm): '),
        ('T1_ms', 'T1 coherence time (ms): '),
        ('T2_ms', 'T2 coherence time (ms): '),
        ('majorana_gap_meV', 'Majorana gap (meV): '),
        ('magnetic_field_T', 'Magnetic field (T): '),
        ('gate_voltage_V', 'Gate voltage (V): '),
        ('disorder_parameter_meV', 'Disorder parameter (meV): '),
        ('paper_reference', 'Paper reference (DOI/arXiv): '),
        ('year', 'Year: '),
        ('fabrication_lab', 'Fabrication lab: '),
        ('notes', 'Additional notes: ')
    ]
    
    for field, prompt in fields:
        value = input(prompt).strip()
        if value:
            try:
                # Try to convert numeric fields
                if field in ['nanowire_length_nm', 'nanowire_diameter_nm', 'superconductor_thickness_nm',
                           'T1_ms', 'T2_ms', 'majorana_gap_meV', 'magnetic_field_T', 
                           'gate_voltage_V', 'disorder_parameter_meV']:
                    entry[field] = float(value)
                elif field == 'year':
                    entry[field] = int(value) if value.isdigit() else value
                else:
                    entry[field] = value
            except ValueError:
                entry[field] = value
        else:
            entry[field] = np.nan
    
    # Add to dataframe
    new_df = pd.DataFrame([entry])
    if df.empty:
        df = new_df
    else:
        df = pd.concat([df, new_df], ignore_index=True)
    
    print(f"\n✓ Added device {device_id}")
    return df

def list_devices(df):
    """Display current devices"""
    if df.empty:
        print("\nNo devices in dataset")
    else:
        print(f"\nCurrent devices ({len(df)} total):")
        print(df[['device_id', 'material_system', 'T1_ms', 'T2_ms']].to_string())
        
        # Show summary statistics
        if not df['T1_ms'].isna().all():
            print(f"\nStatistics:")
            print(f"  T1 range: {df['T1_ms'].min():.1f} - {df['T1_ms'].max():.1f} ms")
            print(f"  T2 range: {df['T2_ms'].min():.1f} - {df['T2_ms'].max():.1f} ms")
            print(f"  Materials: {df['material_system'].nunique()} unique")

def main():
    print("="*60)
    print("TOPOLOGICAL QUBIT DATA CURATION TOOL")
    print("="*60)
    
    # Load existing data
    df = load_existing_data()
    
    while True:
        print(f"\nCurrent dataset: {len(df)} devices")
        print("\nOptions:")
        print("  1. Add new device")
        print("  2. View current devices")
        print("  3. Save and exit")
        print("  4. Exit without saving")
        
        choice = input("\nEnter choice (1-4): ").strip()
        
        if choice == '1':
            df = add_device_manually(df)
        elif choice == '2':
            list_devices(df)
        elif choice == '3':
            # Save data
            output_path = Path('1_data_curation/published_data/compiled_devices.csv')
            df.to_csv(output_path, index=False)
            
            print(f"\n✓ Saved {len(df)} devices to {output_path}")
            
            # Generate summary
            if not df.empty:
                filled_count = df.dropna(subset=['T1_ms', 'T2_ms']).shape[0]
                print(f"  - Devices with T1/T2 data: {filled_count}/{len(df)}")
                
                if 'material_system' in df.columns:
                    materials = df['material_system'].dropna().unique()
                    print(f"  - Material systems: {len(materials)}")
                
                if 'year' in df.columns:
                    years = df['year'].dropna().unique()
                    print(f"  - Years covered: {years}")
            break
        elif choice == '4':
            print("\nExiting without saving")
            break
        else:
            print("Invalid choice. Please enter 1-4.")

if __name__ == "__main__":
    main()
