#!/usr/bin/env python3
"""
Interactive tool for manual data curation from papers
"""

import pandas as pd
import os
import json
from pathlib import Path

def load_existing_data():
    """Load existing device data if available"""
    csv_path = '1_data_curation/published_data/compiled_devices.csv'
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print(f"Loaded {len(df)} existing devices")
        return df
    else:
        # Load template
        template_path = '1_data_curation/published_data/compiled_devices_template.csv'
        if os.path.exists(template_path):
            return pd.read_csv(template_path)
        else:
            # Create new template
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
    if device_id in df['device_id'].values:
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
        entry[field] = value if value else ''
    
    # Add to dataframe
    new_df = pd.DataFrame([entry])
    df = pd.concat([df, new_df], ignore_index=True)
    
    print(f"\n✓ Added device {device_id}")
    return df

def list_pdfs():
    """List available PDFs for reference"""
    pdf_dir = Path('1_data_curation/published_data/raw_pdfs')
    if pdf_dir.exists():
        pdfs = list(pdf_dir.glob('*.pdf'))
        print(f"\nAvailable PDFs ({len(pdfs)} files):")
        for i, pdf in enumerate(pdfs[:10], 1):
            print(f"  {i}. {pdf.name}")
        if len(pdfs) > 10:
            print(f"  ... and {len(pdfs)-10} more")
    else:
        print("No PDFs found in raw_pdfs/")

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
        print("  3. List available PDFs")
        print("  4. Save and exit")
        print("  5. Exit without saving")
        
        choice = input("\nEnter choice (1-5): ").strip()
        
        if choice == '1':
            df = add_device_manually(df)
        elif choice == '2':
            print("\nCurrent devices:")
            print(df[['device_id', 'material_system', 'T1_ms', 'T2_ms']].to_string())
        elif choice == '3':
            list_pdfs()
        elif choice == '4':
            # Save data
            df.to_csv('1_data_curation/published_data/compiled_devices.csv', index=False)
            print(f"\n✓ Saved {len(df)} devices to compiled_devices.csv")
            
            # Generate summary
            filled_count = df.dropna(subset=['T1_ms', 'T2_ms']).shape[0]
            print(f"  - Devices with T1/T2 data: {filled_count}/{len(df)}")
            print(f"  - Material systems: {df['material_system'].nunique()}")
            print(f"  - Years covered: {df['year'].unique()}")
            break
        elif choice == '5':
            print("\nExiting without saving")
            break
        else:
            print("Invalid choice")

if __name__ == "__main__":
    main()
