#!/usr/bin/env python3
"""
Fetch topological qubit data from published papers
"""

import arxiv
import requests
import pandas as pd
import os
from tqdm import tqdm
import time

def search_topological_qubit_papers(max_results=100):
    """Search arXiv for topological qubit papers"""
    print("Searching arXiv for topological qubit papers...")
    
    search = arxiv.Search(
        query="topological qubit OR Majorana nanowire OR topological superconductor",
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate
    )
    
    papers = []
    for result in tqdm(search.results(), total=max_results):
        papers.append({
            'title': result.title,
            'authors': ', '.join([str(a) for a in result.authors]),
            'published': result.published.strftime('%Y-%m-%d'),
            'journal_ref': result.journal_ref if result.journal_ref else '',
            'arxiv_id': result.entry_id.split('/')[-1],
            'pdf_url': result.pdf_url,
            'summary': result.summary[:500] + '...' if len(result.summary) > 500 else result.summary
        })
        time.sleep(0.5)  # Be respectful to arXiv API
    
    return pd.DataFrame(papers)

def download_paper_pdfs(df, output_dir):
    """Download PDFs of selected papers"""
    print(f"\nDownloading PDFs to {output_dir}...")
    os.makedirs(output_dir, exist_ok=True)
    
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        try:
            response = requests.get(row['pdf_url'], stream=True)
            if response.status_code == 200:
                pdf_path = os.path.join(output_dir, f"{row['arxiv_id']}.pdf")
                with open(pdf_path, 'wb') as f:
                    for chunk in response.iter_content(1024):
                        f.write(chunk)
        except Exception as e:
            print(f"Error downloading {row['arxiv_id']}: {e}")
        time.sleep(1)  # Rate limiting

def create_device_template():
    """Create template for device data compilation"""
    template_data = {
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
    
    return pd.DataFrame(template_data)

def main():
    # Create output directories
    os.makedirs('1_data_curation/published_data/raw_pdfs', exist_ok=True)
    os.makedirs('1_data_curation/published_data/extracted_tables', exist_ok=True)
    
    # Step 1: Search for papers
    papers_df = search_topological_qubit_papers(max_results=60)
    papers_df.to_csv('1_data_curation/published_data/arxiv_papers.csv', index=False)
    print(f"\nFound {len(papers_df)} relevant papers")
    
    # Step 2: Download PDFs (select top 50 most relevant)
    papers_df['relevance'] = papers_df['title'].apply(
        lambda x: any(term in x.lower() for term in ['device', 'experiment', 'measurement', 'coherence', 'T1', 'T2'])
    )
    relevant_papers = papers_df[papers_df['relevance']].head(50)
    download_paper_pdfs(relevant_papers, '1_data_curation/published_data/raw_pdfs')
    
    # Step 3: Create device template
    device_template = create_device_template()
    device_template.to_csv('1_data_curation/published_data/compiled_devices_template.csv', index=False)
    
    print("\n" + "="*60)
    print("Phase 1a: Paper collection complete")
    print(f"- Downloaded {len(relevant_papers)} PDFs to raw_pdfs/")
    print("- Created device template: compiled_devices_template.csv")
    print("\nNext steps:")
    print("1. Manually extract device data from PDFs")
    print("2. Fill compiled_devices_template.csv with extracted data")
    print("3. Save as compiled_devices.csv when complete")
    print("="*60)

if __name__ == "__main__":
    main()
