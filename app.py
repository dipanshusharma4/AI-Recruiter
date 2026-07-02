import streamlit as st
import pandas as pd
import subprocess
import sys
import os

def run_pipeline():
    command = [
        sys.executable, 
        "main.py", 
        "--candidates", 
        "./sample_candidates.jsonl", 
        "--out", 
        "./submission.csv"
    ]
    
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False
        )
        return result
    except Exception as e:
        return e

def main():
    st.set_page_config(
        page_title="Redrob AI Ranker - Enterprise Sandbox",
        layout="wide"
    )

    st.title("⚡ Redrob AI Ranker - Enterprise Sandbox")
    st.markdown(
        """
        **Welcome to the Redrob AI Ranker Sandbox.**
        
        This interactive demo showcases our high-throughput, deterministic AI Recruiter pipeline. Designed specifically to adhere to strict CPU constraints and data privacy requirements, the system bypasses slow external LLM APIs. 
        
        Instead, it utilizes a highly optimized two-stage architecture:
        - **Stage 1**: A LightGBM model for rapid, broad ranking.
        - **Stage 2**: A vectorized Pandas "Pseudo-LLM Heuristic Engine" that dynamically extracts text flags and synthesizes deterministic reasoning.
        """
    )
    
    st.divider()
    
    if st.button("🚀 Run Pipeline (Sample Data)", type="primary"):
        with st.spinner("Executing pipeline on sample dataset... Please wait."):
            result = run_pipeline()
            
            if isinstance(result, Exception):
                st.error(f"Failed to initiate subprocess: {str(result)}")
            elif result.returncode != 0:
                st.error("Pipeline execution failed with a non-zero exit code!")
                st.error("### Traceback:")
                st.code(result.stderr, language="bash")
            else:
                st.success("Pipeline execution completed successfully!")
                
                # Result Visualization
                output_path = "./submission.csv"
                if os.path.exists(output_path):
                    try:
                        df = pd.read_csv(output_path)
                        st.subheader("🏆 Top 100 Ranked Candidates")
                        st.dataframe(df, use_container_width=True)
                        
                        csv_data = df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Download CSV",
                            data=csv_data,
                            file_name="submission.csv",
                            mime="text/csv",
                        )
                    except Exception as e:
                        st.error(f"Error reading the output file: {str(e)}")
                else:
                    st.error(f"Error: Output file not found at {output_path}")

if __name__ == "__main__":
    main()
