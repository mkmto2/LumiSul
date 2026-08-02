import sys

try:
    import generate_xyz
    import extract_features
    import predict_cm5
except ImportError as e:
    print(f"Failed to import modules. Please make sure all files are in the same directory and named correctly. Error: {e}")
    sys.exit(1)

def run_all():
    print(" Starting the full molecular processing pipeline...\n")
    
    try:
        # Call Step 1
        generate_xyz.main()
        print("\n" + "-"*80 + "\n")
        
        # Call Step 2
        extract_features.main()
        print("\n" + "-"*80 + "\n")
        
        # Call Step 3
        predict_cm5.main()
        
        print("\ The pipeline has completed successfully!")
        
    except Exception as e:
        print(f"\ An error occurred during pipeline execution: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_all()