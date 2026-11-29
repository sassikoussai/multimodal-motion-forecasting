import traceback, sys, pathlib
print('DEBUG: starting run_pipeline')
try:
    from src.pipeline import run_pipeline
    result = run_pipeline()
    print('DEBUG: run_pipeline completed')
    print('Result keys:', result.keys())
except Exception as e:
    print('DEBUG: exception raised')
    traceback.print_exc()
