import sys, subprocess, json, os, pathlib
print('Python executable:', sys.executable)
print('Python version:', sys.version)
# list installed packages
subprocess.run([sys.executable, '-m', 'pip', 'list'])
# git status
subprocess.run(['git', '--version'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
subprocess.run(['git', 'status'], cwd='E:\\0\\deepL', stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
# dvc version
subprocess.run(['dvc', '--version'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
subprocess.run(['dvc', 'status'], cwd='E:\\0\\deepL', stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
# list data/raw
raw_path = pathlib.Path('data/raw')
print('data/raw exists?', raw_path.is_dir())
if raw_path.is_dir():
    for p in raw_path.rglob('*'):
        print(' -', p.relative_to(raw_path), p.stat().st_size)
# list src, tests, configs
for root in ['src', 'tests', 'configs']:
    p = pathlib.Path(root)
    print(f'{root} exists?', p.is_dir())
    if p.is_dir():
        for f in p.rglob('*'):
            if f.is_file():
                print(' ', f.relative_to(p))
