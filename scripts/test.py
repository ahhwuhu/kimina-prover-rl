import subprocess

try:
    # 1. 捕获stderr
    result = subprocess.run([
        '/DATA/disk3/liujunqi/project/kimina-prover-rl/.venv/bin/python',
        '-m', 'pip', 'uninstall', '-y',
        'transformer_engine_cu12', 'transformer_engine_torch', 'transformer_engine_jax'
    ], capture_output=True, text=True, check=True)
    print(result.returncode)
except subprocess.CalledProcessError as e:
    print(f"返回码: {e.returncode}")
    print(f"STDOUT:\n{e.stdout}")
    print(f"STDERR:\n{e.stderr}")  # 关键信息在这里