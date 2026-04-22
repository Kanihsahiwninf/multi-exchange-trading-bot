"""Fix trailing stray triple-quoted strings in all new files."""
import os

files = [
    'yfinance_streamer.py', 'universe_scanner.py', 'screen.py',
    'covariance.py', 'portfolio_optimizer.py', 'risk_manager.py',
    'rebalancer.py', 'multi_asset_env.py', 'multi_asset_ppo.py',
    'execution_simulator.py', 'dashboard.py', 'live_trader.py',
]

for f in files:
    if not os.path.exists(f):
        print(f"SKIP: {f}")
        continue
    with open(f, 'r', encoding='utf-8') as fh:
        content = fh.read()
    
    stripped = content.rstrip()
    # Check if the file ends with a stray triple-quote on its own line
    lines = stripped.split('\n')
    if lines and lines[-1].strip() == '"""':
        # Check it's NOT closing a real docstring (look for opening)
        # If the line before is blank or has code, it's stray
        if len(lines) >= 2 and (lines[-2].strip() == '' or not lines[-2].strip().startswith('"""')):
            lines.pop()
            while lines and lines[-1].strip() == '':
                lines.pop()
            new_content = '\n'.join(lines) + '\n'
            with open(f, 'w', encoding='utf-8') as fh:
                fh.write(new_content)
            print(f"Fixed: {f}")
        else:
            print(f"OK: {f}")
    else:
        print(f"OK: {f}")
