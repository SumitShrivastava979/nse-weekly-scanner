from pathlib import Path

ROOT = Path(__file__).resolve().parent

for rel in ["src/scanner/daily_scan.py", "src/notify/email_digest.py"]:
    p = ROOT / rel
    txt = p.read_text(encoding="utf-8")
    txt = txt.replace('print(f"\n', 'print(f"\\n').replace('print("\n', 'print("\\n')
    p.write_text(txt, encoding="utf-8")
    print(f"Fixed {rel}")