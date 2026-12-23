"""Self-contained HTML reports for offline diagnostics."""
from __future__ import annotations

import csv
import math
import json
import re
from pathlib import Path


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "table"


def write_report(output_dir: Path, runs: list[dict]) -> Path:
    """Write summary.json, per-run/table CSVs, and an interactive HTML report."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    normalized = []
    for ri, run in enumerate(runs):
        item = {"name": str(run.get("name", f"Run {ri + 1}")), "metadata": run.get("metadata", {}), "tables": {}}
        for table_name, rows in run.get("tables", {}).items():
            rows = [{k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                     for k, v in row.items()} for row in rows]
            item["tables"][str(table_name)] = rows
            if not rows:
                continue
            fields = list(dict.fromkeys(k for row in rows for k in row))
            filename = f"{ri + 1:02d}_{_safe_name(Path(item['name']).name)}_{_safe_name(str(table_name))}.csv"
            with (output_dir / filename).open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                if fields:
                    writer.writeheader()
                    writer.writerows(rows)
        normalized.append(item)
    (output_dir / "summary.json").write_text(json.dumps(normalized, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding="utf-8")
    payload = json.dumps(normalized, ensure_ascii=False, default=str, allow_nan=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    path = output_dir / "report.html"
    path.write_text(template.replace("<!--DATA-->", payload), encoding="utf-8")
    return path
