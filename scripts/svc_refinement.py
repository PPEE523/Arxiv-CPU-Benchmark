"""Category and journal readers reused by the released experiments."""
import json
import joint_tuning as j

def journal(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

def classes():
    return sorted((r for r in j.csv_rows(j.GROUPS_FILE) if r["protocol"] == "random_50k"),
                  key=lambda r: int(r["class_id"]))
