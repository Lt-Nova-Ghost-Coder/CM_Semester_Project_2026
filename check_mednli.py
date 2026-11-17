"""Print aggregate MedNLI counts without displaying sentence text."""

import json

from src.mednli_loader import load_mednli_data


if __name__ == "__main__":
    _, reports = load_mednli_data()
    summary = {
        "splits": {
            split: {
                "row_count": report["row_count"],
                "label_distribution": report["label_distribution"],
            }
            for split, report in reports.items()
        },
        "test_has_valid_gold_labels": reports["test"]["has_valid_gold_labels"],
    }
    print(json.dumps(summary, indent=2))
