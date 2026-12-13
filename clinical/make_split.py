"""Create an explicit development plan without inventing patient identities."""

import argparse

from clinical.data import DEFAULT_PACKAGE, package_loader, write_json_new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", default=str(DEFAULT_PACKAGE))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    package, loader = package_loader(args.package)
    ds = loader(package, cohort="primary")
    plan = {"schema": "clinical_fm3d.split.v1", "development_only": True,
            "accept_provisional_normal_labels": True,
            "note": "Development only: normal labels are provisional, patient independence is unverified; no held-out performance claims.",
            "cases": [{"case_id": row["case_id"],
                       "split": "train" if row["label"] == 0 else "test",
                       "patient_group_id": row.get("patient_group_id")}
                      for row in ds.records]}
    write_json_new(args.out, plan)
    print(args.out)


if __name__ == "__main__":
    main()
