import os
import subprocess
import pandas as pd

# ---------------------------------------
# Files
# ---------------------------------------

catalog = "RandomSelection100_per_redshift.csv"

prepare_script = "shalo_sub_list.py"

output_root = "SelectedSubhalos"

os.makedirs(output_root, exist_ok=True)

# ---------------------------------------
# Read catalogue
# ---------------------------------------

table = pd.read_csv(catalog)
table = table[table["Snapshot"] == 21]

# ---------------------------------------
# Loop
# ---------------------------------------

for _, row in table.iterrows():

    subhalo = int(row["Subhalo_ID"])
    snap    = int(row["Snapshot"])

    outdir = os.path.join(
        output_root,
        f"{subhalo}_snap_{snap}"
    )

    os.makedirs(outdir, exist_ok=True)

    print(f"Running {subhalo} snap {snap}")

    subprocess.run(
        [
            "python",
            prepare_script,
            str(subhalo),
            str(snap),
            outdir,
        ],
        check=True,
    )

print("\nFinished all galaxies.")