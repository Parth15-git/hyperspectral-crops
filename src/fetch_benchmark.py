"""Sub-plot VNIR spectra for the 17 benchmark flights (~130 MB) and the EnMAP field table (~32 MB)."""
import io, shutil, sys, zipfile
from fetch_data import DATA, MIN_FREE, WHEAT, Remote
D = "210527 210608 210615 210616 220514 220602 220614 220621 230514 230518 230524 230528 230603 230608 230614 230623 230628".split()
if __name__ == "__main__":
    z = zipfile.ZipFile(io.BufferedReader(Remote(*WHEAT), 1 << 22))
    for n in [f"data/stats_by_plot_split/VNIR_{d}_mean.npy" for d in D]:
        out = DATA / "wheat" / n
        if out.exists(): continue
        if shutil.disk_usage(DATA).free < MIN_FREE: sys.exit("less than 8 GB free")
        out.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(z.read(n)); print(n, flush=True)
    out = DATA / "eo4ams" / "03_Plodiny2023_2024_EnMAP.csv"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(zipfile.ZipFile(io.BufferedReader(Remote("https://zenodo.org/api/records/14160887/files/EO4AMS.ZIP/content", 527798516), 1 << 22)).read(out.name))
    print("benchmark data OK")
